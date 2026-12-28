"""Validate all new images and cached OCR. No prompt is used as a transcription."""

import sys
import json
from collections import Counter
from pathlib import Path
from PIL import Image
import orjson
from rapidfuzz.distance import Levenshtein as LD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from align import operations
from pipeline import ROOT, atomic, load, save, digest
from publish import check_reference, filehash


def audit():
    base = ROOT / "imagegen"
    summary = load(base / "summary.json")
    manifest = base / "manifest.jsonl"
    assert filehash(manifest) == summary["sha256"]
    counts = Counter()
    pairs = []
    seen = set()
    reads = Counter()
    originals = set()
    matrices = 0
    for raw in manifest.read_bytes().splitlines():
        image = orjson.loads(raw)
        q = image["quality"]
        uid = image["original_id"]
        assert not image["training_eligible"]
        sha = image["sha256"]
        assert filehash(ROOT / image["path"]) == sha and sha not in seen
        seen.add(sha)
        if q == "original":
            assert image["source"] == "imagegen"
            originals.add(uid)
        else:
            assert image["source"] == "imagegen_degraded"
        with Image.open(ROOT / image["path"]) as page:
            assert page.size == (image["params"]["width"], image["params"]["height"])
            page.verify()
        rec = json.loads((ROOT / image["metadata"]).read_text(encoding="utf-8-sig"))
        assert rec["id"] == uid and rec["category"] == image["category"]
        assert rec["prompt"] and rec["expected_content"] and rec["source"] == "imagegen"
        if q == "original":
            assert rec["sha256"].lower() == sha
        counts[uid, q] += 1
        trusted = rec.get("verified") and rec.get("transcription_source") == "visual_review"
        truth = rec.get("actual_text") if trusted else None
        if truth and image.get("approximate_lines"):
            for line in image["approximate_lines"]:
                assert line["approximate"] and len(line["quad"]) == 4
                assert line["text"] == truth[line["start"] : line["end"]], (uid, line["line_id"])
            matrices += 1
        for engine, info in image["ocr"].items():
            p = ROOT / info["path"]
            assert filehash(p) == info["sha256"]
            o = load(p)
            assert o["engine"] == engine and o["image_sha256"] == sha and o["quality"] == q
            for w in o["words"]:
                assert w["text"] == o["text"][w["start"] : w["end"]]
                x, y, r, b = w["bbox"]
                assert 0 <= x < r <= image["params"]["width"] and 0 <= y < b <= image["params"]["height"]
            reads[engine] += 1
            if truth:
                a = o["text"]
                ops = operations(a, truth)
                check_reference(a, truth, ops)
                pairs.append(
                    dict(
                        id=image["id"] + "-" + engine,
                        source=image["source"],
                        document_id=uid,
                        quality=q,
                        level="document",
                        page=1,
                        category=rec["category"],
                        engine=engine,
                        version=o["version"],
                        ocr_text=a,
                        clean_text=truth,
                        ocr_reference=info["path"],
                        transcription_source="visual_review",
                        has_errors=a != truth,
                        operations=ops,
                        verified=False,
                        review_only=True,
                        training_eligible=False,
                        reason="No exact character geometry for visually transcribed originals",
                        cer=round(LD.distance(a, truth) / len(truth), 5),
                        wer=round(LD.distance(a.split(), truth.split()) / max(1, len(truth.split())), 5),
                    )
                )
    assert len(originals) == summary["originals"] and len(seen) == 5 * len(originals)
    assert all(
        counts[uid, q] == 1 for uid in originals for q in ["original", "scan", "phone", "low", "extreme"]
    )
    assert reads == dict(tesseract=len(seen), rapidocr=len(seen))
    assert sum(reads.values()) == summary["ocr_runs"]
    out = b"".join(orjson.dumps(p, option=orjson.OPT_APPEND_NEWLINE) for p in pairs)
    atomic(base / "visual_review.jsonl", out)
    audit = dict(
        status="pass",
        originals=len(originals),
        unique_images=len(seen),
        ocr_reads=dict(reads),
        images_with_approximate_lines=matrices,
        review_only_pairs=len(pairs),
        training_pairs=0,
        review_sha256=digest(out),
        manifest_sha256=summary["sha256"],
    )
    save(base / "validation.json", audit)
    print(audit)


if __name__ == "__main__":
    audit()
