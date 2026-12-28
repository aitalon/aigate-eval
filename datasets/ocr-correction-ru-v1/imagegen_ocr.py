"""Keep ImageGen originals separate. Human/visual labels never come from the OCR results."""

import json, traceback, orjson
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pipeline import RESERVE, ROOT, atomic, digest, load, log, resources, save, stable
import re
from rapidfuzz.distance import Levenshtein as LD


def originals():
    seen = set()
    seen_hashes = set()
    for p in sorted((ROOT / "imagegen").glob("*/ig-*.json")):
        if not (p.parent.name == "originals" or p.parent.name.startswith("batch-")):
            continue
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        uid = data["id"]
        assert re.fullmatch(r"ig-[0-9]{4,6}", uid) and uid == p.stem and uid not in seen
        src = p.with_suffix(".png")
        assert (
            data["source"] == "imagegen"
            and data["prompt"]
            and data["category"]
            and data["expected_content"]
        )
        sha = digest(src.read_bytes())
        assert sha == data["sha256"].lower() and sha not in seen_hashes
        seen.add(uid)
        seen_hashes.add(sha)
        yield src, data


def process(arg):
    from degrade import degrade
    from recognition import read
    import cv2, numpy as np

    cv2.setNumThreads(1)
    src, data = arg
    uid = data["id"]
    base = ROOT / "imagegen"
    folder = base / "derived" / uid
    img = cv2.imread(str(src))
    assert img is not None
    annotation = base / "review" / (uid + ".json")
    if annotation.exists():
        review = json.loads(annotation.read_text(encoding="utf-8-sig"))
        assert review["sha256"].lower() == data["sha256"].lower()
    else:
        review = None
    reference = (
        data.get("actual_text")
        if data.get("verified") and data.get("transcription_source") == "visual_review"
        else None
    )
    results = []
    for q in ("original", "scan", "phone", "low", "extreme"):
        p = src if q == "original" else folder / (q + ".jpg")
        if q != "original":
            blob, params = degrade(img, q, stable(uid, q))
            if not p.exists():
                atomic(p, blob)
            assert digest(p.read_bytes()) == digest(blob)
        else:
            params = dict(
                quality=q,
                homography=np.eye(3).tolist(),
                occlusions=[],
                width=img.shape[1],
                height=img.shape[0],
            )
        sha = digest(p.read_bytes())
        meta = dict(
            id=uid + "-" + q,
            original_id=uid,
            category=data["category"],
            quality=q,
            source="imagegen" if q == "original" else "imagegen_degraded",
            sha256=sha,
            path=p.relative_to(ROOT).as_posix(),
            metadata=src.with_suffix(".json").relative_to(ROOT).as_posix(),
            verification_status=data["verification_status"],
            transcription_source=data.get("transcription_source"),
            training_eligible=False,
            params=params,
        )
        if review:
            lines = []
            for line in review["lines"]:
                pts = cv2.perspectiveTransform(
                    np.float32([line["quad"]]), np.float64(params["homography"])
                )[0]
                x, y = pts.min(axis=0)
                a, b = pts.max(axis=0)
                lost = any(
                    x < r and a > l and y < bt and b > t
                    for l, t, r, bt in [z["rect"] for z in params["occlusions"]]
                )
                lines.append(
                    dict(line, quad=pts.astype(float).round(1).tolist(), occluded=lost, approximate=True)
                )
            meta["approximate_lines"] = lines
        readings = {}
        for engine in ("tesseract", "rapidocr"):
            output = base / "ocr" / uid / (q + "." + engine + ".json.gz")
            if output.exists():
                o = load(output)
                assert o["image_sha256"] == sha
            else:
                o = read(str(p), engine)
                o.update(image_sha256=sha, source=meta["source"], quality=q)
                save(output, o)
            assert all(o["text"][w["start"] : w["end"]] == w["text"] for w in o["words"])
            readings[engine] = dict(
                path=output.relative_to(ROOT).as_posix(),
                sha256=digest(output.read_bytes()),
                characters=len(o["text"]),
                elapsed_ms=o["elapsed_ms"],
            )
            if reference:
                readings[engine]["visual_reference_cer"] = round(
                    LD.distance(o["text"], reference) / len(reference), 5
                )
        meta["ocr"] = readings
        results.append(meta)
    save(folder / "index.json", results)
    return results


def main():
    jobs = list(originals())
    records = []
    base = ROOT / "imagegen"
    if not jobs:
        return
    if resources()["free_disk"] < RESERVE:
        raise RuntimeError("Disk reserve reached")
    pending = jobs
    for attempt in range(3):
        retry = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            for arg, fut in [(arg, pool.submit(process, arg)) for arg in pending]:
                try:
                    records.extend(fut.result())
                except Exception:
                    log(
                        "errors.jsonl",
                        dict(stage="imagegen", document=arg[1]["id"], error=traceback.format_exc()),
                    )
                    retry.append(arg)
        if not retry:
            break
        pending = retry
    records.sort(key=lambda item: item["id"])
    assert len(set(x["sha256"] for x in records)) == len(records) == len(jobs) * 5
    atomic(base / "manifest.jsonl", b"".join(orjson.dumps(x) + b"\n" for x in records))
    for approved, name in [(True, "visual_transcriptions"), (False, "needs_annotation")]:
        data = [
            m
            for _, m in jobs
            if bool(
                m.get("verified")
                and m.get("actual_text")
                and m.get("transcription_source") == "visual_review"
            )
            == approved
        ]
        atomic(base / (name + ".jsonl"), b"".join(orjson.dumps(x) + b"\n" for x in data))
    summary = dict(
        originals=len(jobs),
        derivatives=len(records) - len(jobs),
        ocr_runs=sum(len(x["ocr"]) for x in records),
        categories=dict(Counter(m["category"] for _, m in jobs)),
        with_visual_text=sum(
            bool(
                m.get("verified")
                and m.get("actual_text")
                and m.get("transcription_source") == "visual_review"
            )
            for _, m in jobs
        ),
        training_pairs=0,
        quota_telemetry=None,
        sha256=digest((base / "manifest.jsonl").read_bytes()),
    )
    save(base / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
