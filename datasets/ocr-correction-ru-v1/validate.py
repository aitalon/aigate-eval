"""Independent streaming consistency checks. Pass --deep to re-hash the entire payload."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice

import orjson
from rapidfuzz.distance import Levenshtein as LD
from content_ru import PLAN
from pipeline import ROOT, QUALITIES, path, load, save
from publish import filehash, check_reference


def stream(p):
    with p.open("rb") as file:
        for raw in file:
            yield orjson.loads(raw)


def check_digest(record):
    p = ROOT / record["path"]
    if filehash(p) != record["sha256"]:
        raise ValueError(str(p))
    return p.stat().st_size


@lru_cache(maxsize=8)
def get(n, stage):
    return load(path(n, stage))


def validate(root, deep):
    m = load(root / "manifest.json")
    assert m["split"] is None
    partial = m["release_state"] == "partial"
    for fn, record in m["files"].items():
        p = ROOT / fn if fn.startswith("templates/") else root / fn
        assert filehash(p) == record["sha256"], p
        assert "bytes" not in record or p.stat().st_size == record["bytes"]
    print("JSONL hashes OK", flush=True)
    total_bytes = 0
    if deep:
        with ThreadPoolExecutor(max_workers=4) as pool:
            read = stream(root / "checksums.jsonl")
            while batch := list(islice(read, 400)):
                total_bytes += sum(pool.map(check_digest, batch))
        print("Payload checksums OK", total_bytes, flush=True)
    documents = set()
    photos = set()
    templates = set()
    cats = Counter()
    quality = defaultdict(lambda: Counter())
    ctr = Counter()
    for d in stream(root / "documents.jsonl"):
        uid = d["document_id"]
        assert uid not in documents
        documents.add(uid)
        templates.add(d["template_id"])
        cats.update([d["category"]])
        assert d["source"] == "synthetic_render" and "split" not in d
        t = d["text"]
        assert t and d["pages"][0]["end"] == len(t)
        assert all(t[e["start"] : e["end"]] == e["text"] for e in d["entities"])
        assert d["category"] != "negative" or not d["entities"]
        for row in d["images"]:
            assert row["sha256"] not in photos
            photos.add(row["sha256"])
        assert [i["params"]["quality"] for i in d["images"]] == list(QUALITIES)
        n = int(uid[4:])
        orig = get(n, "render")
        assert orig["text"] == t and orig["entities"] == d["entities"]
        raw = get(n, "align")
        for name in raw:
            ocr = get(n, "ocr." + name)
            for q, item in raw[name].items():
                read = ocr[q]
                check_reference(read["text"], t, item["document_operations"])
                assert read["params"] and read["version"] and read["engine"] == name
                score = quality[name + "." + q]
                score.update(
                    pages=1,
                    cer=item["cer"],
                    wer=item["wer"],
                    ms=read["elapsed_ms"],
                    empty=int(not read["words"]),
                )
        ctr.update(
            entities=len(d["entities"]),
            characters=len(t),
            words=len(d["words"]),
            lines=len(d["lines"]),
            blocks=len(d["blocks"]),
        )
    print("Documents", len(documents), len(photos), flush=True)
    assert dict(cats) == m["programmatic"]["categories"]
    assert len(photos) == len(documents) * 5
    if not partial:
        assert dict(cats) == PLAN and len(templates) >= 200
    seen = set()
    levels = Counter()
    sampled = Counter()
    ptr = 0
    prep = iter(stream(root / "prepared.index.jsonl"))
    want = next(prep, None)
    same = 0
    for raw in (root / "pairs.jsonl").open("rb"):
        p = orjson.loads(raw)
        a, b = p["ocr_text"], p["clean_text"]
        assert p["document_id"] in documents and p["id"] not in seen
        seen.add(p["id"])
        n = int(p["document_id"][4:])
        d = get(n, "render")
        o = get(n, "ocr." + p["engine"])[p["quality"]]
        i, j = p["ocr_span"]
        u, v = p["clean_span"]
        assert o["text"][i:j] == a and d["text"][u:v] == b
        assert (
            p["left_context"] == o["text"][max(0, i - 44) : i]
            and p["right_context"] == o["text"][j : j + 44]
        )
        assert p["verified"] and p["source"] == "synthetic_render" and p["has_errors"] == (a != b)
        assert p["template_id"] == d["template_id"] and p["family_id"] == d["family_id"]
        assert p["error_types"] or a == b
        check_reference(a, b, p["operations"])
        assert 0 <= p["confidence"] <= 1 and 0.72 <= p["alignment_score"] <= 1
        assert p["cer"] == round(LD.distance(a, b) / len(b), 5)
        assert p["wer"] == round(LD.distance(a.split(), b.split()) / max(1, len(b.split())), 5)
        assert p["degradation_ref"] == d["document_id"] + "#" + p["quality"]
        assert p["language"] in ("ru", "en", "ru-en", "und")
        wi, wj = p["ocr_word_range"]
        assert o["words"][wi]["start"] <= i and o["words"][wj - 1]["end"] >= j
        assert all(
            0 <= x <= get(n, "degrade")[p["quality"]]["params"]["width"]
            and 0 <= y <= get(n, "degrade")[p["quality"]]["params"]["height"]
            for x, y in p["clean_quad"]
        )
        levels[p["level"]] += 1
        same += int(a == b)
        if want and want["offset"] == ptr:
            assert want["bytes"] == len(raw) and want["id"] == p["id"]
            sampled["unchanged" if a == b else "changed"] += 1
            want = next(prep, None)
        else:
            assert a == b
        ptr += len(raw)
        if len(seen) % 200000 == 0:
            print("Pairs", len(seen), flush=True)
    assert want is None and sampled["unchanged"] == m["prepared"]["unchanged"]
    assert 0.25 <= sampled["unchanged"] / sum(sampled.values()) <= 0.35
    assert sampled["changed"] == m["pairs"]["changed"]
    assert levels == m["pairs"]["by_level"] and same == m["pairs"]["unchanged"]
    assert len(seen) == m["pairs"]["verified"]
    assert set(levels) == {"document", "character", "word", "entity", "line", "block"}
    if not partial:
        assert sum(x["pages"] for x in quality.values()) == 51000
        assert load(ROOT / "qa" / "report.json")["status"] == "pass"
        assert m["synthetic_noise"]["mode"] != "pilot"
        assert all(not rec["verified"] for rec in stream(ROOT / "qa" / "noise_review.jsonl"))
    summary = {}
    for k, s in sorted(quality.items()):
        pages = s["pages"]
        summary[k] = dict(
            pages=pages,
            empty=s["empty"],
            mean_ms=round(s["ms"] / pages, 2),
            mean_page_cer=round(s["cer"] / pages, 5),
            mean_page_wer=round(s["wer"] / pages, 5),
        )
    report = dict(
        status="pass",
        scope="partial" if partial else "programmatic",
        deep=deep,
        rehash_bytes=total_bytes,
        documents=len(documents),
        images=len(photos),
        categories=cats,
        templates=len(templates),
        annotations=ctr,
        pairs=len(seen),
        levels=levels,
        prepared=sampled,
        ocr=summary,
        hashes=m["files"],
    )
    save(root / "qa" / "validation.json", report)
    print("PASS", len(documents), len(photos), len(seen), sampled, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()
    validate(ROOT / ".pilot" / "export" if args.partial else ROOT, args.deep)
