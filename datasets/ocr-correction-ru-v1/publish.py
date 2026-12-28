"""Publish one logical corpus. The optional prepared view points into the full JSONL."""

import argparse, gzip, hashlib, shutil, time, orjson
from pathlib import Path
import re
from collections import Counter
from content_ru import PLAN, templates
from pipeline import GiB, QUALITIES, RESERVE, ROOT, digest, folder, load, plan, save
from shard import BATCH, prefix


def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Writer:
    def __init__(self, p):
        self.p = p
        self.tmp = Path(str(p) + ".part")
        self.tmp.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.tmp.open("wb", buffering=2**20)
        self.h = hashlib.sha256()
        self.lines = 0
        self.size = 0

    def write(self, raw):
        self.f.write(raw)
        self.h.update(raw)
        self.lines += 1
        self.size += len(raw)

    def json(self, row):
        self.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))

    def finish(self):
        self.f.close()
        self.tmp.replace(self.p)
        return dict(bytes=self.size, records=self.lines, sha256=self.h.hexdigest())


def template_catalog():
    items = []
    for category in PLAN:
        source = ROOT / "generators" / category / "templates.json"
        for x in templates(category):
            items.append(
                dict(
                    category=category,
                    template_id=category + "-" + x["slug"],
                    family_id=category + "-" + x["family"],
                    title=x["title"],
                    layout=x["layout"],
                    blocks=len(x["blocks"]),
                    source=source.relative_to(ROOT).as_posix(),
                    template_sha256=digest(orjson.dumps(x, option=orjson.OPT_SORT_KEYS)),
                )
            )
    assert len(items) >= 200 and len({x["template_id"] for x in items}) == len(items)
    save(ROOT / "templates" / "catalog.json", items)
    return items


def tune_id(p):
    # Prefer exact examples of identifiers and entities, but keep a mix across levels.
    return (
        dict(entity=0, word=2, line=3, block=4, document=4, character=6)[p["level"]]
        + int(p["id"][-4:], 16) / 65536 * 9
    )


def check_reference(x, y, ops):
    a = u = 0
    for op, i, j, s, t in ops:
        assert (i, s) == (a, u) and i <= j <= len(x) and s <= t <= len(y)
        if op == "KEEP":
            assert x[i:j] == y[s:t]
        elif op in ("INSERT", "SPLIT"):
            assert i == j and s < t
        elif op in ("DELETE", "MERGE"):
            assert s == t and i < j
        else:
            assert op == "REPLACE" and j > i and t > s
        a, u = j, t
    assert a == len(x) and u == len(y)


def summarize_imagegen(manifest):
    ext = ROOT / "imagegen" / "summary.json"
    if ext.exists():
        manifest["imagegen"] = load(ext)
    else:
        manifest["imagegen"] = dict(originals=0, derivatives=0, ocr_runs=0, training_pairs=0)
    manifest["total_images"] = (
        manifest["programmatic"]["images"]
        + manifest["imagegen"]["originals"]
        + manifest["imagegen"]["derivatives"]
    )
    manifest["imagegen_target_met"] = manifest["imagegen"]["originals"] >= 2000
    manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return manifest


def publish(limit=10000, partial=False):
    jobs = list(plan())[:limit]
    files = [prefix(i).with_suffix(".json") for i in range((len(jobs) + BATCH - 1) // BATCH)]
    if partial:
        files = [p for p in files if p.exists()]
    base = ROOT / ".pilot" / "export" if partial else ROOT
    assert files and (partial or limit == 10000)
    assert shutil.disk_usage(ROOT).free > RESERVE + 3 * GiB
    catalog = template_catalog()
    by_level = Counter()
    by_engine = Counter()
    by_quality = Counter()
    by_label = Counter()
    by_category = Counter()
    by_error = Counter()
    by_language = Counter()
    prepared = Counter()
    aggregate = Counter()
    ops = Counter()
    templates_seen = set()
    source_ids = set()
    images = set()
    unique = set()
    source_text = set()
    selected_good = 0
    docs = Writer(base / "documents.jsonl")
    pairs = Writer(base / "pairs.jsonl")
    index = Writer(base / "prepared.index.jsonl")
    integrity = Writer(base / "checksums.jsonl")
    quarantine = Writer(base / "review" / "publish.jsonl")
    dup = incorrect = missing = skipped_footer = ambiguous_codes = 0
    outputs = (docs, pairs, index, integrity, quarantine)
    for file in files:
        if shutil.disk_usage(ROOT).free < RESERVE:
            raise RuntimeError("Disk reserve")
        meta = load(file)
        batch = meta["batch"]
        aggregate.update(meta["counts"])
        stem = prefix(batch)
        assert meta["jobs"] == [job[0] for job in jobs[batch * BATCH : batch * BATCH + BATCH]]
        for key, sha in meta["sha256"].items():
            check = Path(str(stem) + "." + key + ".jsonl.gz")
            assert filehash(check) == sha
            integrity.json(dict(path=check.relative_to(ROOT).as_posix(), sha256=sha))
        texts, footers, tokens = {}, {}, {}
        with gzip.open(str(stem) + ".documents.jsonl.gz", "rb") as lines:
            for n, raw in zip(meta["jobs"], lines, strict=True):
                d = orjson.loads(raw)
                texts[d["document_id"]] = d["text"]
                footers[d["document_id"]] = d["blocks"][-1]["start"]
                tokens[d["document_id"]] = [
                    (m.start(), m.end())
                    for m in re.finditer(r"\S+", d["text"])
                    if re.search(r"[А-ЯЁа-яёA-Za-z]", m[0]) and re.search(r"\d", m[0])
                ]
                assert d["document_id"] not in source_ids
                source_ids.add(d["document_id"])
                txt_hash = digest(d["text"].encode())
                assert txt_hash not in source_text
                source_text.add(txt_hash)
                templates_seen.add(d["template_id"])
                by_category[d["category"]] += 1
                for image in d["images"]:
                    assert image["sha256"] not in images
                    images.add(image["sha256"])
                    integrity.json(dict(path=image["path"], sha256=image["sha256"]))
                for p in sorted(folder(n).glob("*.json.gz")):
                    integrity.json(dict(path=p.relative_to(ROOT).as_posix(), sha256=filehash(p)))
                docs.write(raw)
        checks = []
        with gzip.open(str(stem) + ".verified.jsonl.gz", "rb") as rows:
            for raw in rows:
                p = orjson.loads(raw)
                if p["clean_span"][0] >= footers[p["document_id"]]:
                    skipped_footer += 1
                    continue
                uid = p["id"]
                if uid in unique:
                    dup += 1
                    continue
                unique.add(uid)
                a, b = p["ocr_text"], p["clean_text"]
                assert p["verified"] and p["source"] == "synthetic_render"
                start, end = p["clean_span"]
                assert texts[p["document_id"]][start:end] == b and p["has_errors"] == (a != b)
                check_reference(a, b, p["operations"])
                if any(
                    op == "INSERT" and len(b[u:v].strip()) >= 4 and any(c.isalnum() for c in b[u:v])
                    for op, i, j, u, v in p["operations"]
                ):
                    p.update(verified=False, reason="long_missing_fragment")
                    quarantine.json(p)
                    missing += 1
                    continue
                if "mixed_alphabet" in p["error_types"] and any(
                    op == "REPLACE"
                    and any(start + u < hi and start + v > lo for lo, hi in tokens[p["document_id"]])
                    for op, i, j, u, v in p["operations"]
                ):
                    p.update(verified=False, reason="mixed_script_identifier")
                    quarantine.json(p)
                    ambiguous_codes += 1
                    continue
                if "damaged_date" in p["error_types"] and not any(
                    op != "KEEP"
                    and (u < m.end() and v > m.start() or u == v and m.start() < u < m.end())
                    for m in re.finditer(r"\d\d\.\d\d\.\d{4}", b)
                    for op, i, j, u, v in p["operations"]
                ):
                    p["error_types"].remove("damaged_date")
                    raw = orjson.dumps(p, option=orjson.OPT_APPEND_NEWLINE)
                by_engine[p["engine"]] += 1
                by_level[p["level"]] += 1
                by_quality[p["quality"]] += 1
                by_label[p["entity_type"] or "none"] += 1
                by_language[p["language"]] += 1
                by_error.update(p["error_types"])
                ops.update(op[0] for op in p["operations"])
                incorrect += int(p["has_errors"])
                checks.append((tune_id(p), p["has_errors"], pairs.size, len(raw), uid, p["level"]))
                pairs.write(raw)
        # Deterministic per-shard 70:30 draw. It changes no underlying row.
        good = sorted(x for x in checks if not x[1])
        target = round(incorrect * 3 / 7) - selected_good
        accepted = {x[4] for x in good[: max(0, target)]}
        selected_good += len(accepted)
        for _, err, offset, size, uid, level in checks:
            if err or uid in accepted:
                index.json(dict(id=uid, offset=offset, bytes=size))
                prepared[level] += 1
        if batch % 10 == 0:
            print("publish", batch, docs.lines, pairs.lines, index.lines, flush=True)
    if not partial:
        assert dict(by_category) == PLAN and len(templates_seen) == len(catalog)
        assert len(images) == 50000 and len(source_ids) == 10000
        assert aggregate["ocr_runs"] == 51000 and aggregate["invalid_checksum_controls"] == 250
        assert index.lines == incorrect + selected_good and 0.25 <= selected_good / index.lines <= 0.35
    assert pairs.lines == sum(by_level.values()) == len(unique) - missing - ambiguous_codes
    manifest = dict(
        dataset="ocr-correction-ru-v1",
        version=1,
        seed=261228,
        release_state="partial" if partial else "verified_local",
        split=None,
        source_commit="c5f3f105afb9116570aa20debf621d0619e6783a",
        programmatic={
            **aggregate,
            "documents": docs.lines,
            "categories": dict(by_category),
            "templates": len(templates_seen),
            "families": len({x["family_id"] for x in catalog}),
            "qualities": list(QUALITIES),
            "tesseract_pages": len(images),
            "rapidocr_pages": aggregate["ocr_runs"] - len(images),
        },
        pairs=dict(
            verified=pairs.lines,
            changed=incorrect,
            unchanged=pairs.lines - incorrect,
            dedup_removed=dup,
            long_missing_to_review=missing,
            mixed_code_to_review=ambiguous_codes,
            skipped_footer=skipped_footer,
            by_level=by_level,
            by_engine=by_engine,
            by_quality=by_quality,
            by_entity=by_label,
            by_error=by_error,
            by_language=by_language,
            operations=ops,
            ground_truth="pre_render",
            verification="automatic_geometry_dp",
        ),
        prepared=dict(
            count=index.lines,
            changed=incorrect,
            unchanged=selected_good,
            unchanged_fraction=selected_good / index.lines,
            by_level=prepared,
        ),
        files={f.p.relative_to(base).as_posix(): f.finish() for f in outputs},
    )
    manifest["files"]["templates/catalog.json"] = dict(
        sha256=filehash(ROOT / "templates" / "catalog.json")
    )
    if (ROOT / "qa" / "noise_coverage.json").exists():
        manifest["synthetic_noise"] = load(ROOT / "qa" / "noise_coverage.json")
    summarize_imagegen(manifest)
    save(base / "manifest.json", manifest)
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true", help="Smoke test into .pilot/export only")
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--imagegen-summary", action="store_true")
    args = p.parse_args()
    if args.imagegen_summary:
        m = ROOT / "manifest.json"
        save(m, summarize_imagegen(load(m)))
    else:
        publish(args.limit, args.partial)
