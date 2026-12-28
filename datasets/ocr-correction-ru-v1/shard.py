"""Check raw assets and export validated fragments without loading a corpus into RAM."""

import argparse, gzip, hashlib, shutil, sys, time, traceback, psutil, orjson
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pipeline import QUALITIES, RESERVE, ROOT, digest, file, is_rapid, load, log, path, plan, save
from align import LD, operations, errors
import re, io
from contextlib import ExitStack
from PIL import Image

BATCH = 50
PRIORITY = dict(entity=6, document=5, block=4, line=3, word=2, character=1)


def prefix(batch):
    return ROOT / "shards" / f"{batch:04d}"


def source_doc(doc, media, reads, n):
    row = doc.copy()
    row.pop("clean")
    row["images"] = [{k: v for k, v in media[q].items() if k != "geometry"} for q in QUALITIES]
    row["annotations"] = path(n, "degrade").relative_to(ROOT).as_posix()
    row["alignment"] = path(n, "align").relative_to(ROOT).as_posix()
    row["ocr"] = {eng: path(n, "ocr." + eng).relative_to(ROOT).as_posix() for eng in reads}
    return row


def checked(doc, media, reads, n):
    t = doc["text"]
    assert doc["document_id"] == f"doc-{n:06}"
    assert bool(doc["category"] != "negative" or not doc["entities"])
    for ent in doc["entities"]:
        assert t[ent["start"] : ent["end"]] == ent["text"]
    for ln in doc["lines"]:
        assert len(ln["x"]) == 1 + ln["end"] - ln["start"]
        assert all(i <= j for i, j in zip(ln["x"], ln["x"][1:]))
    for q, im in media.items():
        raw = file(n, q).read_bytes()
        assert digest(raw) == im["sha256"] and len(raw) == im["size"]
        with Image.open(io.BytesIO(raw)) as page:
            assert page.size == (im["params"]["width"], im["params"]["height"])
            page.verify()
        for key, val in im["geometry"].items():
            assert len(val["quads"]) == len(doc[key])
            for poly in val["quads"]:
                assert len(poly) == 4 and all(
                    -1 <= x <= im["params"]["width"] + 1 and -1 <= y <= im["params"]["height"] + 1
                    for x, y in poly
                )
        for eng in reads:
            o = reads[eng][q]
            assert o["engine"] == eng and o["elapsed_ms"] >= 0
            for w in o["words"]:
                x, y, a, b = w["bbox"]
                assert 0 <= x < a <= im["params"]["width"] and 0 <= y < b <= im["params"]["height"]
                assert 0 <= w["confidence"] <= 1
                assert o["text"][w["start"] : w["end"]] == w["text"]


def transform(x, y, m):
    k = x * m[2][0] + y * m[2][1] + m[2][2]
    return [
        round((x * m[0][0] + y * m[0][1] + m[0][2]) / k, 1),
        round((x * m[1][0] + y * m[1][1] + m[1][2]) / k, 1),
    ]


def clean_quad(d, u, v, mat):
    first = next(line for line in d["lines"] if line["end"] > u)
    if first["end"] >= v:
        x, y = first["x"][u - first["start"]], first["bbox"][1]
        a, b = first["x"][v - first["start"]], first["bbox"][3]
    else:
        boxes = [ln["bbox"] for ln in d["lines"] if ln["start"] < v and ln["end"] > u]
        x = min(bb[0] for bb in boxes)
        y = min(bb[1] for bb in boxes)
        a = max(bb[2] for bb in boxes)
        b = max(bb[3] for bb in boxes)
    return [transform(px, py, mat) for px, py in [(x, y), (a, y), (a, b), (x, b)]]


def row(d, o, q, item, im, uid):
    level, i, j, u, v, wi, wj, conf, score, etype = item
    x = o["text"][i:j]
    y = d["text"][u:v]
    # Run-length spans [operation, OCR left, OCR right, GT left, GT right].
    ops = operations(x, y)
    assert ops[0][1] == ops[0][3] == 0 and ops[-1][2] == len(x) and ops[-1][4] == len(y)
    assert all(x[a:b] == y[c:e] for op, a, b, c, e in ops if op == "KEEP")
    assert all(b == a2 and e == c2 for (_, _, b, _, e), (_, a2, _, c2, _) in zip(ops, ops[1:]))
    boxes = [w["bbox"] for w in o["words"][wi : wj + 1]]
    bbox = [
        min(z[0] for z in boxes),
        min(z[1] for z in boxes),
        max(z[2] for z in boxes),
        max(z[3] for z in boxes),
    ]
    script = (
        "ru-en"
        if re.search("[a-zA-Z]", x + y) and re.search("[а-яА-ЯёЁ]", x + y)
        else (
            "en" if re.search("[a-zA-Z]", x + y) else "ru" if re.search("[а-яА-ЯёЁ]", x + y) else "und"
        )
    )
    return dict(
        id="ru1-" + uid,
        document_id=d["document_id"],
        template_id=d["template_id"],
        family_id=d["family_id"],
        page=1,
        category=d["category"],
        level=level,
        ocr_text=x,
        clean_text=y,
        entity_type=etype,
        engine=o["engine"],
        version=o["version"],
        quality=q,
        confidence=conf,
        alignment_score=score,
        has_errors=x != y,
        error_types=errors(x, y, ops, etype),
        source="synthetic_render",
        verified=True,
        verification="automatic_geometry_dp",
        ground_truth="pre_render",
        language=script,
        left_context=o["text"][max(0, i - 44) : i],
        right_context=o["text"][j : j + 44],
        operations=ops,
        ocr_span=[i, j],
        clean_span=[u, v],
        ocr_word_range=[wi, wj + 1],
        ocr_bbox=bbox,
        clean_quad=clean_quad(d, u, v, im["params"]["homography"]),
        cer=round(LD.distance(x, y) / len(y), 5),
        wer=round(LD.distance(x.split(), y.split()) / max(1, len(y.split())), 5),
        degradation_ref=d["document_id"] + "#" + q,
    )


def emit_job(job, streams, counts, hashes):
    n = job[0]
    d = load(path(n, "render"))
    meta = load(path(n, "degrade"))
    align = load(path(n, "align"))
    reads = {eng: load(path(n, "ocr." + eng)) for eng in align}
    checked(d, meta, reads, n)
    assert set(meta) == set(QUALITIES)
    assert set(reads) == ({"tesseract", "rapidocr"} if is_rapid(job) else {"tesseract"})
    write = lambda name, obj: streams[name].write(orjson.dumps(obj, option=orjson.OPT_APPEND_NEWLINE))
    write("documents", source_doc(d, meta, reads, n))
    hashes.extend([meta[q]["sha256"] for q in QUALITIES])
    counts["documents"] += 1
    counts["images"] += len(meta)
    counts["entities"] += len(d["entities"])
    counts["invalid_checksum_controls"] += int(d["invalid_checksum_control"])
    counts["ocr_runs"] += len(reads) * len(QUALITIES)
    truth = d["text"]
    best = {}
    for eng, dct in align.items():
        for q, result in dct.items():
            o = reads[eng][q]
            rec = dict(
                document_id=d["document_id"],
                engine=eng,
                quality=q,
                verified=False,
                review=result["review"],
                unassigned_ocr_word_indices=result["unassigned"],
            )
            if rec["review"] or rec["unassigned_ocr_word_indices"]:
                write("review", rec)
            counts["review_spans"] += len(rec["review"])
            counts["unassigned_ocr_words"] += len(result["unassigned"])
            for item in result["candidates"]:
                level, i, j, u, v, wi, wj, confidence, score, etype = item
                x, y = o["text"][i:j], truth[u:v]
                assert x and y and o["words"][wi]["start"] <= i < j <= o["words"][wj]["end"]
                # A layout-only difference (e.g. two spaces between cells) must not be learnt.
                if x != y and " ".join(x.split()) == " ".join(y.split()) and "\n" not in x + y:
                    continue
                if not x.strip() or not y.strip():
                    continue
                if level == "character" and (x.isspace() or y.isspace()):
                    continue
                reason = None
                if score < 0.72:
                    reason = "low_score"
                if level == "character" and x != y and (x.isdigit() or y.isdigit()):
                    reason = "digit_without_field"
                if level in ("word", "line", "entity", "block", "document") and x != y:
                    for op, l, r, a, b in operations(x, y):
                        if op == "KEEP":
                            continue
                        # A visual lookalike inside an arbitrary mixed identifier can be intentional.
                        if any(z.isdigit() for z in x[l:r] + y[a:b]):
                            if not etype or etype in (
                                "PII.VIN",
                                "PII.VEHICLE_REGISTRATION",
                                "CONFIDENTIAL.BUSINESS",
                            ):
                                reason = "ambiguous_identifier"
                if reason:
                    write(
                        "review",
                        dict(
                            document_id=d["document_id"],
                            engine=eng,
                            quality=q,
                            verified=False,
                            review=[[level, i, j, u, v, reason, score, etype]],
                            unassigned_ocr_word_indices=[],
                        ),
                    )
                    counts["review_spans"] += 1
                    continue
                key = (u, v, x)
                rank = (PRIORITY[level], score, confidence)
                if key not in best or rank > best[key][0]:
                    best[key] = (rank, eng, q, item)
    seen = set()
    for (u, v, x), (_, eng, q, item) in best.items():
        # A context-distinct occurrence, independent of origin, engine and quality.
        ident = orjson.dumps([truth[max(0, u - 44) : u], x, truth[u:v], truth[v : v + 44]])
        uid = hashlib.sha256(ident).hexdigest()[:32]
        if uid in seen:
            continue
        seen.add(uid)
        pair = row(d, reads[eng][q], q, item, meta[q], uid)
        counts["validated_before_global_dedup"] += 1
        write("verified", pair)


def batch_export(batch, jobs):
    files = ("documents", "verified", "review")
    stem = prefix(batch)
    stem.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    hashes = []
    with ExitStack() as stack:
        streams = {
            k: stack.enter_context(
                gzip.GzipFile(
                    filename=str(stem) + "." + k + ".jsonl.gz.part", mode="wb", compresslevel=2, mtime=0
                )
            )
            for k in files
        }
        for job in jobs:
            emit_job(job, streams, counts, hashes)
    meta = {}
    for k in files:
        p = Path(str(stem) + "." + k + ".jsonl.gz")
        Path(str(p) + ".part").replace(p)
        meta[k] = digest(p.read_bytes())
    assert len(set(hashes)) == 5 * len(jobs)
    save(
        stem.with_suffix(".json"),
        dict(batch=batch, counts=dict(counts), sha256=meta, jobs=[job[0] for job in jobs]),
    )
    return counts


def follow(limit, force=False):
    jobs = list(plan())[:limit]
    batches = {i // BATCH: jobs[i : i + BATCH] for i in range(0, len(jobs), BATCH)}
    total = len(batches)
    ready = []
    delayed = set()
    for index in list(batches):
        stamp = prefix(index).with_suffix(".json")
        if not force and stamp.exists() and load(stamp)["jobs"] == [j[0] for j in batches[index]]:
            batches.pop(index)

    def status(flag):
        save(
            ROOT / "logs" / "export.json",
            dict(
                status=flag,
                batches=total - len(batches),
                expected=total,
                errors=sorted(delayed),
                at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            ),
        )

    with ProcessPoolExecutor(max_workers=2) as pool:
        while batches:
            status("running")
            if shutil.disk_usage(ROOT).free < RESERVE:
                raise RuntimeError("Disk reserve")
            if psutil.virtual_memory().available < 800 * 2**20:
                time.sleep(5)
                continue
            ready = []
            for index, jobs_in_batch in batches.items():
                if index in delayed:
                    continue
                if all(path(j[0], "align").exists() for j in reversed(jobs_in_batch)):
                    ready.append(index)
                    if len(ready) >= 4:
                        break
            if not ready:
                state = ROOT / "logs" / "align-watch.json"
                if len(delayed) == len(batches) or (
                    state.exists() and load(state)["status"] != "running"
                ):
                    break
                time.sleep(6)
                continue
            work = {i: pool.submit(batch_export, i, batches[i]) for i in ready}
            for i, f in work.items():
                try:
                    counts = f.result()
                except Exception:
                    log("errors.jsonl", dict(batch=i, stage="export", error=traceback.format_exc()))
                    delayed.add(i)
                    if len(delayed) > 3:
                        raise
                else:
                    batches.pop(i)
                    print(i, counts, flush=True)
    status("incomplete" if batches else "done")
    return int(bool(batches))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    sys.exit(follow(args.limit, args.force))
