"""Lossless Git distribution. Plain Python restores JSONL, OpenCV rebuilds the five raster variants."""

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "snapshot"
PAGES = BUNDLE / "pages"
TEXTS = (
    "pairs.jsonl",
    "documents.jsonl",
    "prepared.index.jsonl",
    "checksums.jsonl",
    "review/publish.jsonl",
)
QUALITIES = ("clean", "scan", "phone", "low", "extreme")
BATCH = 250
N = 10000
LIMIT = 48 * 1024**2


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def required(ok, detail):
    if not ok:
        raise ValueError(detail)


def save_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())
    tmp.replace(p)


def part_meta(p):
    size = p.stat().st_size
    required(size < LIMIT, p)
    return dict(file=p.relative_to(BUNDLE).as_posix(), bytes=size, sha256=sha_file(p))


def jobs_per_part(k):
    return range(k * BATCH + 1, (k + 1) * BATCH + 1)


def entry(zip_file, name, payload):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    zip_file.writestr(info, payload)


def stage_name(n):
    return f"{n // 1000:03d}/doc-{n:06d}"


def image_name(n, q):
    return "images/" + stage_name(n) + "/" + q + (".png" if q == "clean" else ".jpg")


def put(path, raw):
    if path.exists():
        required(sha_file(path) == sha(raw), "Refusing to replace differing local file " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(raw)
    tmp.replace(path)


def check_raster(n, encoded, manifest, restore=False):
    import numpy as np
    import cv2
    from degrade import degrade

    base = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    required(base is not None, n)
    for q in QUALITIES:
        meta = manifest[q]
        rel = image_name(n, q)
        required(rel == meta["path"], rel)
        payload, _ = degrade(base, q, meta["params"]["seed"])
        required(sha(payload) == meta["sha256"], f"Raster mismatch: {rel}. Use the locked CPU runtime.")
        if restore:
            put(ROOT / rel, payload)


def pack_pages(k):
    from PIL import Image
    from render import render
    from content_ru import plan
    from degrade import degrade

    jobs = {j[0]: j for j in plan()}
    name = PAGES / f"pages-{k:03d}.zip"
    pending = name.with_suffix(".part")
    count = 0
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_STORED) as archive:
        for n in jobs_per_part(k):
            prefix = stage_name(n)
            source = ROOT / "checkpoints" / prefix
            manifest = None
            for item in sorted(source.glob("*.json.gz")):
                data = item.read_bytes()
                entry(archive, "checkpoints/" + prefix + "/" + item.name, data)
                if item.name == "degrade.json.gz":
                    manifest = json.loads(gzip.decompress(data))
                count += 1
            required(manifest is not None, prefix)
            # Re-run the typesetter independently before accepting the compact original.
            _, bgr = render(*jobs[n])
            raw = degrade(bgr, "clean", manifest["clean"]["params"]["seed"])[0]
            required(sha(raw) == manifest["clean"]["sha256"], "Re-render differs: " + prefix)
            image = Image.fromarray(bgr[:, :, ::-1].copy())
            stream = io.BytesIO()
            image.save(stream, "WEBP", lossless=True, method=1)
            encoded = stream.getvalue()
            check_raster(n, encoded, manifest)
            entry(archive, "images/" + prefix + "/clean.webp", encoded)
    required(pending.stat().st_size < LIMIT, pending)
    pending.replace(name)
    result = dict(
        **part_meta(name),
        first=k * BATCH + 1,
        last=(k + 1) * BATCH,
        checkpoints=count,
        verified_images=BATCH * 5,
    )
    print("Stored pages", k, result["bytes"], flush=True)
    return result


def page_parts(workers):
    PAGES.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(pack_pages, range(N // BATCH)))
    required(sum(x["checkpoints"] for x in parts) == 40200, "incomplete OCR states")
    save_json(BUNDLE / "pages.json", dict(documents=N, verified_images=N * 5, parts=parts))


def split_text(name, expected):
    dest = BUNDLE / "text"
    dest.mkdir(exist_ok=True, parents=True)
    all_hash = hashlib.sha256()
    parts = []
    records = 0
    with (ROOT / name).open("rb") as src:
        while True:
            block = src.readlines(60 * 1024**2)
            if not block:
                break
            records += len(block)
            raw = b"".join(block)
            all_hash.update(raw)
            p = dest / f"{Path(name).name}.{len(parts):03}.gz"
            tmp = p.with_suffix(".part")
            with tmp.open("wb") as stream:
                with gzip.GzipFile(
                    filename="", fileobj=stream, mode="wb", compresslevel=6, mtime=0
                ) as z:
                    z.write(raw)
            required(tmp.stat().st_size < LIMIT, tmp)
            tmp.replace(p)
            parts.append(dict(**part_meta(p), records=len(block)))
            del raw, block
    required(expected["sha256"] == all_hash.hexdigest() and expected["records"] == records, name)
    return dict(sha256=expected["sha256"], records=records, parts=parts)


def pack_text():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    mapping = {k: split_text(k, manifest["files"][k]) for k in TEXTS}
    save_json(BUNDLE / "text.json", mapping)


def checked_path(item):
    p = (BUNDLE / item["file"]).resolve()
    required(
        p.is_relative_to(BUNDLE.resolve())
        and p.stat().st_size == item["bytes"]
        and sha_file(p) == item["sha256"],
        item["file"],
    )
    return p


def restore_text(verify_only=False):
    mapping = json.loads((BUNDLE / "text.json").read_bytes())
    manifest = json.loads((ROOT / "manifest.json").read_bytes())["files"]
    for name in TEXTS:
        rec = mapping[name]
        required(
            rec["sha256"] == manifest[name]["sha256"] and rec["records"] == manifest[name]["records"],
            "Archive metadata differs from manifest: " + name,
        )
        dest = ROOT / name
        exists = dest.exists()
        if exists and not verify_only:
            required(sha_file(dest) == rec["sha256"], "Different file already present: " + name)
        tmp = dest.with_suffix(dest.suffix + ".part")
        write = not (verify_only or exists)
        if write:
            dest.parent.mkdir(exist_ok=True, parents=True)
        h = hashlib.sha256()
        lines = 0
        with tmp.open("wb") if write else open(os.devnull, "wb") as out:
            for item in rec["parts"]:
                with gzip.open(checked_path(item), "rb") as z:
                    while buf := z.read(1048576):
                        h.update(buf)
                        lines += buf.count(b"\n")
                        out.write(buf)
        required(rec["sha256"] == h.hexdigest() and lines == rec["records"], name)
        if write:
            tmp.replace(dest)
        print(name, lines, "OK", flush=True)


def restore_pages(args):
    k, part, verify_only = args
    p = checked_path(part)
    count = 0
    with zipfile.ZipFile(p) as z:
        for n in jobs_per_part(k):
            prefix = stage_name(n)
            folder = "checkpoints/" + prefix + "/"
            for s in ("render", "degrade", "ocr.tesseract", "ocr.rapidocr", "align"):
                rel = folder + s + ".json.gz"
                if s == "ocr.rapidocr" and rel not in z.NameToInfo:
                    continue
                data = z.read(rel)
                if not verify_only:
                    put(ROOT / rel, data)
                if s == "degrade":
                    meta = json.loads(gzip.decompress(data))
                count += 1
            check_raster(n, z.read("images/" + prefix + "/clean.webp"), meta, restore=not verify_only)
        required(count == part["checkpoints"] and len(z.infolist()) == BATCH + count, p)
    print("Checked raster and OCR archive", k, flush=True)
    return count


def full(verify_only, workers):
    info = json.loads((BUNDLE / "pages.json").read_bytes())
    required(info["documents"] == N and len(info["parts"]) == N // BATCH, "page count")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = list(
            pool.map(restore_pages, [(i, v, verify_only) for i, v in enumerate(info["parts"])])
        )
    required(sum(counts) == 40200, "checkpoints missing")
    if not verify_only:
        subprocess.run([sys.executable, "-B", "shard.py"], check=True, cwd=ROOT)
        subprocess.run([sys.executable, "-B", "validate.py", "--deep"], check=True, cwd=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack-pages", "pack-text", "restore", "verify"))
    p.add_argument("--all", action="store_true", help="Also restore/check images and raw OCR")
    p.add_argument("--workers", type=int, default=min(6, max(2, (os.cpu_count() or 4) // 2)))
    args = p.parse_args()
    if args.action == "pack-pages":
        page_parts(args.workers)
    elif args.action == "pack-text":
        pack_text()
        restore_text(True)
    else:
        verify = args.action == "verify"
        if not verify:
            required(
                shutil.disk_usage(ROOT).free > (10 if args.all else 3) * 1024**3, "Not enough disk space"
            )
        restore_text(verify)
        if args.all:
            full(verify, args.workers)
