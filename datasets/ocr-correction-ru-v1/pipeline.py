"""Staged CPU producer and consumer pools. Checkpoints are atomic, per document."""

import os

for k in (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
):
    os.environ[k] = "1"
import sys, time, argparse, gzip, shutil, hashlib, traceback, json
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import deque, Counter
import psutil, orjson
from content_ru import ROOT, stable, plan

QUALITIES = ("clean", "scan", "phone", "low", "extreme")
GiB = 1024**3
RESERVE = 5 * GiB


def resources():
    try:
        swap = psutil.swap_memory().used
    except (RuntimeError, OSError):
        swap = None
    return dict(
        logical=os.cpu_count(),
        physical=psutil.cpu_count(logical=False) or os.cpu_count(),
        free_RAM=psutil.virtual_memory().available,
        total_RAM=psutil.virtual_memory().total,
        free_disk=shutil.disk_usage(ROOT).free,
        swap_used=swap,
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + "." + str(os.getpid()) + ".part")
    tmp.write_bytes(data)
    for attempt in range(6):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * 2**attempt)


def save(p, data):
    raw = orjson.dumps(data, option=orjson.OPT_APPEND_NEWLINE)
    atomic(p, gzip.compress(raw, compresslevel=2, mtime=0) if p.name.endswith(".gz") else raw)


def load(p):
    x = p.read_bytes()
    return orjson.loads(gzip.decompress(x) if p.name.endswith(".gz") else x)


def folder(n, kind="checkpoints"):
    return ROOT / kind / f"{n // 1000:03}" / f"doc-{n:06d}"


def path(n, stage):
    return folder(n) / (stage + ".json.gz")


def is_rapid(job):
    # Stable, stratified second read. Cover each domain and template in the first cycle.
    return job[2] < 20


def file(n, q):
    return folder(n, "images") / (q + (".png" if q == "clean" else ".jpg"))


def run_stage(stage, job):
    n, c, i = job
    target = path(n, stage)
    start = time.monotonic()
    if stage == "render":
        from render import render
        from degrade import degrade

        doc, pix = render(*job)
        blob, param = degrade(pix, "clean", stable(n, "clean"))
        f = file(n, "clean")
        atomic(f, blob)
        doc["clean"] = dict(
            path=f.relative_to(ROOT).as_posix(), params=param, sha256=digest(blob), size=len(blob)
        )
        save(target, doc)
    elif stage == "degrade":
        import cv2
        from degrade import degrade, geometry

        doc = load(path(n, "render"))
        base = cv2.imread(str(file(n, "clean")))
        outputs = {}
        for q in QUALITIES:
            if q == "clean":
                outputs[q] = dict(doc["clean"])
            else:
                blob, param = degrade(base, q, stable(n, q))
                f = file(n, q)
                atomic(f, blob)
                outputs[q] = dict(
                    path=f.relative_to(ROOT).as_posix(),
                    params=param,
                    sha256=digest(blob),
                    size=len(blob),
                )
            outputs[q]["geometry"] = geometry(doc, outputs[q]["params"])
        save(target, outputs)
    elif stage.startswith("ocr."):
        from recognition import read

        engine = stage.split(".")[1]
        out = {}
        for q in QUALITIES:
            out[q] = read(str(file(n, q)), engine)
            assert all(out[q]["text"][w["start"] : w["end"]] == w["text"] for w in out[q]["words"])
        save(target, out)
    elif stage == "align":
        from align import align_document

        save(target, align_document(job))
    else:
        raise ValueError(stage)
    return time.monotonic() - start


def execute(stage, job):
    issues = []
    for attempt in range(3):
        try:
            return run_stage(stage, job), issues
        except Exception:
            issues.append(traceback.format_exc(limit=6))
            time.sleep(0.25 * 2**attempt)
    return None, issues


def log(name, obj):
    p = ROOT / "logs" / name
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("ab") as stream:
        stream.write(
            orjson.dumps(
                dict(at=time.strftime("%Y-%m-%dT%H:%M:%S"), **obj), option=orjson.OPT_APPEND_NEWLINE
            )
        )


def worker_counts(mem, cores, pilot):
    # Reserve RAM for the desktop and the host. Models are lazily loaded in dedicated pools.
    budget = max(4, min(cores - 2, int((mem / 2**20 - 1050) / 144)))
    if pilot:
        budget = min(budget, 12)
    rapid = 1 if budget < 15 else 2
    degrade = 1 if budget < 8 else (2 if budget < 16 else 3)
    render = 1 if budget < 12 else 2
    align = 1 if budget < 15 else 2
    return {
        "render": render,
        "degrade": degrade,
        "ocr.tesseract": max(2, budget - rapid - degrade - render - align),
        "ocr.rapidocr": rapid,
        "align": align,
    }


def run(args):
    info = resources()
    workers = worker_counts(info["free_RAM"], info["physical"], args.pilot)
    jobs = list(plan())[: args.limit]
    if args.pilot:
        jobs = jobs[:10]
    steps = ["render", "degrade", "ocr.tesseract", "ocr.rapidocr", "align"]
    if args.only:
        steps = args.only.split(",")
    if args.pilot and "align" in steps and not (ROOT / "align.py").exists():
        steps.remove("align")
    if args.pilot:
        workers["ocr.rapidocr"] = 1
    if steps == ["align"]:
        workers["align"] = min(6, info["physical"] // 2)
    if args.workers:
        workers.update(json.loads(args.workers))
    todo = {s: deque() for s in steps}
    totals = Counter()
    failures = Counter()
    elapsed = Counter()
    done = Counter()
    current = Counter()
    pools = {}
    pending = {}
    waits = {}
    begin = time.monotonic()
    last = begin
    label = "pilot" if args.pilot else "-".join(steps)
    state = ROOT / "logs" / (label + ".json")

    def status(flag):
        sec = time.monotonic() - begin
        rec = dict(
            status=flag,
            steps=steps,
            workers=workers,
            planned=len(jobs),
            seconds=round(sec, 2),
            completed=dict(totals),
            failed=dict(failures),
            computed=dict(done),
            pool_seconds=dict(elapsed),
            initial=info,
            resources=resources(),
            updated=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        save(state, rec)
        print(flag, round(sec), dict(totals), dict(failures), flush=True)
        return rec

    def advance(job, s):
        # Only stage IDs travel through IPC. The durable queues live on disk.
        if s not in steps:
            complete(job, s)
        elif not args.force and path(job[0], s).is_file():
            totals[s] += 1
            complete(job, s)
        else:
            todo[s].append(job)

    def complete(job, s):
        if s == "render":
            advance(job, "degrade")
        elif s == "degrade":
            waits[job[0]] = 1 + int(is_rapid(job))
            advance(job, "ocr.tesseract")
            if is_rapid(job):
                advance(job, "ocr.rapidocr")
        elif s.startswith("ocr."):
            waits[job[0]] -= 1
            if not waits[job[0]]:
                n = job[0]
                if "align" in steps and not all(
                    path(n, key).exists()
                    for key in ["render", "degrade", "ocr.tesseract"]
                    + (["ocr.rapidocr"] if is_rapid(job) else [])
                ):
                    return
                if "align" in steps:
                    advance(job, "align")

    for job in jobs:
        advance(job, "render")
    print("START", label, info, workers, flush=True)
    status("running")
    try:
        while any(todo.values()) or pending:
            now = time.monotonic()
            if now - last > 15:
                status("running")
                last = now
            if shutil.disk_usage(ROOT).free < RESERVE:
                status("disk_pause")
                raise RuntimeError("Disk reserve reached")
            if psutil.virtual_memory().available < 620 * 2**20:
                if not pending:
                    status("memory_pause")
                    time.sleep(10)
                    continue
            else:
                for s in reversed(steps):
                    if not todo[s]:
                        continue
                    if s == "render" and len(todo.get("degrade", ())) > 48:
                        continue
                    if s not in pools:
                        pools[s] = ProcessPoolExecutor(max_workers=workers[s])
                    while todo[s] and current[s] < 2 * workers[s]:
                        job = todo[s].popleft()
                        pending[pools[s].submit(execute, s, job)] = (s, job)
                        current[s] += 1
            if not pending:
                continue
            for future in wait(pending, timeout=2, return_when=FIRST_COMPLETED).done:
                s, job = pending.pop(future)
                current[s] -= 1
                seconds, issues = future.result()
                if issues:
                    log(
                        "errors.jsonl",
                        dict(job=job, stage=s, errors=issues, recovered=seconds is not None),
                    )
                if seconds is None:
                    failures[s] += 1
                    if failures[s] >= 5 and not done[s]:
                        raise RuntimeError("Repeated initialization failure: " + s)
                else:
                    elapsed[s] += seconds
                    done[s] += 1
                    totals[s] += 1
                    complete(job, s)
    except BaseException:
        status("interrupted")
        raise
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
    report = status("done" if not failures else "incomplete")
    if args.pilot and not failures:
        raw = sum(
            f.stat().st_size
            for job in jobs
            for name in ["images", "checkpoints"]
            for f in folder(job[0], name).iterdir()
        )
        per = {s: round(elapsed[s] / max(done[s], 1), 3) for s in steps}
        full = worker_counts(resources()["free_RAM"], info["physical"], False)
        report.update(
            measured_bytes=raw,
            bytes_projection=raw * 1000,
            seconds_per_document=per,
            full_workers=full,
            estimated_seconds_by_pool={
                s: round(per[s] * (200 if s == "ocr.rapidocr" else 10000) / full[s]) for s in steps
            },
        )
        save(ROOT / "logs" / "benchmark.json", report)
        print(report, flush=True)
    return int(bool(failures))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--only", help="Comma-separated stages to resume or rebuild, in dependency order")
    p.add_argument("--workers", help="Optional JSON of process pool limits")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.force and not args.only:
        p.error("--force needs --only. Rebuild downstream stages as well.")
    if not args.pilot and not (ROOT / "logs" / "benchmark.json").is_file():
        p.error("Run --pilot first")
    import msvcrt

    lock = (ROOT / ("run-" + ("align" if args.only == "align" else "produce") + ".lock")).open("a+b")
    lock.write(b"1")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        return run(args)
    finally:
        lock.close()


if __name__ == "__main__":
    sys.exit(cli())
