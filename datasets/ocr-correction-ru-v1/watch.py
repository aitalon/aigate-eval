"""Consume completed, locally persisted producer jobs, with at most 2 jobs per worker queued."""

import sys, time, psutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pipeline import RESERVE, ROOT, execute, is_rapid, load, log, path, plan, resources, save
import msvcrt


def watch():
    all_jobs = list(plan())
    remaining = {j[0]: j for j in all_jobs if not path(j[0], "align").exists()}
    pending = {}
    start = time.monotonic()
    stats = ROOT / "logs" / "align-watch.json"
    producer = ROOT / "logs" / "render-degrade-ocr.tesseract-ocr.rapidocr.json"
    nworkers = min(3, max(2, resources()["physical"] // 12))
    last = 0
    failures = 0
    with ProcessPoolExecutor(max_workers=nworkers) as pool:
        while remaining or pending:
            now = time.monotonic()
            if now - last > 15:
                last = now
                info = resources()
                if info["free_disk"] < RESERVE:
                    raise RuntimeError("Disk reserve reached")
                save(
                    stats,
                    dict(
                        status="running",
                        remaining=len(remaining) + len(pending),
                        failed=failures,
                        seconds=round(now - start),
                        resources=info,
                    ),
                )
                print(round(now - start), len(remaining), failures, flush=True)
            if psutil.virtual_memory().available < 720 * 2**20:
                time.sleep(4)
                continue
            if len(pending) < 2 * nworkers:
                # Monotone, domain-interleaved producer order. Do not block the tail
                # of the Tesseract queue on the smaller and slower RapidOCR queue.
                missing = 0
                available = []
                for n, j in remaining.items():
                    if is_rapid(j) and not path(n, "ocr.rapidocr").exists():
                        continue
                    if not path(n, "ocr.tesseract").exists():
                        missing += 1
                        if missing > 60:
                            break
                        continue
                    available.append(j)
                    if len(available) + len(pending) >= 2 * nworkers:
                        break
                for j in available:
                    remaining.pop(j[0])
                    pending[pool.submit(execute, "align", j)] = j
            if pending:
                for f in wait(pending, timeout=3, return_when=FIRST_COMPLETED).done:
                    job = pending.pop(f)
                    sec, issues = f.result()
                    if issues:
                        log(
                            "errors.jsonl",
                            dict(job=job, stage="align", errors=issues, recovered=sec is not None),
                        )
                    if sec is None:
                        failures += 1
                    if failures >= 5:
                        raise RuntimeError("Alignment failed repeatedly")
            elif remaining:
                if producer.exists() and load(producer)["status"] != "running":
                    print("Waiting for missing OCR checkpoints", len(remaining))
                    break
                time.sleep(4)
    save(
        stats,
        dict(
            status="done" if not failures and not remaining else "incomplete",
            failed=failures,
            remaining=len(remaining),
            seconds=round(time.monotonic() - start),
        ),
    )
    return int(bool(failures or remaining))


if __name__ == "__main__":
    lock = (ROOT / "run-align.lock").open("a+b")
    lock.write(b"1")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        sys.exit(watch())
    finally:
        lock.close()
