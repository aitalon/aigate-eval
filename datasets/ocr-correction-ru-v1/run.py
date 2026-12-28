"""Idempotent local runner. --finish-active waits for the three already started jobs."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from pipeline import ROOT, load, resources, GiB


def command(*args):
    print("RUN", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", *args], cwd=ROOT, check=True)


def wait_for_outputs():
    paths = [
        ROOT / "logs" / s
        for s in ["render-degrade-ocr.tesseract-ocr.rapidocr.json", "align-watch.json", "export.json"]
    ]
    snapshot = None
    last = time.monotonic()
    while True:
        states = [load(p) for p in paths]
        if all(s["status"] == "done" for s in states):
            assert states[2]["batches"] == states[2]["expected"] == 200
            return
        if any(s["status"] not in ("running", "memory_pause", "done") for s in states):
            raise RuntimeError(
                "A pipeline stage stopped. Check logs/errors.jsonl and resume with run.py"
            )
        state = [s.get("completed", s.get("remaining", s.get("batches"))) for s in states]
        if snapshot != state:
            last = time.monotonic()
            snapshot = state
            print("Progress", state, flush=True)
        elif time.monotonic() - last > 900:
            raise RuntimeError("No progress for 15 minutes. Check available memory and worker logs")
        time.sleep(20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--finish-active", action="store_true")
    p.add_argument("--aimask", type=Path, help="AIMask checkout for the independent routing audit")
    p.add_argument("--skip-imagegen", action="store_true")
    args = p.parse_args()
    if args.finish_active:
        wait_for_outputs()
    else:
        command("qa/test_contracts.py")
        command("qa/check.py")
        if not (ROOT / "logs" / "benchmark.json").exists():
            command("pipeline.py", "--pilot")
        bm = load(ROOT / "logs" / "benchmark.json")
        if (
            not (ROOT / "shards" / "0199.json").exists()
            and resources()["free_disk"] < 6 * GiB + bm["bytes_projection"] * 2
        ):
            raise RuntimeError("Insufficient free space under conservative pilot projection")
        command("pipeline.py")
        command("shard.py")
    command("qa/noise.py")
    if args.aimask:
        command(
            "recognition/aimask_route.py", "--templates", "20", "--aimask", str(args.aimask.resolve())
        )
    if not args.skip_imagegen:
        command("imagegen_ocr.py")
        if (ROOT / "imagegen" / "summary.json").exists():
            command("qa/verify_imagegen.py")
    command("publish.py")
    command("validate.py", "--deep")
    command("qa/coverage.py")
    command("viewer.py")
    command("viewer.py", "--portable")
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
