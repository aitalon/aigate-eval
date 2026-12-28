"""Offline, process-local OCR adapters for the RU correction corpus."""

import atexit
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

for key in (
    "OMP_THREAD_LIMIT",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

MODELS = Path(__file__).resolve().parents[1] / "models"


@lru_cache(maxsize=12)
def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _linux_path(path):
    p = Path(path).resolve()
    if os.name == "nt":
        if len(p.drive) != 2:
            raise ValueError("WSL requires a local drive")
        return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]
    return str(p)


@lru_cache(maxsize=1)
def _worker():
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3"] if os.name == "nt" else [sys.executable]
    worker = Path(__file__).with_name("libtess_worker.py")
    proc = subprocess.Popen(
        [*command, "-u", _linux_path(worker), _linux_path(MODELS)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def close():
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()

    atexit.register(close)
    return proc


@lru_cache(maxsize=1)
def _native():
    try:
        import tesserocr
    except (ImportError, OSError):
        return None
    api = tesserocr.PyTessBaseAPI(path=str(MODELS), lang="rus+eng", psm=tesserocr.PSM.AUTO)
    atexit.register(api.End)
    return api, tesserocr.tesseract_version().splitlines()[0]


def _tess_read(path):
    native = _native()
    if native is not None:
        from PIL import Image

        api, version = native
        try:
            with Image.open(path) as image:
                api.ClearAdaptiveClassifier()
                api.SetImage(image.convert("L"))
                tsv = api.GetTSVText(0)
        finally:
            api.Clear()
        return tsv, version, "tesserocr"
    proc = _worker()
    try:
        proc.stdin.write(json.dumps(_linux_path(path)) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("libtesseract worker closed its output")
        obj = json.loads(line)
    except (OSError, RuntimeError, ValueError):
        _worker.cache_clear()
        proc.terminate()
        raise
    if "error" in obj:
        raise RuntimeError(obj["error"])
    return obj["tsv"], obj["version"], "libtesseract-wsl" if os.name == "nt" else "libtesseract"


def _words_from_tsv(tsv):
    for row in tsv.splitlines():
        cols = row.split("\t", 11)
        if cols[0] != "5" or len(cols) != 12 or not cols[11].strip():
            continue
        x, y, w, h = map(int, cols[6:10])
        if w > 0 and h > 0:
            yield cols[1:5], cols[11].strip(), [x, y, x + w, y + h], float(cols[10]) / 100


def _assemble(segments):
    words, parts, line, offset, previous = [], [], -1, 0, None
    for group, text, bbox, confidence in segments:
        if group != previous:
            line += 1
        if parts:
            parts.append("\n" if group != previous else " ")
            offset += 1
        previous = group
        parts.append(text)
        words.append(
            dict(
                text=text,
                bbox=bbox,
                confidence=round(max(0.0, min(1.0, confidence)), 6),
                start=offset,
                end=offset + len(text),
                line=line,
            )
        )
        offset += len(text)
    return "".join(parts), words


def read(path: str, engine: str) -> dict:
    """Recognize one page. Coordinates are in original pixels, spans are half-open."""
    started = perf_counter()
    if engine == "tesseract":
        tsv, version, implementation = _tess_read(path)
        params = dict(
            implementation=implementation,
            languages="rus+eng",
            psm=3,
            threads=1,
            grayscale=True,
            models={k: _sha(MODELS / (k + ".traineddata")) for k in ("rus", "eng")},
        )
        text, words = _assemble(_words_from_tsv(tsv))
        granularity = "word"
    elif engine == "rapidocr":
        from .rapid import recognize

        text, words, granularity, version, params = recognize(path)
    else:
        raise ValueError(f"Unknown engine: {engine}")
    return dict(
        engine=engine,
        version=version,
        params=params,
        text=text,
        words=words,
        granularity=granularity,
        elapsed_ms=round((perf_counter() - started) * 1000, 3),
    )
