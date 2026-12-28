"""Audit a cached dual-engine batch using AIMask's real RouteEngine, without rerunning OCR.

From the corpus directory, with the same Python major/minor as the AIMask checkout:
  python -B recognition/aimask_route.py --aimask PATH_TO_AIMASK --probe
  python -B recognition/aimask_route.py --aimask PATH_TO_AIMASK
No data or source files are written into AIMask.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import hashlib
import io
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = (1, 1001, 2001, 3001, 4001, 5501, 6501, 7501, 8501, 9001)
QUALITIES = ("clean", "scan", "phone", "low", "extreme")
REPORT = Path(__file__).with_name("aimask_audit.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def page_from(path):
    from PIL import Image
    from aimask_ocr_mask.runtime import DecodedOcrPage

    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as image:
        return DecodedOcrPage(
            page_id="page.1",
            media_type=Image.MIME[image.format],
            source_sha256="sha256:" + digest(payload),
            width_px=image.width,
            height_px=image.height,
            content=payload,
        )


def page_result(page, record):
    from aimask_shared.contracts import OcrLayoutBlock, OcrLine, OcrPageResult, OcrWord
    from aimask_ocr_mask.ppocr_backends import _clamp_polygon, _language

    def rect(x0, y0, x1, y1):
        if not (0 <= x0 < x1 <= page.width_px and 0 <= y0 < y1 <= page.height_px):
            raise ValueError("OCR bounding box outside the source page")
        return _clamp_polygon(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), page.width_px, page.height_px)

    text = record["text"]
    words, lines, blocks = [], [], []
    for _, items in groupby(record["words"], key=lambda w: w["line"]):
        tokens = list(items)
        ids = []
        for w in tokens:
            if w["text"] != text[w["start"] : w["end"]]:
                raise ValueError("Inconsistent text offset in OCR checkpoint")
            wid = f"word.{len(words) + 1:06d}"
            ids.append(wid)
            words.append(
                OcrWord(
                    word_id=wid,
                    text=w["text"],
                    language=_language(w["text"]),
                    confidence=w["confidence"],
                    polygon=rect(*w["bbox"]),
                )
            )
        a, b, c, d = zip(*(w["bbox"] for w in tokens))
        box = rect(min(a), min(b), max(c), max(d))
        score = sum(w["confidence"] for w in tokens) / len(tokens)
        lid = f"line.{len(lines) + 1:06d}"
        lines.append(
            OcrLine(
                line_id=lid,
                text=text[tokens[0]["start"] : tokens[-1]["end"]],
                polygon=box,
                confidence=score,
                word_ids=tuple(ids),
            )
        )
        blocks.append(
            OcrLayoutBlock(
                block_id=f"block.{len(blocks) + 1:06d}",
                block_type="text",
                polygon=box,
                confidence=score,
                line_ids=(lid,),
            )
        )
    return OcrPageResult(
        page_id=page.page_id,
        source_sha256=page.source_sha256,
        width_px=page.width_px,
        height_px=page.height_px,
        orientation_degrees=0,
        orientation_confidence=0.0,
        words=tuple(words),
        lines=tuple(lines),
        blocks=tuple(blocks),
    )


@dataclass
class CachedEngine:
    engine_id: str
    record: dict
    calls: list

    @property
    def engine_version(self):
        return self.record["version"]

    def recognize_page(self, page, hints):
        from aimask_ocr_mask.engine_runtime import EngineCost, EngineRecognition

        self.calls.append(self.engine_id)
        return EngineRecognition(
            result=page_result(page, self.record),
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            cost=EngineCost(self.record["elapsed_ms"] / 1000, 0.0),
        )


def route(page, primary, fallback):
    from aimask_ocr_mask.engine_runtime import OcrHints, RouteEngine
    from aimask_ocr_mask.ocr_route import (
        page_image_stats,
        resolve_photo_second_read,
        mean_word_confidence,
    )
    from aimask_ocr_mask.page_pixels import shared_page_decode

    if primary["engine"] != "tesseract" or fallback["engine"] != "rapidocr":
        raise ValueError("Unexpected checkpoint engine")
    calls = []
    model = RouteEngine(
        CachedEngine("tesseract", primary, calls),
        CachedEngine("rapid_small_cyr", fallback, calls),
        photo_second_read=resolve_photo_second_read({}),
        recheck=None,
    )
    hints = OcrHints(("ru", "en"), time.monotonic() + 30, threading.Event())
    with shared_page_decode():
        stats = page_image_stats(page)
        choice = model.recognize_page(page, hints)
    confidence = mean_word_confidence(tuple((w["text"], w["confidence"]) for w in primary["words"]))
    return dict(
        image_sha256=page.source_sha256,
        stats=asdict(stats),
        mean_tesseract_confidence=confidence,
        route=choice.route,
        reasons=choice.reasons,
        selected_engine=choice.engine_id,
        cached_reads_used=calls,
        selected_version=choice.engine_version,
        words=len(choice.result.words),
        output_sha256=digest(choice.result.model_dump_json().encode("utf-8")),
    )


def run_batch(count):
    from aimask_ocr_mask import engine_runtime, ocr_route, engines

    pages, checkpoints = [], {}
    for n in (first + index for index in range(count) for first in BATCH):
        doc = f"doc-{n:06d}"
        bucket = Path(f"{n // 1000:03d}") / doc
        readings = []
        for engine in ("tesseract", "rapidocr"):
            path = ROOT / "checkpoints" / bucket / f"ocr.{engine}.json.gz"
            data = path.read_bytes()
            checkpoints[path.relative_to(ROOT).as_posix()] = digest(data)
            readings.append(json.loads(gzip.decompress(data)))
        degradation = json.loads(
            gzip.decompress((ROOT / "checkpoints" / bucket / "degrade.json.gz").read_bytes())
        )
        for quality in QUALITIES:
            filename = quality + (".png" if quality == "clean" else ".jpg")
            path = ROOT / "images" / bucket / filename
            page = page_from(path)
            if page.source_sha256 != "sha256:" + degradation[quality]["sha256"]:
                raise ValueError(f"Page checksum mismatch at {path}")
            row = route(page, readings[0][quality], readings[1][quality])
            pages.append(
                dict(document_id=doc, quality=quality, image=path.relative_to(ROOT).as_posix(), **row)
            )
    if len({p["image_sha256"] for p in pages}) != len(pages):
        raise ValueError("Duplicate images in audit batch")
    report = dict(
        source="aimask_ocr_mask.engine_runtime.RouteEngine.recognize_page",
        default_route=engines.DEFAULT_ROUTE,
        thresholds=asdict(ocr_route.RouteThresholds()),
        scope="Route selection and photo merging over cached upright OCR. Not end-to-end AIMask.",
        excluded=["orientation retries", "regional recheck", "specialists", "post-correction"],
        added_ocr_runs=0,
        source_hashes={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (engine_runtime, ocr_route, engines)
        },
        checkpoints=checkpoints,
        count=len(pages),
        engines=Counter(p["selected_engine"] for p in pages),
        reasons=Counter(reason for p in pages for reason in p["reasons"]),
        pages=pages,
    )
    temp = REPORT.with_suffix(".json.part")
    temp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(REPORT)
    print(len(pages), report["engines"], report["reasons"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--templates", type=int, choices=range(1, 21), default=20, help="Dual-engine docs per category"
    )
    parser.add_argument("--aimask", type=Path, required=True, help="Local AIMask checkout root")
    parser.add_argument("--probe", action="store_true", help="Only measure .pilot PNGs, no OCR")
    args = parser.parse_args()
    project = args.aimask.resolve()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(project / "shared"), str(project / "ocr-mask" / "src")]
    if sys.platform == "win32":
        sys.path.append(str(project / ".venv" / "Lib" / "site-packages"))
    import cv2

    cv2.setNumThreads(1)
    from aimask_ocr_mask import engine_runtime, ocr_route

    if not Path(engine_runtime.__file__).is_relative_to(project):
        raise RuntimeError("AIMask import came from another checkout")
    if args.probe:
        rule = ocr_route.ThresholdPageQualityRule()
        files = sorted((ROOT / ".pilot").glob("*.png"))
        if not files:
            raise RuntimeError("No pilot pages")
        for path in files:
            stats = ocr_route.page_image_stats(page_from(path))
            print(path.name, stats.long_edge_px, rule.before(stats))
    else:
        run_batch(args.templates)


if __name__ == "__main__":
    main()
