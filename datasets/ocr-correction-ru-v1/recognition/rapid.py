"""AIMask rapid_small_cyr CPU backend parameters for upright document pages."""

from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from . import MODELS, _sha


@lru_cache(maxsize=1)
def _runtime():
    import cv2
    import onnxruntime
    import rapidocr

    cv2.setNumThreads(1)
    bundled = Path(rapidocr.__file__).resolve().parent / "models"
    paths = {
        "Det": bundled / "PP-OCRv6_det_small.onnx",
        "Cls": bundled / "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "Rec": MODELS / "cyrillic_PP-OCRv5_rec_mobile.onnx",
    }
    hashes = {path.name: _sha(path) for path in paths.values()}
    params = {
        "Global.max_side_len": 3000,
        "Global.text_score": 0.1,
        "Global.log_level": "error",
        "Rec.rec_batch_num": 1,
        "EngineConfig.onnxruntime.use_cuda": False,
        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    runtime = rapidocr.RapidOCR(params={**params, **{k + ".model_path": p for k, p in paths.items()}})
    return (
        runtime,
        version("rapidocr"),
        dict(
            profile="rapid_small_cyr",
            models=hashes,
            runtime="onnxruntime",
            runtime_version=onnxruntime.__version__,
            use_cls=False,
            return_word_box=True,
            **params,
        ),
    )


def _rect(polygon, width, height):
    from math import floor, ceil

    x, y = zip(*polygon)
    return [
        max(0, floor(min(x))),
        max(0, floor(min(y))),
        min(width, ceil(max(x))),
        min(height, ceil(max(y))),
    ]


def _split_line(tokens, box, candidates, width, height):
    """Check both geometry and text. RapidOCR can omit empty lines in word_results."""
    key = [t.group() for t in tokens]
    for i, row in enumerate(candidates):
        if not row or [item[0] for item in row] != key:
            continue
        boxes = [_rect(polygon, width, height) for _, _, polygon in row]
        if all(
            x0 < x1
            and y0 < y1
            and box[0] <= (x0 + x1) / 2 <= box[2]
            and box[1] <= (y0 + y1) / 2 <= box[3]
            for x0, y0, x1, y1 in boxes
        ):
            candidates.pop(i)
            return [
                (t.start(), t.end(), b, float(item[1]))
                for t, b, item in zip(tokens, boxes, row, strict=True)
            ]
    return None


def recognize(path):
    import re
    import numpy as np
    from PIL import Image

    runtime, v, options = _runtime()
    with Image.open(path) as image:
        width, height = image.size
        rgb = np.asarray(image.convert("RGB"))
    limit = "min" if max(width, height) <= 2048 else "max"
    runtime.text_det.limit_type = limit
    result = runtime(rgb, use_cls=False, return_word_box=True)
    params = dict(options, detector_limit_type=limit)
    lines, words, start = [], [], 0
    candidates = list(result.word_results or ())
    if result.txts is not None:
        for text, poly, score in zip(result.txts, result.boxes, result.scores, strict=True):
            tokens = list(re.finditer(r"\S+", text))
            box = _rect(poly, width, height)
            if not tokens or box[0] >= box[2] or box[1] >= box[3]:
                continue
            parts = _split_line(tokens, box, candidates, width, height)
            kind = "word" if parts or len(tokens) == 1 else "line"
            if not parts:
                parts = [(tokens[0].start(), tokens[-1].end(), box, float(score))]
            for left, right, bbox, conf in parts:
                words.append(
                    dict(
                        text=text[left:right],
                        bbox=bbox,
                        confidence=round(max(0.0, min(1.0, conf)), 6),
                        start=start + left,
                        end=start + right,
                        line=len(lines),
                        granularity=kind,
                    )
                )
            lines.append(text)
            start += len(text) + 1
    kinds = {w["granularity"] for w in words}
    granularity = "mixed" if len(kinds) > 1 else next(iter(kinds), "word")
    return "\n".join(lines), words, granularity, v, params
