"""Independently re-read the first page of each template without overwriting checkpoints."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import QUALITIES, ROOT, file, load, path, plan, save
from recognition import read


def compare(spec):
    n, engine, qualities = spec
    stored = load(path(n, "ocr." + engine))
    mismatches = []
    for q in qualities:
        fresh = read(str(file(n, q)), engine)
        keys = set(stored[q]).union(fresh) - {"elapsed_ms"}
        diff = sorted(k for k in keys if stored[q].get(k) != fresh.get(k))
        if diff:
            mismatches.append(dict(document=n, engine=engine, quality=q, fields=diff))
    return mismatches


def audit():
    jobs = list(islice(plan(), 200))
    assert len({load(path(n, "render"))["template_id"] for n, _, _ in jobs}) == 200
    # All five versions for Tesseract, one rotating quality per template for RapidOCR.
    specs = {
        "tesseract": [(n, "tesseract", QUALITIES) for n, _, _ in jobs],
        "rapidocr": [(n, "rapidocr", [QUALITIES[i % len(QUALITIES)]]) for n, _, i in jobs],
    }
    failures = []
    counts = {}
    with ProcessPoolExecutor(4) as tess, ProcessPoolExecutor(4) as rapid:
        tasks = {
            "tesseract": tess.map(compare, specs["tesseract"]),
            "rapidocr": rapid.map(compare, specs["rapidocr"]),
        }
        for engine, output in tasks.items():
            counts[engine] = Counter(q for _, _, qs in specs[engine] for q in qs)
            for i, diff in enumerate(output, 1):
                failures.extend(diff)
                if i % 50 == 0:
                    print(engine, i, "templates checked", flush=True)
    report = dict(
        status="fail" if failures else "pass",
        templates=len(jobs),
        scope="First document per template, local CPU. Exact output except elapsed_ms.",
        checks=counts,
        total=sum(sum(x.values()) for x in counts.values()),
        mismatches=failures,
    )
    save(ROOT / "qa" / "recheck_ocr.json", report)
    print(report["status"], report["total"], "reads,", len(failures), "mismatches")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(audit())
