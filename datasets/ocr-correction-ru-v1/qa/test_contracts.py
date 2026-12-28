"""Contract tests for new data and correspondence maps. No network, no OCR."""

import unittest
from unittest.mock import patch
from pathlib import Path
from collections import Counter
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import snapshot
from align import operations, links, digit_risk, analyze
from content_ru import plan, PLAN, make, templates, stable
from pipeline import save, load
from publish import check_reference
from render import render
from degrade import degrade, geometry, project
import numpy as np


class Contracts(unittest.TestCase):
    def test_plan(self):
        jobs = list(plan())
        self.assertEqual(Counter(c for _, c, _ in jobs), PLAN)
        self.assertEqual(sorted(n for n, _, _ in jobs), list(range(1, 10001)))
        self.assertEqual(sum(len(templates(c)) for c in PLAN), 200)
        self.assertEqual(len({make(*j)["template_id"] for j in jobs[:200]}), 200)

    def test_alignment(self):
        ops = set()
        for a, b in [
            ("АБ", "АБ"),
            ("Иван0в", "Иванов"),
            ("Дом7", "Дом 7"),
            ("Ива н", "Иван"),
            ("блоок", "блок"),
            ("блок", "блоок"),
            ("", "й"),
            ("й", ""),
        ]:
            o = operations(a, b)
            check_reference(a, b, o)
            ops.update(c[0] for c in o)
        self.assertEqual(ops, {"KEEP", "INSERT", "DELETE", "REPLACE", "SPLIT", "MERGE"})
        self.assertTrue(digit_risk("4081", "40813"))
        self.assertTrue(digit_risk("4081", "4041"))
        self.assertFalse(digit_risk("4О81", "4081"))

    def test_groups(self):
        self.assertEqual(list(links("Мир труд", "Миртруд")), [(0, 8, 0, 7)])
        self.assertEqual(list(links("Миртруд", "Мир труд")), [(0, 7, 0, 8)])
        self.assertEqual(list(links("Лист А4", "Лист А4")), [(0, 4, 0, 4), (5, 7, 5, 7)])

    def test_mapping(self):
        self.assertEqual(
            project([[4, 8, 10, 12]], [[0.5, 0, 1], [0, 0.5, 2], [0, 0, 1]]),
            [[[3.0, 6.0], [6.0, 6.0], [6.0, 8.0], [3.0, 8.0]]],
        )
        doc, pix = render(1, "personal", 0)
        for q in ("clean", "scan", "phone", "low", "extreme"):
            a, p = degrade(pix, q, stable(1, q))
            b, r = degrade(pix, q, stable(1, q))
            self.assertEqual((a, p), (b, r))
            g = geometry(doc, p)
            for group in ["words", "entities", "lines", "blocks"]:
                self.assertEqual(len(g[group]["quads"]), len(doc[group]))
        self.assertEqual(doc, render(1, "personal", 0)[0])

    def test_unreadable(self):
        d = dict(
            text="Серия 12345",
            lines=[dict(start=0, end=11, block=0, bbox=[0, 0, 110, 20])],
            blocks=[dict(start=0, end=11, bbox=[0, 0, 110, 20])],
            entities=[],
            words=[],
        )
        o = dict(
            text="Серия 1245",
            words=[
                dict(text="Серия", start=0, end=5, confidence=0.98, bbox=[0, 0, 50, 20]),
                dict(text="1245", start=6, end=10, confidence=0.95, bbox=[60, 0, 110, 20]),
            ],
        )
        im = dict(geometry=geometry(d, dict(homography=np.eye(3), width=110, height=20, occlusions=[])))
        result = analyze(d, im, o, "clean")
        self.assertTrue(any(r[5] == "ambiguous_digits" for r in result["review"]))
        self.assertTrue(all(r[4] <= 5 for r in result["candidates"]))
        im["geometry"]["lines"]["occluded"] = [0]
        self.assertFalse(analyze(d, im, o, "extreme")["candidates"])

    def test_atomic_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "index.json.gz"
            for i in [1, 2, 2]:
                save(p, {"name": "поле", "n": i})
                self.assertEqual(load(p), {"name": "поле", "n": i})
            self.assertFalse(list(p.parent.glob("*.part")))


class Distribution(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.name = "example.jsonl"
        self.target = self.root / self.name
        self.raw = '{"text":"проверка"}\n{"text":"вторая строка"}\n'.encode()
        self.target.write_bytes(self.raw)
        opts = patch.multiple(
            snapshot, ROOT=self.root, BUNDLE=self.root / "snapshot", TEXTS=(self.name,)
        )
        opts.start()
        self.addCleanup(opts.stop)
        snapshot.save_json(
            self.root / "manifest.json",
            {"files": {self.name: {"records": 2, "sha256": snapshot.sha(self.raw)}}},
        )
        snapshot.pack_text()
        self.target.unlink()

    def test_text_round_trip(self):
        snapshot.restore_text(verify_only=True)
        self.assertFalse(self.target.exists())
        snapshot.restore_text()
        snapshot.restore_text()
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_keep_local_edit(self):
        self.target.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Different file"):
            snapshot.restore_text()
        self.assertEqual(self.target.read_bytes(), b"edited")

    def test_corrupt_chunk(self):
        next(snapshot.BUNDLE.rglob("*.gz")).write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            snapshot.restore_text()
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
