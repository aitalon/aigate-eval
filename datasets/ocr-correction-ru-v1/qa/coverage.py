"""Measure real substitution coverage separately from targeted text corruptions."""

import argparse
import gzip
from pathlib import Path
from collections import Counter, defaultdict
import sys
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import ROOT, load, save
from align import GROUPS


def audit(root):
    meta = load(root / "manifest.json")
    stats = defaultdict(Counter)
    real = Counter()
    frequency = Counter()
    mixed = Counter()
    exclusions = Counter()
    by_engine = defaultdict(Counter)
    group_index = {
        pair: group for group in GROUPS[:8] for pair in [(x, y) for x in group for y in group if x != y]
    }
    with (root / "pairs.jsonl").open("rb") as stream:
        for raw in stream:
            p = orjson.loads(raw)
            if p["source"] != "synthetic_render" or not p["verified"]:
                raise ValueError("Ineligible source")
            row = stats[p["category"]]
            row["pairs"] += 1
            if not p["has_errors"]:
                row["unchanged"] += 1
                if p["entity_type"]:
                    row["preserve_labeled"] += 1
                continue
            row["changed"] += 1
            x, y = p["ocr_text"], p["clean_text"]
            ops = [t for t in p["operations"] if t[0] != "KEEP"]
            if len(ops) >= 2:
                row["multi_edit"] += 1
            if "mixed_alphabet" in p["error_types"]:
                mixed[p["level"]] += 1
            # Only line-level evidence. A word can also occur in a block and a character pair.
            if p["level"] != "line":
                continue
            for op, i, j, u, v in ops:
                if op != "REPLACE":
                    continue
                for src, dst in zip(x[i:j], y[u:v]):
                    frequency[(src, dst)] += 1
                    group = group_index.get((src, dst))
                    if group:
                        real[group] += 1
                        by_engine[p["engine"]][group] += 1
    assert sum(t["pairs"] for t in stats.values()) == meta["pairs"]["verified"]
    if root == ROOT:
        for f in sorted((ROOT / "shards").glob("*.review.jsonl.gz")):
            with gzip.open(f, "rb") as file:
                for raw in file:
                    exclusions.update(item[5] for item in orjson.loads(raw)["review"])
        exclusions["long_missing_fragment"] = meta["pairs"]["long_missing_to_review"]
        exclusions["mixed_script_identifier"] = meta["pairs"]["mixed_code_to_review"]
    obj = dict(
        scope="Automatically accepted pairs. Replacement counts use lines only, without text noise.",
        per_category=stats,
        real_line_substitution_groups={g: real[g] for g in GROUPS[:8]},
        real_groups_by_engine=by_engine,
        mixed_alphabet_by_level=mixed,
        frequent_line_substitutions=[
            dict(ocr=a, clean=b, count=n) for (a, b), n in frequency.most_common(60)
        ],
        review_exclusions=exclusions,
    )
    save(root / "qa" / "coverage.json", obj)
    print("Line confusion counts:", obj["real_line_substitution_groups"])
    print("Review:", dict(exclusions))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    audit(ROOT / ".pilot" / "export" if args.partial else ROOT)
