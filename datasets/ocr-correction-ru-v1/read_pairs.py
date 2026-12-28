"""Read a single corpus directly or its balanced view, one JSONL record at a time."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def examples(root=ROOT, *, balanced=True):
    root = Path(root)
    with (root / "pairs.jsonl").open("rb") as pairs:
        if not balanced:
            for line in pairs:
                yield json.loads(line)
            return
        with (root / "prepared.index.jsonl").open("rb") as indices:
            for raw in indices:
                idx = json.loads(raw)
                pairs.seek(idx["offset"])
                row = json.loads(pairs.read(idx["bytes"]))
                if idx["id"] != row["id"]:
                    raise ValueError("Index and corpus differ")
                yield row


if __name__ == "__main__":
    import itertools

    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--level")
    p.add_argument("--quality")
    args = p.parse_args()
    matches = (
        x
        for x in examples(balanced=not args.full)
        if (not args.level or x["level"] == args.level)
        and (not args.quality or x["quality"] == args.quality)
    )
    for record in itertools.islice(matches, args.limit):
        print(json.dumps(record, ensure_ascii=False))
