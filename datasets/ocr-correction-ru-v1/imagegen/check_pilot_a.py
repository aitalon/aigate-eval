"""Check the first pilot batch independently of any OCR pass."""

import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCOPE = {f"ig-{n:04d}" for n in range(1, 11)}


def require(predicate, description):
    if not predicate:
        raise ValueError(description)


def verify(uid):
    src = ROOT / "originals" / f"{uid}.png"
    meta = json.loads(src.with_suffix(".json").read_text(encoding="utf-8-sig"))
    raw = src.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[12:16] == b"IHDR", uid)
    width, height = struct.unpack(">II", raw[16:24])
    require(meta["source"] == "imagegen" and meta["filename"] == src.name, uid)
    require(meta["id"] == uid and meta["sha256"] == sha, uid)
    require(meta["prompt"] and meta["expected_content"] and meta["category"], uid)
    review_path = ROOT / "review" / f"{uid}.json"
    n = 0
    pending = False
    if meta["verified"]:
        require(meta["transcription_source"] == "visual_review", uid)
        text = meta["actual_text"]
        require(isinstance(text, str) and text.strip(), uid)
        review = json.loads(review_path.read_text(encoding="utf-8-sig"))
        require((review["width"], review["height"]) == (width, height), uid)
        require(review["id"] == uid and review["sha256"] == sha, uid)
        require(review["approximate"] is True and review["source"] == "visual_review", uid)
        require(text == "\n".join(line["text"] for line in review["lines"]), uid)
        start = 0
        for line in review["lines"]:
            end = start + len(line["text"])
            require(line["start"] == start and line["end"] == end, uid)
            require(line["line_id"] == n and line["approximate"] is True, uid)
            quad = line["quad"]
            require(len(quad) == 4 and all(0 <= x < width and 0 <= y < height for x, y in quad), uid)
            for i, (x, y) in enumerate(quad):
                ux, uy = quad[(i + 1) % 4]
                vx, vy = quad[(i + 2) % 4]
                require((ux - x) * (vy - y) > (vx - x) * (uy - y), uid)
            n += 1
            start = end + 1
    else:
        require(meta["actual_text"] is None and not review_path.exists(), uid)
        partial = ROOT / "review" / "pending" / f"{uid}.json"
        if partial.exists():
            pending = True
            item = json.loads(partial.read_text(encoding="utf-8-sig"))
            require(item["id"] == uid and item["sha256"] == sha, uid)
            require(item["verified"] is False and item["training_eligible"] is False, uid)
            require((width, height) == (item["width"], item["height"]), uid)
            require(any(r["text"] is None for r in item["lines"]), uid)
            for row in item["lines"]:
                require(len(row["quad"]) == 4, uid)
                require(all(0 <= x < width and 0 <= y < height for x, y in row["quad"]), uid)
    return dict(id=uid, category=meta["category"], sha256=sha, width=width, height=height,
                verification_status=meta["verification_status"], reviewed_lines=n, partial_review=pending)


def main():
    found = sorted(SCOPE.intersection(p.stem for p in (ROOT / "originals").glob("ig-*.json")))
    rows = [verify(uid) for uid in found]
    require(len(set(r["sha256"] for r in rows)) == len(rows), "Duplicate original")
    report = dict(source="imagegen", tool="image_gen", pilot_ids="ig-0001..ig-0010",
                  originals=len(rows), missing=sorted(SCOPE.difference(found)),
                  weekly_quota_usage=None, weekly_quota_remaining=None,
                  reserve_verified=False, paid_api_calls=0, purchased_credits=0,
                  visually_reviewed_lines=sum(r["reviewed_lines"] for r in rows),
                  images=rows)
    path = ROOT / "review" / "pilot-a.json"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Originals {len(rows)} / {len(SCOPE)}, reviewed lines {report['visually_reviewed_lines']}")


if __name__ == "__main__":
    main()
