"""Generate review-only text noise from existing render checkpoints.

Run with --pilot for the first ten documents in plan order. Default takes up
to 20 distinct sources per primary error class. Nothing enters pairs.jsonl.
Coordinates refer only to the clean render. Half-open offsets are Unicode
code points. origin[i] is the absolute clean offset that produced noisy
character i, or null for an insertion. Moves keep their original offsets.
"""

import argparse
import gzip
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path

from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from content_ru import plan  # noqa: E402 -- only the ordered document IDs

CONFUSIONS = {"0": "ОOоo", "1": "Il|", "3": "Зз", "4": "Ч", "5": "S", "6": "бБ", "8": "ВB", "9": "gq"}
LOOKALIKE = dict(zip("аесорухкмтвнАВЕКМНОРСТУХ", "aecopyxkmtbhABEKMHOPCTYX", strict=True))
SIMILAR = dict(zip("шщиёнпецъь", "щшйепнёиьъ", strict=True))
TARGET = 20
KINDS = tuple("confusable_" + digit for digit in CONFUSIONS) + (
    "mixed_alphabet",
    "confusable_letter",
    "wrong_case",
    "extra_character",
    "missing_character",
    "repeated_character",
    "missing_space",
    "extra_space",
    "merged_words",
    "split_word",
    "line_break",
    "hyphenation",
    "lost_punctuation",
    "wrong_punctuation",
    "damaged_date",
    "damaged_phone",
    "damaged_person",
    "damaged_address",
    "damaged_bank",
    "mixed_rows",
    "mixed_columns",
    "multi_error",
)
SEED = 261228
VOWELS = frozenset("аеёиоуыэюя")


def hyphen_point(word):
    """Prefer a syllable boundary near the middle, never before ь, ъ or й."""
    letters = word.lower()
    possible = [
        p
        for p in range(2, len(letters) - 1)
        if letters[p] not in "ьъй"
        and letters[p] not in VOWELS
        and VOWELS.intersection(letters[:p])
        and VOWELS.intersection(letters[p:])
    ]
    return min(
        possible, key=lambda p: (letters[p + 1] not in VOWELS, abs(len(word) - 2 * p)), default=None
    )


def require(ok, label):
    if not ok:
        raise ValueError(label)


def overlap(a, b, c, d):
    return a < d and c < b


def structure(d):
    """Adjacent row/cell permutations. Do not infer tables from whitespace."""
    groups = defaultdict(list)
    lines = d["lines"]
    for i, line in enumerate(lines):
        groups[line["block"], line["row"]].append(i)
    table = d["category"] == "tables" or d["layout"] in {"ledger", "register", "form"}
    for (block, row), top in groups.items():
        bottom = groups.get((block, row + 1))
        if not bottom or len(top) != len(bottom) or len(top) < 2:
            continue

        def coherent(ids):
            cells = [lines[i] for i in ids]
            return (
                [c["column"] for c in cells] == list(range(len(cells)))
                and max(c["bbox"][1] for c in cells) < min(c["bbox"][3] for c in cells)
                and all(a["bbox"][2] < b["bbox"][0] for a, b in zip(cells, cells[1:]))
            )

        if not coherent(top) or not coherent(bottom):
            continue
        if max(lines[i]["bbox"][3] for i in top) >= min(lines[i]["bbox"][1] for i in bottom):
            continue
        if d["text"][lines[top[-1]]["end"] : lines[bottom[0]]["start"]] != "\n":
            continue
        for j in range(1, len(top)):
            yield "mixed_rows", top[0], bottom[-1], top[j], bottom[j]
            if table and len(bottom) >= 3:
                yield "mixed_columns", bottom[0], bottom[-1], bottom[j - 1], bottom[j]


def candidates(d, counts, rng):
    txt, lines, entities = d["text"], d["lines"], d["entities"]
    occupied = {p for e in entities for p in range(e["start"], e["end"])}

    def change(kind, a, b, at, replacement, removed=1, *other):
        # The origin for a substitution stays at its observed coordinate.
        return kind, a, b, [(at, at + removed, replacement), *other], None

    for kind, start, end, i, j in structure(d):
        l, r = lines[i], lines[j]
        if txt[l["start"] : l["end"]] != txt[r["start"] : r["end"]]:
            yield kind, lines[start]["start"], lines[end]["end"], [], (i, j)
    for ent in entities:
        a, b = ent["start"], ent["end"]
        if ent["type"] == "PII.PHONE":
            p = txt.rfind("-", a, b)
            if p >= a:
                yield change("damaged_phone", a, b, p, "")
        if ent["type"] in {"PII.BANK_ACCOUNT", "PII.BIK", "PII.BANK_CARD"}:
            p = next((p for p in range(a + 3, b - 2) if txt[p - 1 : p + 1].isdigit()), None)
            if p is not None:
                yield change("damaged_bank", a, b, p, " ", 0)
        for typ, kind in (("PII.PERSON", "damaged_person"), ("PII.ADDRESS", "damaged_address")):
            if ent["type"] != typ:
                continue
            opts = [p for p in range(a, b) if txt[p] in LOOKALIKE]
            if opts:
                p = rng.choice(opts)
                yield change(kind, a, b, p, LOOKALIKE[txt[p]])
    # The final disclaimer is never a source example.
    for line in lines:
        if line["block"] == len(d["blocks"]) - 1:
            continue
        a, b = line["start"], line["end"]
        s = txt[a:b]
        for date in re.finditer(r"(?<!\d)\d{2}\.\d{2}\.\d{4}(?!\d)", s):
            u, v = a + date.start(), a + date.end()
            yield change("damaged_date", u, v, u + 2, rng.choice([",", "/", " "]))
        if len(s) < 6:
            continue
        for digit, choices in CONFUSIONS.items():
            opts = [p for p in range(a, b) if txt[p] == digit and p not in occupied]
            if opts:
                kind = "confusable_" + digit
                yield change(kind, a, b, rng.choice(opts), choices[counts[kind] % len(choices)])
        # Generic omissions and insertions never touch an entity or digit.
        if any(p in occupied for p in range(a, b)):
            continue
        letters = [p for p in range(a, b) if txt[p].isalpha()]
        if letters:
            p = rng.choice(letters)
            yield change("wrong_case", a, b, p, txt[p].swapcase())
            yield change("extra_character", a, b, p + 1, rng.choice(("·", "|", "'")), 0)
            yield change("repeated_character", a, b, p + 1, txt[p], 0)
            if len(letters) > 5:
                yield change("missing_character", a, b, rng.choice(letters[1:-1]), "")
        similar = [p for p in letters if txt[p] in SIMILAR]
        if similar:
            p = rng.choice(similar)
            yield change("confusable_letter", a, b, p, SIMILAR[txt[p]])
        words = list(re.finditer(r"[А-ЯЁа-яё]{4,}", s))
        for w in words:
            opts = [a + k for k in range(*w.span()) if s[k] in LOOKALIKE]
            if opts:
                p = rng.choice(opts)
                yield change("mixed_alphabet", a, b, p, LOOKALIKE[txt[p]])
            p = a + w.start() + len(w[0]) // 2
            yield change("split_word", a, b, p, " ", 0)
            cut = hyphen_point(w[0]) if len(w[0]) >= 7 else None
            if cut:
                yield change("hyphenation", a, b, a + w.start() + cut, "-\n", 0)
        spaces = [a + m.start() for m in re.finditer(r"(?<=\S) (?=\S)", s)]
        if spaces:
            p = rng.choice(spaces)
            yield change("extra_space", a, b, p, " ", 0)
            yield change("line_break", a, b, p, "\n")
            if p > a and letters:
                q = rng.choice(letters)
                yield change("multi_error", a, b, p, "", 1, (q, q + 1, txt[q].swapcase()))
            for p in spaces:
                kind = (
                    "merged_words" if txt[p - 1].isalpha() and txt[p + 1].isalpha() else "missing_space"
                )
                yield change(kind, a, b, p, "")
        punctuation = [p for p in range(a, b) if txt[p] in ".,:;!/-"]
        if punctuation:
            p = rng.choice(punctuation)
            yield change("lost_punctuation", a, b, p, "")
            yield change("wrong_punctuation", a, b, p, "." if txt[p] == "," else ",")


def build(d, path, candidate):
    kind, a, b, edits, swap = candidate
    text = d["text"]
    clean = text[a:b]
    require(0 <= a < b <= len(text), "source bounds")
    noisy, origin = list(clean), list(range(a, b))
    operations = []
    if swap:
        left, right = (d["lines"][i] for i in swap)
        u, v, w, z = left["start"], left["end"], right["start"], right["end"]
        require(a <= u < v < w < z <= b and left["block"] == right["block"], "swap range")
        delta = (right["row"] - left["row"], right["column"] - left["column"])
        require(delta == ((1, 0) if kind == "mixed_rows" else (0, 1)), "swap adjacency")
        origin[u - a : z - a] = [*range(w, z), *range(v, w), *range(u, v)]
        noisy = [text[i] for i in origin]
        operations.append({"op": "swap", "cells": list(swap), "source_spans": [[u, v], [w, z]]})
    else:
        for u, v, repl in sorted(edits, reverse=True):
            require(a <= u <= v <= b and v - u <= 1, "edit range")
            noisy[u - a : v - a] = repl
            origin[u - a : v - a] = [u if v > u else None] * len(repl)
            operations.append(
                {
                    "op": "insert" if u == v else "replace" if repl else "delete",
                    "source_span": [u, v],
                    "old": text[u:v],
                    "new": repl,
                }
            )
    noisy = "".join(noisy)
    require(clean != noisy and len(noisy) == len(origin), "no-op edit")
    inverse = {p: i for i, p in enumerate(origin) if p is not None}
    require(len(inverse) == sum(p is not None for p in origin), "duplicated source position")
    require(all(a <= p < b for p in inverse), "invalid position map")
    if swap:
        require(
            len(inverse) == b - a and all(noisy[inverse[p]] == text[p] for p in range(a, b)), "swap loss"
        )
    for p in range(a, b):
        if not text[p].isdigit():
            continue
        require(p in inverse, "lost digit")
        if noisy[inverse[p]] != text[p]:
            require(
                kind == "confusable_" + text[p]
                and noisy[inverse[p]] in CONFUSIONS[text[p]]
                and not any(e["start"] <= p < e["end"] for e in d["entities"]),
                "sensitive digit changed",
            )
    cells = []
    for i, l in enumerate(d["lines"]):
        if overlap(a, b, l["start"], l["end"]):
            lo, hi = max(a, l["start"]), min(b, l["end"])
            cells.append(
                {
                    "id": i,
                    "span": [lo, hi],
                    "block": l["block"],
                    "row": l["row"],
                    "column": l["column"],
                    "bbox": [
                        l["x"][lo - l["start"]],
                        l["bbox"][1],
                        l["x"][hi - l["start"]],
                        l["bbox"][3],
                    ],
                }
            )
    require(bool(cells), "no clean boxes")
    entities = [e for e in d["entities"] if overlap(a, b, e["start"], e["end"])]
    exact = next((e["type"] for e in entities if (e["start"], e["end"]) == (a, b)), None)
    key = f"{d['document_id']}:{a}:{b}:{kind}:{noisy}"
    labels = [kind]
    if kind == "multi_error":
        cut = edits[0][0]
        labels.extend(
            [
                "wrong_case",
                "merged_words"
                if text[cut - 1].isalpha() and text[cut + 1].isalpha()
                else "missing_space",
            ]
        )
    line = d["lines"][cells[0]["id"]]
    level = "line" if (a, b) == (line["start"], line["end"]) else "span"
    if exact:
        level = "entity"
    if swap:
        level = "block" if kind == "mixed_rows" else "line"
    return dict(
        id="text-noise-" + sha256(key.encode()).hexdigest()[:24],
        **{k: d[k] for k in ("document_id", "category", "template_id", "family_id")},
        page=1,
        source="synthetic_text_noise",
        ground_truth_source="synthetic_render",
        source_path=path.relative_to(ROOT).as_posix(),
        clean_image_sha256=d["clean"]["sha256"],
        verified=False,
        review_only=True,
        training_eligible=False,
        ambiguous=True,
        is_ocr=False,
        engine=None,
        confidence=None,
        alignment_score=None,
        language="ru",
        quality="text_only",
        level=level,
        entity_type=exact,
        entities=entities,
        clean_text=clean,
        ocr_text=noisy,
        has_errors=True,
        error_types=labels,
        primary_error=kind,
        source_span=[a, b],
        context_left=text[max(0, a - 48) : a],
        context_right=text[b : b + 48],
        clean_cells=cells,
        origin=origin,
        clean_to_noise=operations,
        cer=round(Levenshtein.distance(clean, noisy) / len(clean), 6),
        wer=round(Levenshtein.distance(clean.split(), noisy.split()) / len(clean.split()), 6),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="First ten documents in plan order")
    args = parser.parse_args()
    rows, seen, ids = [], set(), set()
    counts, categories = Counter(), Counter()
    loaded = 0
    for n, cat, _ in islice(plan(), 10 if args.pilot else None):
        if all(counts[k] >= TARGET for k in KINDS):
            break
        path = ROOT / "checkpoints" / f"{n // 1000:03}" / f"doc-{n:06}" / "render.json.gz"
        d = json.loads(gzip.decompress(path.read_bytes()))
        require(
            d["document_id"] == path.parent.name
            and d["category"] == cat
            and d["source"] == "synthetic_render",
            "render mismatch",
        )
        loaded += 1
        rng = random.Random(SEED + n)
        available = defaultdict(list)
        for cand in candidates(d, counts, rng):
            if counts[cand[0]] < TARGET:
                available[cand[0]].append(cand)
        # Rare classes first. One source per document per primary error.
        for kind in sorted(available, key=lambda k: (counts[k], len(available[k]), k)):
            rng.shuffle(available[kind])
            for cand in available[kind]:
                clean = d["text"][cand[1] : cand[2]]
                if clean in seen:
                    continue
                row = build(d, path, cand)
                require(row["id"] not in ids, "duplicate ID")
                ids.add(row["id"])
                rows.append(row)
                seen.add(clean)
                categories[cat] += 1
                counts[kind] += 1
                break
    payload = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    coverage = dict(
        mode="pilot" if args.pilot else "bounded",
        source="synthetic_text_noise",
        verified=False,
        is_ocr=False,
        documents_read=loaded,
        rows=len(rows),
        unique_clean=len(seen),
        seed=SEED,
        target_per_primary_type=TARGET,
        counts={k: counts[k] for k in KINDS},
        categories=categories,
        confusable_targets={
            digit: dict(
                Counter(
                    r["clean_to_noise"][0]["new"]
                    for r in rows
                    if r["primary_error"] == "confusable_" + digit
                )
            )
            for digit in CONFUSIONS
        },
        missing=[k for k in KINDS if not counts[k]],
        below_target=[k for k in KINDS if counts[k] < TARGET],
        offsets="Unicode code points, absolute [start,end) in render.text. origin maps ocr_text index to render.text or null. clean_to_noise uses absolute offsets.",
        note="Review only. ocr_text contains synthetic noise, not engine output. No digits removed. Sensitive digits unchanged.",
        sha256=sha256(payload).hexdigest(),
    )
    for name, data in [
        ("noise_review.jsonl", payload),
        ("noise_coverage.json", (json.dumps(coverage, ensure_ascii=False, indent=2) + "\n").encode()),
    ]:
        path = HERE / name
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(data)
        tmp.replace(path)
    print(json.dumps(coverage, ensure_ascii=False, indent=2))
    return 0 if args.pilot or not coverage["below_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
