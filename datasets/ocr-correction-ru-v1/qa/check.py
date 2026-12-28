"""Independent source and clean-render audit. Run from the dataset using python qa/check.py.

No OCR or generated corpus files are read. Probe renders live in memory only.
The checksum checks cover mathematical digits, not whether an ID was issued.
"""

import itertools
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from content_ru import make, plan, records, templates  # noqa: E402
from render import font, render  # noqa: E402

EXPECTED = dict(
    personal=1000,
    banking=1000,
    medical=1000,
    hr=1000,
    legal=1500,
    government=1000,
    accounting=1000,
    tables=1000,
    business=500,
    negative=1000,
)
LABELS = {
    **dict.fromkeys("surname person gen dat name patronymic short foreign".split(), "PERSON"),
    **dict.fromkeys("passport series number".split(), "PASSPORT.RU"),
    "phone": "PHONE",
    "email": "EMAIL",
    "address": "ADDRESS",
    "abroad": "ADDRESS",
    "birth": "DATE_OF_BIRTH",
    "snils": "SNILS",
    "inn": "INN",
    "orginn": "INN",
    "license": "DRIVER_LICENSE",
    "vin": "VIN",
    "plate": "VEHICLE_REGISTRATION",
    "oms": "OMS",
    "dms": "DMS",
    "account": "BANK_ACCOUNT",
    "corr": "BANK_ACCOUNT",
    "card": "BANK_CARD",
    "bik": "BIK",
    "ogrn": "OGRN",
    "kpp": "KPP",
}
LABELS = {key: "PII." + label for key, label in LABELS.items()}
LABELS["secret"] = "CONFIDENTIAL.BUSINESS"
CHECKED = "inn orginn ogrn snils card vin oms account corr".split()
FIELDS = re.compile(r"\{([a-z]+)([2-9]?)\}")
NEGATIVE = re.compile(r"Контрольный вектор ([\d -]+?)\s*/\s*сумма неверна")


def valid(key, raw, bik=""):
    """Recompute digits independently of the document generator."""
    s = raw.replace(" ", "").replace("-", "")
    if key == "vin":
        if not re.fullmatch("[A-HJ-NPR-Z0-9]{17}", s):
            return False
        digits = s.translate(str.maketrans("ABCDEFGHJKLMNPRSTUVWXYZ", "12345678123457923456789"))
        checksum = sum(
            int(d) * w for d, w in zip(digits, [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2])
        )
        return s[8] == "0123456789X"[checksum % 11]
    if not s.isascii() or not s.isdigit():
        return False
    nums = list(map(int, s))
    if key in ("account", "corr"):
        if len(s) != 20 or not re.fullmatch(r"\d{9}", bik):
            return False
        prefix = bik[6:] if key == "account" else "0" + bik[4:6]
        full = list(map(int, prefix)) + nums
        return (sum(full[::3]) * 7 + sum(full[1::3]) + sum(full[2::3]) * 3) % 10 == 0
    if key in ("orginn", "inn"):
        weights = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        positions = (9,) if key == "orginn" else (10, 11)
        return len(s) == positions[-1] + 1 and all(
            sum(x * y for x, y in zip(nums[:p], weights[-p:])) % 11 % 10 == nums[p] for p in positions
        )
    if key == "ogrn":
        return len(s) == 13 and int(s[:-1]) % 11 % 10 == nums[-1]
    if key == "snils":
        total = sum(i * d for i, d in enumerate(nums[:9][::-1], 1))
        residue = total % 101
        return len(s) == 11 and int(s[-2:]) == (0 if residue == 100 else residue)
    if key == "card":
        return (
            len(s) == 16 and (sum(nums[1::2]) + sum(2 * d - 9 * (d >= 5) for d in nums[::2])) % 10 == 0
        )
    if key == "oms":
        if len(s) != 16:
            return False
        carry = 0
        total = sum(nums[1::2])
        for d in nums[:15:2]:
            carry, unit = divmod(2 * d + carry, 10)
            total += unit
        return (total + carry) % 10 == 0
    raise KeyError(key)


def check(condition, code):
    if not condition:
        raise ValueError(code)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


@lru_cache(None)
def visible(face, char):
    f = font(face, 32)
    return bytes(f.getmask(char)) != bytes(f.getmask(chr(0x10FFFF)))


def inspect_render(n, cat, idx, rows, tags, stats, sizes):
    page, image = render(n, cat, idx)
    text = page["text"]
    height, width, depth = image.shape
    check(depth == 3 and image.dtype.name == "uint8", "BGR encoding")
    check(page["pages"] == [dict(page=1, width=width, height=height, start=0, end=len(text))], "page")
    lines = page["lines"]
    check(text.startswith("\n".join(rows) + "\n"), "rendered text diverges")
    check("ОБРАЗЕЦ" in text.splitlines()[-1], "missing sample mark")
    if cat == "personal":
        check("НЕДЕЙСТВИТЕЛЕН" in text.splitlines()[-1], "missing sample disclaimer")
    check([(e["field"], e["text"], e["type"]) for e in page["entities"]] == tags, "entity order")
    for key in ("lines", "blocks", "words", "entities"):
        stats[key] += len(page[key])
        for item in page[key]:
            x, y, r, b = item["bbox"]
            a, z = item["start"], item["end"]
            check(0 <= x < r <= width and 0 <= y < b <= height, key + " bounds")
            check(0 <= a < z <= len(text), key + " offsets")
            if key in ("words", "entities"):
                line = lines[item["line"]]
                check(line["start"] <= a < z <= line["end"], key + " containment")
                check([x, r] == [line["x"][j - line["start"]] for j in (a, z)], key + " x")
                check([y, b] == line["bbox"][1::2], key + " y")
            if key == "entities":
                check(text[a:z] == item["text"], "render entity text")
    check([text[w["start"] : w["end"]] for w in page["words"]] == text.split(), "word sequence")
    for line in lines:
        a, z = line["start"], line["end"]
        block = page["blocks"][line["block"]]
        check(block["start"] <= a < z <= block["end"], "block range")
        x, y, r, b = line["bbox"]
        check(image[y:b, x:r].max() - int(image[y:b, x:r].min()) >= 30, "blank cell")
        xs = line["x"]
        check(len(xs) == z - a + 1 and xs[0] == x and xs[-1] == r, "cell advances")
        check(all(left < right for left, right in itertools.pairwise(xs)), "nonpositive glyph width")
        for ch in set(text[a:z]):
            check(visible(line["font"], ch), "missing glyph " + ch + " in " + line["font"])
        sizes[line["px"]] += 1
        stats["character_advances"] += z - a
    for (x, y, r, b), (X, Y, R, B) in itertools.combinations([line["bbox"] for line in lines], 2):
        check(min(r, R) <= max(x, X) or min(b, B) <= max(y, Y), "line box overlap")
    return sha256(image).hexdigest()


def main():
    totals, families, kinds, labels, controls = (Counter() for _ in range(5))
    stat, sizes, checksum_counts, control_types = (Counter() for _ in range(4))
    by_doc, bgr = {}, {}
    issues, examples = Counter(), []
    checked_amounts = 0
    non_pii = Counter()
    for n, cat, idx in plan():
        try:
            tpl = templates(cat)[idx % len(templates(cat))]
            d = make(n, cat, idx)
            tid = d["template_id"]
            docid = d["document_id"]
            check(docid == f"doc-{n:06d}" and docid not in by_doc, "id collision")
            check(d["source"] == "synthetic_render" and d["category"] == cat, "source")
            check(
                tid == cat + "-" + tpl["slug"] and d["family_id"] == cat + "-" + tpl["family"],
                "grouping",
            )
            totals[cat] += 1
            families[d["family_id"]] += 1
            kinds[tid] += 1
            pattern = [tpl["title"]] + list(itertools.chain.from_iterable(tpl["blocks"]))
            keys = [p for line in pattern for p in FIELDS.findall(line)]
            expected = [k + suffix for k, suffix in keys if k in LABELS]
            check(cat != "negative" or not expected, "negative template has a sensitive field")
            recs = {sx: records(n, int(sx or 1)) for sx in {s for _, s in keys} | {""}}
            rows, tags = [], []
            for block in d["body"]:
                for _, cells in block:
                    rows.append("  ".join(s for s, _ in cells))
                    for value, spans in cells:
                        check(
                            value.strip() and not re.search(r"[{}\[\]~\ufffd]", value),
                            "unsubstituted field",
                        )
                        end = 0
                        for e in spans:
                            a, z = e["start"], e["end"]
                            field = e["field"]
                            k = field.rstrip("23456789")
                            sx = field[len(k) :]
                            check(end <= a < z <= len(value), "source span overlap")
                            end = z
                            check(value[a:z] == e["text"] == recs[sx][k], "source value")
                            check(e["type"] == LABELS[k], "source type")
                            labels[e["type"]] += 1
                            tags.append((field, e["text"], e["type"]))
            check([tag[0] for tag in tags] == expected, "sensitive field missing or extra")
            if not tags:
                non_pii[cat] += 1
            text = "\n".join(rows)
            by_doc[docid] = digest(text)
            for k, sx in keys:
                v = recs[sx][k]
                check(v in text, "placeholder absent " + k)
                if k in CHECKED:
                    check(valid(k, v, recs[sx]["bik"]), "invalid " + k + " checksum")
                    checksum_counts[k] += 1
                if k == "total":
                    cents = lambda m: int(m.replace(" ", "").replace(",", ""))
                    check(
                        cents(v) == int(recs[sx]["qty"]) * cents(recs[sx]["price"]), "quantity x price"
                    )
                    checked_amounts += 1
                if k == "phone":
                    check(
                        re.fullmatch(r"[78]000\d{7}", re.sub(r"\D", "", v)),
                        "phone outside reserved range",
                    )
                if k == "email":
                    check(v.endswith("@example.invalid"), "unexpected email domain")
                if k in (
                    "inn",
                    "orginn",
                    "oms",
                    "card",
                    "snils",
                    "vin",
                    "ogrn",
                    "plate",
                    "passport",
                    "license",
                ):
                    check(
                        v.endswith(" 00") if k == "plate" else v.startswith("00"),
                        "missing synthetic marker " + k,
                    )
            candidates = NEGATIVE.findall(text)
            check(len(candidates) == int(d["invalid_checksum_control"]), "control flag")
            for raw in candidates:
                check(cat == "negative" and not tags, "negative label")
                length = len(re.sub(r"\D", "", raw))
                k = {10: "orginn", 11: "snils", 12: "inn", 13: "ogrn", 16: "card"}[length]
                check(raw[:-1] == recs[""][k][:-1] and not valid(k, raw), "invalid control became valid")
                controls[tid] += 1
                control_types[k] += 1
            if kinds[tid] == 1:
                bgr[docid] = inspect_render(n, cat, idx, rows, tags, stat, sizes)
        except Exception as exc:
            code = f"{type(exc).__name__}: {exc}"
            issues[code] += 1
            if len(examples) < 12:
                examples.append({"n": n, "issue": code})
    for ok, msg in [
        (totals == EXPECTED, "category volume"),
        (
            len(by_doc) == len(set(by_doc.values())) == sum(EXPECTED.values()),
            "source duplicates or missing",
        ),
        (
            len(kinds) >= 200 and len(kinds) == len(bgr) == len(set(bgr.values())),
            "render coverage or duplicates",
        ),
        (
            sum(controls.values()) == 250 and len(controls) == len(templates("negative")),
            "negative distribution",
        ),
        (set(checksum_counts) == set(CHECKED), "untested checksum class"),
    ]:
        if not ok:
            issues[msg] += 1

    def summary_digest(data):
        return digest("".join(k + " " + v + "\n" for k, v in sorted(data.items())))

    report = {
        "scope": "All source texts and one clean in-memory render per template. No OCR or degradation audit.",
        "status": "fail" if issues else "pass",
        "issues": issues,
        "examples": examples,
        "categories": totals,
        "templates": len(kinds),
        "families": len(families),
        "unique_source_texts": len(set(by_doc.values())),
        "documents_without_sensitive_fields": non_pii,
        "label_counts": labels,
        "valid_checkdigits": checksum_counts,
        "negative_invalid_checkdigits": control_types,
        "negative_control_templates": len(controls),
        "quantity_times_price_checks": checked_amounts,
        "render_sample": {
            "unique_bgr": len(set(bgr.values())),
            "cells_min_px": min(sizes, default=None),
            "cells_under_14px": sum(v for k, v in sizes.items() if k < 14),
            **stat,
        },
        "sha256_rule": "SHA256 of sorted 'document_id hex_digest\\n' rows. Sources use UTF-8 with LF between rows, two spaces between cells and no footer. Images use raw BGR bytes.",
        "texts_sha256": summary_digest(by_doc),
        "sample_bgr_sha256": summary_digest(bgr),
    }
    result = Path(__file__).with_name("report.json")
    tmp = result.with_suffix(".part")
    tmp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    tmp.replace(result)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
