"""Spatial assignment followed by edit-distance DP. All spans are half open."""

import re
from collections import defaultdict
from rapidfuzz.distance import Levenshtein as LD
from pipeline import load, path, is_rapid, QUALITIES

GROUPS = [
    "0ОOоo",
    "1Il|",
    "3Зз",
    "4Чч",
    "5Ss",
    "6бБ",
    "8ВB",
    "9gq",
    "АAаa",
    "ТT",
    "КKкk",
    "МMмm",
    "РPрp",
    "НH",
    "СCсc",
    "ЕEеe",
    "ХXхx",
    "УYуy",
    "ВB",
    "ЁЕёе",
]
CONF = {(x, y) for g in GROUPS for x in g for y in g if x != y}
PII_RE = re.compile(r"\d")
TOK = re.compile(r"\S+")


def operations(a, b):
    """Run lengths encode a monotone correspondence in both directions."""
    out = []
    for op, i, j, u, v in LD.opcodes(a, b):
        action = {"equal": "KEEP", "replace": "REPLACE", "delete": "DELETE", "insert": "INSERT"}[op]
        if op == "delete" and a[i:j].isspace() and i > 0 and j < len(a):
            action = "MERGE"
        if op == "insert" and b[u:v].isspace() and u > 0 and v < len(b):
            action = "SPLIT"
        out.append([action, i, j, u, v])
    return out


def errors(a, b, ops, entity):
    types = set()
    for op, i, j, u, v in ops:
        if op == "KEEP":
            continue
        x, y = a[i:j], b[u:v]
        if op == "MERGE":
            types.update(["extra_space", "split_word"])
        if op == "SPLIT":
            types.update(["missing_space", "joined_words"])
        if op == "DELETE":
            types.add("extra_char")
            if (i and a[i - 1] == x[:1]) or a[j : j + 1] == x[-1:]:
                types.add("repetition")
        if op == "INSERT":
            types.add("missing_char")
        if op == "REPLACE":
            types.add("substitution")
            if x.casefold() == y.casefold():
                types.add("case")
            if any((l, r) in CONF for l, r in zip(x, y)):
                types.add("confusable")
            if any(
                ("а" <= l.lower() <= "я" and "a" <= r.lower() <= "z")
                or ("а" <= r.lower() <= "я" and "a" <= l.lower() <= "z")
                for l, r in zip(x, y)
            ):
                types.add("mixed_alphabet")
        if "\n" in x + y:
            types.add("line_break")
        if "-\n" in a or "-\n" in b:
            types.add("hyphenation")
        if any(ch in ",.:;?!/-«»()№" for ch in x + y):
            types.add("missing_punctuation" if not x else "punctuation")
    if a != b:
        if entity:
            types.add("damaged_" + entity.lower().replace(".", "_"))
        if re.search(r"\d\d\.\d\d\.\d{4}", b):
            types.add("damaged_date")
    return sorted(types)


def rect(poly):
    xs, ys = zip(*poly)
    return (min(xs), min(ys), max(xs), max(ys))


def assign(d, reading, geo):
    truth = d["text"]
    groups = defaultdict(list)
    misses = []
    lines = d["lines"]
    # Distance to the sloped baseline and horizontal overlap, with text and order as tie-breaks.
    shape = []
    for k, quad in enumerate(geo["lines"]["quads"]):
        x, y, a, b = rect(quad)
        p, q, r, s = quad
        shape.append(
            (
                k,
                x,
                y,
                a,
                b,
                p[0],
                (p[1] + s[1]) / 2,
                ((q[1] + r[1]) - (p[1] + s[1])) / (2 * max(1, q[0] - p[0])),
                max(1, (s[1] + r[1] - p[1] - q[1]) / 2),
            )
        )
    previous = -1
    for wi, word in enumerate(reading["words"]):
        l, t, h, b = word["bbox"]
        cx, cy = (l + h) / 2, (t + b) / 2
        candidates = []
        for k, x, y, rx, by, x0, center, slope, lh in shape:
            if cx < x - 6 or cx > rx + 6 or cy < y - 6 or cy > by + 6:
                continue
            deviation = abs(cy - (center + (cx - x0) * slope)) / lh
            if deviation > 0.84:
                continue
            overlap = max(0, min(rx, h) - max(x, l)) / max(1, h - l)
            if overlap < 0.31:
                continue
            score = 1 - 0.40 * deviation - 0.4 * (1 - overlap)
            if k == previous or k == previous + 1:
                score += 0.02
            candidates.append((score, k))
        if not candidates:
            misses.append(wi)
            continue
        if len(candidates) > 1:
            for z, (score, k) in enumerate(candidates):
                ln = lines[k]
                s = truth[ln["start"] : ln["end"]].casefold().split()
                sim = max((LD.normalized_similarity(word["text"].casefold(), w) for w in s), default=0.0)
                candidates[z] = (score + 0.16 * sim, k)
        candidates.sort(reverse=True)
        score, k = candidates[0]
        ambiguous = len(candidates) > 1 and score - candidates[1][0] < 0.09
        groups[k].append((wi, min(1.0, score), ambiguous))
        previous = k
    return groups, misses


def digit_risk(a, b):
    if a == b:
        return False
    for op, i, j, u, v in operations(a, b):
        if op == "KEEP":
            continue
        x, y = a[i:j], b[u:v]
        if any(c.isdecimal() for c in x + y):
            if len(x) != len(y) or any((p, q) not in CONF for p, q in zip(x, y)):
                return True
    return False


def links(a, b):
    """DP character map induces connected components of token spans (N:M)."""
    ta = list(TOK.finditer(a))
    tb = list(TOK.finditer(b))
    if not ta or not tb:
        return
    if a == b:
        for t in ta:
            yield t.start(), t.end(), t.start(), t.end()
        return
    ai = [-1] * len(a)
    bi = [-1] * len(b)
    for k, m in enumerate(ta):
        ai[m.start() : m.end()] = [k] * (m.end() - m.start())
    for k, m in enumerate(tb):
        bi[m.start() : m.end()] = [k] * (m.end() - m.start())
    edge = []
    for op, i, j, u, v in LD.opcodes(a, b):
        for x, y in zip(range(i, j), range(u, v)):
            s, t = ai[x], bi[y]
            if s < 0 or t < 0:
                continue
            if edge and (edge[-1][1] == s or edge[-1][3] == t):
                edge[-1][1], edge[-1][3] = s, t
            else:
                edge.append([s, s, t, t])
    for i, j, u, v in edge:
        yield ta[i].start(), ta[j].end(), tb[u].start(), tb[v].end()


def analyze(d, im, o, quality):
    a, b = o["text"], d["text"]
    words = o["words"]
    geo = im["geometry"]
    groups, misses = assign(d, o, geo)
    lines = d["lines"]
    bad = set(geo["lines"]["occluded"] + geo["lines"]["unreadable"])
    tags = defaultdict(list)
    for ent in d["entities"]:
        tags[ent["line"]].append(ent)
    candidates = []
    blocked = []
    summaries = {}
    maps = []

    def record(level, i, j, u, v, ids, spatial, reason="", etype=None):
        x, y = a[i:j], b[u:v]
        equal = x == y
        if not x or not y:
            reason = reason or "missing_text"
        if not equal:
            dist = LD.distance(x, y)
            rate = dist / max(1, len(y))
            if rate > 0.31 and not (len(y) >= 2 and dist == 1 and (x, y) in CONF):
                reason = reason or "high_cer"
            if digit_risk(x, y):
                reason = "ambiguous_digits"
        else:
            rate = 0.0
        conf = round(sum(words[k]["confidence"] for k in ids) / max(1, len(ids)), 4)
        if quality == "extreme" and not equal and conf < 0.42:
            reason = reason or "poor_visibility"
        score = round(0.55 * max(0, 1 - rate) + 0.45 * spatial, 4)
        if score < 0.72:
            reason = reason or "weak_geometry"
        if reason:
            blocked.append([level, i, j, u, v, reason, score, etype])
            return False
        candidates.append([level, i, j, u, v, ids[0], ids[-1], conf, score, etype])
        return True

    for k, line in enumerate(lines):
        u, v = line["start"], line["end"]
        entries = groups.get(k, [])
        if not entries:
            blocked.append(["line", None, None, u, v, "missing_text", 0, None])
            continue
        ids = [e[0] for e in entries]
        i, j = words[ids[0]]["start"], words[ids[-1]]["end"]
        spatial = sum(z[1] for z in entries) / len(entries)
        reason = ""
        if k in bad:
            reason = "occluded_or_lost"
        elif ids[-1] - ids[0] + 1 != len(ids):
            reason = "interleaved_columns"
        elif any(z[2] for z in entries):
            reason = "ambiguous_location"
        elif any(words[k2]["bbox"][0] + 12 < words[k1]["bbox"][0] for k1, k2 in zip(ids, ids[1:])):
            reason = "reading_order"
        x, y = a[i:j], b[u:v]
        ops = operations(x, y)
        maps.append([k, ids, i, j, u, v, ops, reason])
        summaries[k] = (ids, spatial, reason)
        if reason:
            blocked.append(["line", i, j, u, v, reason, 0, None])
            continue
        record("line", i, j, u, v, ids, spatial)
        if LD.normalized_distance(x, y) > 0.48:
            continue
        token_links = list(links(x, y))
        for l, r, s, t in token_links:
            wi = [z for z in ids if words[z]["start"] < i + r and words[z]["end"] > i + l]
            if not wi:
                continue
            entity = next(
                (e["type"] for e in tags[k] if e["start"] <= s + u and e["end"] >= t + u), None
            )
            ok = record("word", i + l, i + r, u + s, u + t, wi, spatial, etype=entity)
            if not ok:
                continue
            xx, yy = x[l:r], y[s:t]
            for op, al, ar, bl, br in operations(xx, yy):
                if op == "KEEP":
                    # One invariant character per correct run is sufficient for balancing.
                    if ar - al >= 2:
                        z = (u + s + al) % (ar - al)
                        record(
                            "character",
                            i + l + al + z,
                            i + l + al + z + 1,
                            u + s + bl + z,
                            u + s + bl + z + 1,
                            wi,
                            spatial,
                            etype=entity,
                        )
                elif op == "REPLACE":
                    for src, dst in zip(range(al, ar), range(bl, br)):
                        if xx[src].isspace() or yy[dst].isspace():
                            continue
                        # One-character pairs need the parent token and both contexts.
                        candidates.append(
                            [
                                "character",
                                i + l + src,
                                i + l + src + 1,
                                u + s + dst,
                                u + s + dst + 1,
                                wi[0],
                                wi[-1],
                                round(sum(words[w]["confidence"] for w in wi) / len(wi), 4),
                                round(spatial * 0.45 + 0.55 * LD.normalized_similarity(xx, yy), 4),
                                entity,
                            ]
                        )
        for tag in tags[k]:
            left, right = tag["start"] - u, tag["end"] - u
            selected = [e for e in token_links if e[2] < right and e[3] > left]
            if not selected or selected[0][2] != left or selected[-1][3] != right:
                blocked.append(
                    ["entity", i, j, tag["start"], tag["end"], "ambiguous_boundary", 0, tag["type"]]
                )
                continue
            start, end = i + selected[0][0], i + selected[-1][1]
            wi = [z for z in ids if words[z]["start"] < end and words[z]["end"] > start]
            if wi:
                record("entity", start, end, tag["start"], tag["end"], wi, spatial, etype=tag["type"])
    for idx, block in enumerate(d["blocks"]):
        ks = [i for i, l in enumerate(lines) if l["block"] == idx]
        if len(ks) < 2:
            continue
        if any(i not in summaries or summaries[i][2] for i in ks):
            blocked.append(
                ["block", None, None, block["start"], block["end"], "incomplete_block", 0, None]
            )
            continue
        ids = [wi for k in ks for wi in summaries[k][0]]
        why = "" if ids == list(range(ids[0], ids[-1] + 1)) else "reading_order"
        record(
            "block",
            words[ids[0]]["start"],
            words[ids[-1]]["end"],
            block["start"],
            block["end"],
            ids,
            min(summaries[k][1] for k in ks),
            why,
        )
    allids = [wi for i in sorted(summaries) for wi in summaries[i][0]]
    why = (
        ""
        if (
            allids == list(range(len(words)))
            and len(summaries) == len(lines)
            and not bad
            and not any(x[2] for x in summaries.values())
        )
        else "incomplete_or_reordered"
    )
    if words:
        record("document", 0, len(a), 0, len(b), list(range(len(words))), 0.96, why)
    return dict(
        candidates=candidates,
        review=blocked,
        lines=maps,
        unassigned=misses,
        document_operations=operations(a, b),
        cer=round(LD.distance(a, b) / max(1, len(b)), 5),
        wer=round(LD.distance(a.split(), b.split()) / max(1, len(b.split())), 5),
    )


def align_document(job):
    n = job[0]
    doc = load(path(n, "render"))
    media = load(path(n, "degrade"))
    out = {}
    for engine in ["tesseract", "rapidocr"] if is_rapid(job) else ["tesseract"]:
        readings = load(path(n, "ocr." + engine))
        out[engine] = {q: analyze(doc, media[q], readings[q], q) for q in QUALITIES}
    return out
