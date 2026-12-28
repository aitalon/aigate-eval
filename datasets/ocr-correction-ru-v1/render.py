"""Single-page typesetter. Offsets are Unicode code points, right endpoints exclusive."""

from pathlib import Path
import random, math, re
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
from content_ru import make

cv2.setNumThreads(1)
FONTS = [
    ("arial", "arialbd", "ariali"),
    ("times", "timesbd", "timesi"),
    ("calibri", "calibrib", "calibrii"),
    ("georgia", "georgiab", "georgiai"),
    ("verdana", "verdanab", "verdanai"),
    ("consola", "consolab", "consolai"),
    ("arialn", "arialnb", "arialni"),
]
THEMES = [
    ("#223b59", "#e3ecf6", "#171f27"),
    ("#246359", "#e2efec", "#1c2422"),
    ("#6c2e35", "#f3e8e5", "#291e21"),
    ("#393738", "#ebebea", "#161616"),
    ("#354d6f", "#edf2fb", "#101828"),
    ("#49422a", "#f1efda", "#2b271d"),
]


@lru_cache(maxsize=160)
def font(face, size):
    return ImageFont.truetype(
        str(Path("C:/Windows/Fonts") / (face + ".ttf")), size, layout_engine=ImageFont.Layout.BASIC
    )


@lru_cache(maxsize=40000)
def advance(face, size, ch):
    return round(font(face, size).getlength(ch))


def width(s, face, size, track=0):
    return sum(advance(face, size, c) + track for c in s)


def render(n, category, index):
    doc = make(n, category, index)
    body = doc.pop("body")
    layout = doc["layout"]
    r = random.Random(doc["seed"])
    choose = r.choice
    landscape = layout in ["ledger", "register", "columns"] or (layout == "card" and r.random() < 0.8)
    if layout == "receipt":
        w, h = choose([(790, 1200), (890, 1280), (824, 1180)])
    elif landscape:
        w, h = choose([(1376, 960), (1456, 1032), (1400, 1024), (1280, 928)])
    else:
        w, h = choose([(1104, 1512), (1160, 1584), (1152, 1620), (1120, 1504)])
    two = layout in ["card", "columns"] and len(body) > 3
    faces = choose(FONTS[:5] if layout in ["letter", "notice", "dossier"] else FONTS)
    if two:
        faces = choose([FONTS[6], FONTS[2], FONTS[1]])
    if layout == "receipt" and r.random() < 0.5:
        faces = FONTS[5]
    accent, pale, ink = choose(THEMES)
    paper = choose(["#ffffff", "#fffefb", "#fdfcf4", "#f8fafd", "#fffaf3"])
    margin = r.randint(32, 60) if layout != "letter" else r.randint(70, 96)
    area = w - margin * 2
    body_size = choose([25, 27, 28, 29, 31, 33, 35, 36]) if not two else choose([23, 25, 27, 29])
    gap = r.randint(10, 19)
    top = r.randint(24, 56)
    stripe = choose([0, 0, 1, 2])
    framed = layout in ("card", "form", "dossier", "register")
    title_center = layout in ("card", "receipt", "notice", "letter") or choose([False, False, True])
    stamp = (
        "УЧЕБНЫЙ ОБРАЗЕЦ   /   НЕДЕЙСТВИТЕЛЕН"
        if category == "personal"
        else "ОБРАЗЕЦ   •   СИНТЕТИЧЕСКИЕ ДАННЫЕ"
    )
    body.append([(False, [(stamp, [])])])
    col_break = 2
    if two:
        col_break = min(
            range(2, len(body) - 1),
            key=lambda i: abs(sum(map(len, body[1:i])) - sum(map(len, body[i:-1]))),
        )
    content_rows = sum(map(len, body[1:-1]))
    if two:
        content_rows = max(sum(map(len, body[1:col_break])), sum(map(len, body[col_break:-1])))
    line_step = min(
        int(body_size * r.uniform(1.49, 2.04)),
        (h - 2 * top - 160 - gap * (len(body) - 1)) // max(1, content_rows),
    )
    line_step = max(19, line_step)
    body_size = min(body_size, int(line_step * 0.75))
    positions = []
    cursor = top
    column_y = 0
    for bi, block in enumerate(body):
        if bi == 0:
            positions.append((margin, cursor, area, 73))
            cursor += 73 + gap
            column_y = cursor
        elif bi == len(body) - 1:
            positions.append((margin, h - top - 42, area, 42))
        else:
            if two and bi == col_break:
                cursor = column_y
            bw = (area - 32) // 2 if two else area
            x = margin + (bw + 32 if two and bi >= col_break else 0)
            positions.append((x, cursor, bw, line_step))
            cursor += len(block) * line_step + gap
    bottom = max(y + len(body[i]) * step for i, (_, y, _, step) in enumerate(positions[:-1]))
    if bottom > h - top - 50:
        h = bottom + top + 65
        positions[-1] = (margin, h - top - 42, area, 42)
    canvas = Image.new("RGB", (w, h), paper)
    dr = ImageDraw.Draw(canvas)
    if stripe == 1:
        dr.rectangle((0, 0, 14, h), fill=accent)
    if stripe == 2:
        dr.rectangle((0, 0, w, 10), fill=accent)
    if framed:
        dr.rectangle((margin - 16, top - 12, w - margin + 16, h - top + 7), outline=accent, width=2)
    if two:
        dr.line((w // 2, column_y, w // 2, bottom), fill=accent, width=2)
    lines, words, entities, blocks = [], [], [], []
    text = ""

    def union(boxes):
        return [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]

    tracks = choose([0, 0, 0, 0, 0, 1])
    for bi, block in enumerate(body):
        bx, by, bw, step = positions[bi]
        begin = len(lines)
        title = bi == 0
        footer = bi == len(body) - 1
        table = layout in ("ledger", "register", "form") or category == "tables"
        widths = {}
        for heading, cells in block:
            k = len(cells)
            m = widths.setdefault(k, [0] * k)
            for j, (s, _) in enumerate(cells):
                m[j] = max(m[j], width(s, faces[0], 24) + 34)
        for k, ms in widths.items():
            # Balance columns across all rows of this block.
            portions = [(v / sum(ms)) ** 0.92 for v in ms]
            edges = [round(bw * sum(portions[:j]) / sum(portions)) for j in range(k + 1)]
            widths[k] = edges
        dark = title and layout in ("report", "register", "dossier")
        if dark:
            dr.rectangle((bx, by, bx + bw, by + step - 2), fill=accent)
        if footer or (not title and layout == "letter" and bi == 1):
            dr.line((bx, by - 4, bx + bw, by - 4), fill=accent, width=2)
        for row, (heading, cells) in enumerate(block):
            y = by + step * row
            k = len(cells)
            edges = widths[k]
            if (
                heading
                or (k > 1 and table and row % 2 == 0)
                or (layout == "dossier" and row == 0 and not title and not footer)
            ):
                dr.rectangle((bx, y, bx + bw, y + step - 1), fill=pale)
            if title and not dark:
                dr.line((bx, y + step - 2, bx + bw, y + step - 2), fill=accent, width=3)
            if heading:
                dr.rectangle((bx, y, bx + 4, y + step - 2), fill=accent)
            for col, (s, tags) in enumerate(cells):
                x = bx + edges[col]
                cw = edges[col + 1] - edges[col]
                if k > 1 and table:
                    dr.rectangle((x, y, x + cw, y + step), outline="#9aa5b0")
                elif layout in ("card", "form", "receipt") and not heading and not title and not footer:
                    dr.line((x, y + step - 2, x + cw - 4, y + step - 2), fill="#c8cccf")
                if not s:
                    continue
                strong = title or heading or (k > 1 and col == 0 and layout in ("form", "card"))
                face = (
                    faces[1]
                    if strong
                    else (
                        faces[2] if footer or (k == 1 and row > 0 and r.random() < 0.085) else faces[0]
                    )
                )
                size = choose([36, 39, 42, 45]) if title else (20 if footer else body_size)
                track = tracks if (title or heading) else 0
                room = cw - 20
                if width(s, face, size, track) > room:
                    track = 0
                if width(s, face, size) > room:
                    if size * room / width(s, face, size) < 18:
                        face = FONTS[-1][1 if strong else 0]
                    size = min(size, max(9, math.floor(size * room / max(1, width(s, face, size)))))
                if ("⁹" in s and face.startswith("arialn")) or (
                    "→" in s and face.startswith(("georgia", "verdana"))
                ):
                    face = "calibrib" if strong else "calibri"
                while width(s, face, size, track) > room and size > 6:
                    size -= 1
                ft = font(face, size)
                xs = [0]
                for ch in s:
                    xs.append(xs[-1] + advance(face, size, ch) + track)
                tx = x + 10
                if (title and title_center) or (layout == "receipt" and k == 1 and not heading):
                    tx = x + (cw - xs[-1]) // 2
                elif (footer and not title_center) or (col > 0 and re.fullmatch(r"[\d\s.,/%:-]+", s)):
                    tx = x + cw - 10 - xs[-1]
                l, t, rt, b = ft.getbbox(s)
                ty = y + (step - b + t) // 2 - t
                color = paper if dark else accent if strong or footer else ink
                if track:
                    for pos, ch in zip(xs, s):
                        dr.text((tx + pos, ty), ch, font=ft, fill=color)
                else:
                    dr.text((tx, ty), s, font=ft, fill=color)
                if text:
                    text += "  " if col and len(lines) > begin and lines[-1]["row"] == row else "\n"
                a = len(text)
                text += s

                def box(i, j):
                    return [tx + xs[i], ty + t, tx + xs[j], ty + b]

                lineid = len(lines)
                lines.append(
                    dict(
                        start=a,
                        end=len(text),
                        block=bi,
                        row=row,
                        column=col,
                        bbox=box(0, len(s)),
                        x=[tx + v for v in xs],
                        font=face,
                        px=size,
                        tracking=track,
                    )
                )
                for m in re.finditer(r"\S+", s):
                    words.append(
                        dict(
                            start=a + m.start(),
                            end=a + m.end(),
                            line=lineid,
                            bbox=box(m.start(), m.end()),
                        )
                    )
                for tag in tags:
                    i, j = tag["start"], tag["end"]
                    entities.append(dict(tag, start=a + i, end=a + j, bbox=box(i, j), line=lineid))
        blocks.append(
            dict(
                start=lines[begin]["start"],
                end=lines[-1]["end"],
                bbox=union([l["bbox"] for l in lines[begin:]]),
            )
        )
    doc.update(
        text=text,
        pages=[dict(page=1, width=w, height=h, start=0, end=len(text))],
        blocks=blocks,
        lines=lines,
        words=words,
        entities=entities,
        style=dict(paper=paper, ink=ink, accent=accent, font=faces[0], columns=2 if two else 1),
    )
    assert all(0 <= a < b <= w and 0 <= c < d <= h for a, c, b, d in (x["bbox"] for x in lines))
    assert all(text[e["start"] : e["end"]] == e["text"] for e in entities)
    return doc, cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
