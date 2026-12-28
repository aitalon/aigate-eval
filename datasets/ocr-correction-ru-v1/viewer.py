"""Build an offline inspection report over the real first cycle of templates."""

import argparse, orjson, base64
from itertools import islice

from pipeline import ROOT, plan, path, QUALITIES, load, atomic


def build(pilot, portable=False):
    base = ROOT / ".pilot" / "export" if pilot else ROOT
    samples = []
    limit = 10 if (pilot or portable) else 200
    for n, cat, i in islice(plan(), limit):
        d = load(path(n, "render"))
        images = load(path(n, "degrade"))
        alignment = load(path(n, "align"))
        readings = {e: load(path(n, "ocr." + e)) for e in alignment}
        assert len(readings) == 2
        pages = {}
        for q in QUALITIES:
            image = images[q]
            geometry = image["geometry"]
            params = image["params"]
            engines = {}
            for name in readings:
                record = readings[name][q]
                a = alignment[name][q]
                words = [
                    [w["bbox"], w["start"], w["end"], round(w["confidence"], 2)] for w in record["words"]
                ]
                engines[name] = [record["text"], words, a["cer"], a["wer"], len(a["review"])]
            entities = [
                [poly, ent["type"], ent["text"]]
                for poly, ent in zip(geometry["entities"]["quads"], d["entities"], strict=True)
            ]
            img_path = ("../../" if pilot else "") + image["path"]
            if portable:
                ext = "png" if q == "clean" else "jpeg"
                img_path = f"data:image/{ext};base64," + base64.b64encode(
                    (ROOT / image["path"]).read_bytes()
                ).decode("ascii")
            pages[q] = dict(
                file=img_path,
                width=params["width"],
                height=params["height"],
                words=geometry["words"]["quads"],
                entities=entities,
                lost=sorted(set(geometry["words"]["unreadable"] + geometry["words"]["occluded"])),
                ocr=engines,
            )
        samples.append(
            dict(
                id=d["document_id"],
                template=d["template_id"],
                title=d["text"].splitlines()[0],
                category=cat,
                text=d["text"],
                pages=pages,
            )
        )
    report = load(base / "qa" / "validation.json")
    manifest = load(base / "manifest.json")
    gen = (
        load(ROOT / "imagegen" / "summary.json") if (ROOT / "imagegen" / "summary.json").exists() else {}
    )
    gallery = []
    if gen:
        import json

        originals = [
            item
            for item in map(orjson.loads, (ROOT / "imagegen" / "manifest.jsonl").read_bytes().splitlines())
            if item["quality"] == "original"
        ]
        sample_ids = {"ig-0011", "ig-0016"}
        sample_ids.update(sorted(x["original_id"] for x in originals)[-3:])
        for x in originals:
            uid = x["original_id"]
            if portable and uid not in sample_ids:
                continue
            meta = json.loads((ROOT / x["metadata"]).read_text(encoding="utf-8-sig"))
            url = ("../../" if pilot else "") + x["path"]
            if portable:
                url = "data:image/png;base64," + base64.b64encode(
                    (ROOT / x["path"]).read_bytes()
                ).decode("ascii")
            gallery.append(
                dict(
                    id=uid,
                    url=url,
                    cat=x["category"],
                    ref=meta["actual_text"] if meta.get("verified") else None,
                    readings={k: load(ROOT / z["path"])["text"] for k, z in x["ocr"].items()},
                )
            )
        gallery.sort(key=lambda g: g["id"])
    data = (
        orjson.dumps(
            dict(
                docs=samples,
                gallery=gallery,
                stats=report,
                pairs=manifest["pairs"]["verified"],
                prepared=manifest["prepared"],
                gen=gen,
                partial=pilot,
            )
        )
        .decode()
        .replace("<", r"\u003c")
    )
    template = (ROOT / "qa" / "viewer.html").read_text(encoding="utf-8")
    name = "OCR-Correction-RU-v1.html" if portable else "report.html"
    atomic(base / name, template.replace("__DATA__", data).encode("utf-8"))
    print("Viewer", len(samples), "documents", len(data), "JSON characters")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--portable", action="store_true")
    args = ap.parse_args()
    build(args.pilot, args.portable)
