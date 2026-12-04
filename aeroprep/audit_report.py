import csv
from html import escape
import json
import math
from pathlib import Path
from .backup import open_source

from PIL import Image, ImageDraw, ImageOps

from .imaging import coordinate_image, transform


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def link(row):
    return f'<a href="#i{row["id"]}">{escape(row["path"])} · {row["frame"]}</a>'


def preview(root, row, model):
    with open_source(row["archive"]) as archive, archive.open(row["path"]) as fp, Image.open(fp) as src:
        image = (ImageOps.exif_transpose(src).convert("RGB") if row.get("unannotated_folder") else
                 coordinate_image(src,row["manifest_size"])[0])
    original = image.copy()
    original.thumbnail((320, 240))
    overlay = original.copy()
    draw = ImageDraw.Draw(overlay)
    valid = [o for o in row["objects"] if "points" in o]
    for o in valid:
        points = [(x*original.width/image.width, y*original.height/image.height) for x, y in o["points"]]
        draw.line(points+points[:1], fill="#00e8ff", width=2)
    card = Image.new("RGB", (960, 266), "#202020")
    card.paste(original, (0, 0))
    card.paste(overlay, (320, 0))
    painter = ImageDraw.Draw(card)
    painter.text((4, 243), "Source", fill="white")
    painter.text((324, 243), "CVAT outlines", fill="white")
    if valid:
        obj = min(valid, key=lambda o: o["short_px"])
        sx, sy, _, _ = transform(image.size, model)
        x, y, u, v = obj["roi"]
        # Build the crop on the target sampling grid before magnifying it.
        resized = image.resize((round(image.width*sx), round(image.height*sy)), Image.Resampling.BILINEAR)
        crop = resized.crop((int(x*sx), int(y*sy), math.ceil(u*sx), math.ceil(v*sy)))
        factor = min(320/crop.width, 240/crop.height)
        card.paste(crop.resize((max(1, int(crop.width*factor)), max(1, int(crop.height*factor))),
                               Image.Resampling.NEAREST), (640, 0))
        w, h = obj["input_wh"]
        painter.text((644, 243), f"Object {obj['id']} at input: {w:.1f} x {h:.1f} px", fill="white")
    path = Path("previews")/(row["id"]+".jpg")
    card.save(root/path, quality=88)
    return path.as_posix()


def write_report(root, data):
    rows = data["images"]
    lookup = {r["id"]: r for r in rows}
    diffs = data["combined"]["conflicts"]
    disputed = {key for d in diffs for key in d["images"]}

    def priority(row):
        serious = any(o.get("error") for o in row["objects"])
        return (row["id"] not in disputed, not serious, row["status"] == "decoded",
                not any(i["code"] != "insufficient_evidence" for i in row["issues"]), row["id"])
    review = sorted((r for r in rows if r["issues"] or r["id"] in disputed), key=priority)
    (root/"previews").mkdir()
    candidates = [r for r in review if r["status"] == "decoded"]
    for row in (candidates or [r for r in rows if r["status"] == "decoded"])[:24]:
        row["preview"] = preview(root, row, data["profile"]["model_input"])
    (root/"audit.json").write_text(dump(data), encoding="utf-8")
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>AeroPrep audit</title>',
             '<style>body{font:16px system-ui;max-width:70rem;margin:2rem auto;padding:0 1rem}section,details{margin:1rem 0}code{overflow-wrap:anywhere}img{max-width:100%}summary{cursor:pointer}</style>',
             '<h1>AeroPrep data audit</h1><a href="audit.json">Detailed JSON</a> · <a href="coverage.csv">Coverage CSV</a>']
    if data["partial"]:
        parts.append('<p><strong>Partial results. Counts describe only the processed inputs.</strong></p>')
        parts.extend('<p>'+escape(dump(e))+'</p>' for e in data["errors"])
    if data["profile"]["input_assumed"]:
        parts.append('<p>Input-size estimates assume 640 × 640 letterbox.</p>')
    parts.append('<h2>Review first</h2>'+(' · '.join(map(link, review[:24])) or 'No automatic flags.'))
    parts.append('<h2>Capture coverage</h2>')
    with (root/"coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scope", "metric", "condition", "value", "unknown",
                        "minimum_missing", "maximum_missing", "status", "sites", "site_status"])
        for group in [data["combined"], *data["archives"]]:
            parts.append('<h3>'+escape(group["scope"])+'</h3>')
            for key in ("frames", "usable_unique_images", "sites", "site_unknown_images", "valid_object_records"):
                writer.writerow([group["scope"], key, "", group[key]])
            parts.append(
                f'<p>{group["usable_unique_images"]} unique decoded images · {group["sites"]} confirmed sites</p>')
            for axis, hist in {"class": group["class_unique_images"], **group["distributions"]}.items():
                parts.append('<p>'+escape(axis+' — '+dump(hist))+'</p>')
                for value, count in hist.items():
                    writer.writerow([group["scope"], axis, value, count])
            for g in group["goals"]:
                writer.writerow([group["scope"], "goal", dump(g["goal"]), g["known"], g["unknown"], g["minimum_missing"],
                                 g["maximum_missing"], g["status"], g["sites"], g["site_status"]])
                action = {"short": f'Collect at least {g["minimum_missing"]} more images.',
                          "review_first": 'Verify unknown samples before scheduling capture.', "met": 'Image target met.'}[g["status"]]
                parts.append('<section><b>'+action+'</b> '+escape(dump(g["goal"])) +
                             f'<br>{g["known"]} confirmed · {g["unknown"]} uncertain · {g["sites"]} confirmed sites ({g["site_status"]})')
                if g["missing_sites_if_all_known"]:
                    parts.append(f' · Include at least {g["missing_sites_if_all_known"]} new sites.')
                for field in ("known_images", "unknown_images"):
                    parts.append('<details><summary>'+field+'</summary>' +
                                 ' · '.join(link(lookup[k]) for ids in g[field] for k in ids)+'</details>')
                parts.append('</section>')
    for diff in data["combined"]["metadata_conflicts"]:
        parts.append('<p>Conflicting metadata: '+escape(diff["field"]+' '+dump(diff["values"]))+' · ' +
                     ' ↔ '.join(link(lookup[k]) for k in diff["images"])+'</p>')
    parts.append('<h2>Duplicate-image label review</h2>')
    for d in diffs:
        parts.append('<p>'+' ↔ '.join(link(lookup[k]) for k in d["images"])+' '+escape(dump(d))+'</p>')
        for k in d["images"]:
            if "preview" in lookup[k]:
                parts.append(
                    f'<img width="440" loading="lazy" src="{lookup[k]["preview"]}" alt="Label comparison">')
    parts.append('<h2>Source images</h2>')
    for r in rows:
        parts.append(f'<section id="i{r["id"]}"><b>'+escape(r["path"])+'</b> · '+escape(r["task"])+' · ' +
                     escape(r["archive"])+f' · frame {r["frame"]}<br>'+escape(r["status"]+' · '+r["content_review"]))
        if "preview" in r:
            parts.append(
                f'<br><img loading="lazy" src="{r["preview"]}" alt="Source, overlay and model-input crop">')
        for issue in r["issues"]:
            parts.append('<details><summary>'+escape(issue["code"]+' — '+issue["action"])+'</summary><code>' +
                         escape(dump(issue))+'</code></details>')
        parts.append('</section>')
    (root/"report.html").write_text('\n'.join(parts)+'</html>', encoding="utf-8")
