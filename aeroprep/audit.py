"""Read-only image audit for full CVAT backup archives."""
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import BadZipFile

from PIL import Image, ImageOps, UnidentifiedImageError

from .audit_config import capture, profile, sidecar
from .audit_report import write_report
from .backup import inspect_backups
from .coverage import aggregate, iou
from .backup import open_source
from .imaging import coordinate_image, geometry, measure, quality


def flag(row, code, observed, criterion, action, obj=None):
    row["issues"].append(dict(code=code, observed=observed,
                         criterion=criterion, action=action, object_id=obj))


def measure_quality(row, stats, obj=None):
    if stats["focus"] != "no_flag":
        flag(row, stats["focus"], stats, "textured tiles; Sobel energy <25 and Laplacian variance <12",
             "Inspect the original crop at model input size.", obj)
    if max(stats["bright_fraction"], stats["dark_fraction"]) >= .20:
        flag(row, "clipping", max(stats["bright_fraction"], stats["dark_fraction"]),
             "at least 20% of grayscale pixels at levels 0–3 or 252–255",
             "Check whether detail is lost or the surface is naturally dark/bright.", obj)


def frame_report(task, frame, archive, metadata, model):
    loc = [task["archive"], task["task"], frame["frame"], frame["path"]]
    ident = hashlib.sha256(json.dumps(loc, ensure_ascii=True).encode()).hexdigest()[:24]
    shapes = [a for a in frame["annotations"] if a["type"] != "tag"]
    reviewed = metadata.get("review")
    row = dict(id=ident, archive=loc[0], task=loc[1], frame=loc[2], path=loc[3], sha256=frame["sha256"],
               manifest_size=[frame["width"], frame["height"]], task_labels=sorted(task["labels"]), status="deleted" if frame["deleted"] else "pending", objects=[], issues=[], uncertain_classes=[],
               meta=metadata.copy(), meta_conflicts=[], meta_source={k: "user_csv" for k in metadata},
               content_review=reviewed or "unreviewed", coordinates_ok=False,
               background="annotated" if shapes else
               ("verified_background" if reviewed == "verified_background" else "unreviewed"))
    if frame["deleted"]:
        return row
    if reviewed == "verified_background" and shapes:
        row["content_review"] = "conflicting"
        flag(row, "review_conflict", reviewed, "object labels present", "Review annotations and CSV together.")
    try:
        with archive.open(frame["path"]) as fp, Image.open(fp) as src:
            fmt = src.format
            row["capture"] = capture(src)
            if task.get("kind")=="image_folder":
                row["unannotated_folder"] = True
                image,ok = ImageOps.exif_transpose(src).convert("RGB"),True
            else:
                image, ok = coordinate_image(src, (frame["width"], frame["height"]))
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, BadZipFile, Image.DecompressionBombError) as err:
        row["status"] = "unsupported_or_unrecognized" if isinstance(
            err, UnidentifiedImageError) else "decode_failed"
        flag(row, row["status"], str(err), "Pillow image decode", "Check original bytes and decoder.")
        return row
    row.update(status="decoded", format=fmt, size=image.size, coordinates_ok=ok, quality=quality(image))
    row["focus"] = row["quality"]["focus"]
    row["exposure"] = "clipping" if max(row["quality"]["dark_fraction"],
                                        row["quality"]["bright_fraction"]) >= .20 else "no_flag"
    measure_quality(row, row["quality"])
    if not ok:
        flag(row, "coordinate_frame_uncertain", [frame["width"], frame["height"], *image.size],
             "manifest dimensions and EXIF basis", "Verify annotation orientation and dimensions.")
    if row["background"] == "unreviewed":
        flag(row, "empty_unverified", 0, "no object labels",
             "Confirm background or annotate missing objects.")
    for idx, a in enumerate(shapes):
        obj = {"id": idx, "class": a["label"], "type": a["type"], "job_index": a["job_index"]}
        row["objects"].append(obj)
        points, reason = geometry(a, image.size, task["labels"][a["label"]]) if ok else (
            [], "coordinate_frame_uncertain")
        if reason:
            obj["error"] = reason
            row["uncertain_classes"].append(a["label"])
            flag(row, reason, a.get("points"), "CVAT type and pixel geometry",
                 "Check this object's source label.", idx)
            continue
        obj.update(measure(points, image, model, a["type"] == "polygon"))
        measure_quality(row, obj["quality"], idx)
        if obj["short_px"] < 8 or obj.get("mask_pixels", 2) <= 1:
            flag(row, "small_input_object", {"short_px": obj["short_px"], "mask_pixels": obj.get("mask_pixels")},
                 "review cue: short side <8 px or mask ≤1 pixel", "Inspect the target-size crop; retain useful hard examples.", idx)
        for prev in row["objects"][:-1]:
            if "points" in prev and (iou(prev, obj) or 0) >= .95:
                flag(row, "overlap_candidate", [prev["id"], idx],
                     "mask IoU ≥0.95", "Check overlap or duplicate labels.", idx)
    return row


def run(args):
    cfg = profile(args.profile)
    paths = sorted({p.resolve() for p in args.backups})
    meta = sidecar(args.metadata, {str(p) for p in paths})
    inspected = inspect_backups(paths)
    rows, groups = [], []
    labels = set()
    for task in inspected["tasks"]:
        labels.update(task["labels"])
        selection = []
        with open_source(task["archive"]) as archive:
            for frame in task["frames"]:
                key = task["archive"], frame["path"]
                selection.append(frame_report(task, frame, archive, meta.pop(key, {}), cfg["model_input"]))
        rows.extend(selection)
        groups.append(aggregate(selection, cfg["coverage_goals"], task["archive"]))
    failed_archives = {e["archive"] for e in inspected["errors"]}
    meta = {key: value for key, value in meta.items() if key[0] not in failed_archives}
    if meta:
        raise ValueError(f"CSV rows have no matching frame: {next(iter(meta))}")
    unknown = {g["class_name"] for g in cfg["coverage_goals"]}-labels
    if unknown and not inspected["errors"]:
        raise ValueError(f"Unknown profile class(es): {sorted(unknown)}")
    if unknown:
        inspected["errors"].append(
            {"archive": "profile", "message": f"Classes not observed in processed inputs: {sorted(unknown)}"})
    combined = aggregate(rows, cfg["coverage_goals"], "combined")
    result = dict(analyzer_version=1, profile=cfg, errors=inspected["errors"], images=rows,
                  archives=groups, combined=combined, partial=bool(inspected["errors"]) or
                  any(r["status"] not in {"decoded", "deleted"} for r in rows))
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError(f"Output directory already exists: {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        write_report(stage, result)
        stage.rename(out)
    print(
        f"{len(rows)} frames; {combined['usable_unique_images']} decoded unique images. Report: {out/'report.html'}")
    return int(result["partial"])
