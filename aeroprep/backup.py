"""Read image task backups without extracting their contents."""

from contextlib import nullcontext
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MANIFEST_PATH = "data/manifest.jsonl"


class BackupError(ValueError):
    """The backup could not be read or its frame mapping is unsupported."""


def _object(value, context):
    if not isinstance(value, dict):
        raise BackupError(f"{context} must be an object")
    return value


def _list(value, context):
    if not isinstance(value, list):
        raise BackupError(f"{context} must be an array")
    return value


def _frame(value, limit, context):
    if type(value) is not int or not 0 <= value < limit:
        raise BackupError(f"{context} is outside the image frame range: {value!r}")
    return value


def _path(name):
    if not isinstance(name, str) or "\\" in name or "\x00" in name:
        raise BackupError(f"Invalid ZIP path: {name!r}")
    parts = name.split("/")
    if any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise BackupError(f"Invalid ZIP path: {name!r}")
    return name


def _members(archive):
    members = {}
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        name = _path(entry.filename)
        if name in members:
            raise BackupError(f"Duplicate ZIP path: {name}")
        members[name] = entry
    return members


def _nonfinite(value):
    raise BackupError(f"Invalid non-finite JSON number: {value}")


def _finite_float(value):
    number = float(value)
    return number if math.isfinite(number) else _nonfinite(value)


def _json(archive, member):
    try:
        return json.loads(archive.read(member), parse_constant=_nonfinite, parse_float=_finite_float)
    except (UnicodeError, ValueError) as error:
        raise BackupError(f"Invalid JSON in {member.filename}: {error}") from error


def _manifest_images(archive, member, image_paths):
    with archive.open(member) as lines:
        image_type = None
        images = []
        seen = set()
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                entry = _object(json.loads(line), f"manifest line {number}")
            except (UnicodeError, json.JSONDecodeError) as error:
                raise BackupError(f"Invalid manifest JSON on line {number}") from error
            if "type" in entry:
                image_type = entry["type"]
                if image_type != "images":
                    raise BackupError(f"Unsupported manifest type: {image_type!r}")
                continue
            if "version" in entry:
                continue
            name, suffix = entry.get("name"), entry.get("extension")
            if not isinstance(name, str) or not isinstance(suffix, str):
                raise BackupError(f"Missing image name or extension on manifest line {number}")
            path = _path(f"data/{name}{suffix}")
            if path not in image_paths:
                raise BackupError(f"Manifest image is missing or unsupported: {path}")
            if path in seen:
                raise BackupError(f"Manifest lists an image more than once: {path}")
            seen.add(path)
            width, height = entry.get("width"), entry.get("height")
            if any(type(size) is not int or size < 1 for size in (width, height)):
                raise BackupError(f"Invalid image dimensions on manifest line {number}")
            images.append((path, width, height))
    if image_type != "images" or not images:
        raise BackupError("Expected a non-empty CVAT image manifest")
    return images


def _image_order(archive, members, data):
    if data.get("start_frame", 0) != 0 or data.get("frame_filter") not in (None, "", "step=1"):
        raise BackupError("Frame offsets and frame filters are not supported in stage 1")
    if data.get("custom_segments") or data.get("job_file_mapping") or data.get("validation_layout"):
        raise BackupError("Custom job mappings and validation pools are not supported in stage 1")

    image_paths = {
        name for name in members
        if name.startswith("data/") and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
    }
    if not image_paths:
        raise BackupError("No supported source images in data/. Export a full image task backup")
    sorting = data.get("sorting_method")
    if sorting not in ("lexicographical", "predefined", "random"):
        raise BackupError(f"Unsupported frame sorting method: {sorting!r}")
    if MANIFEST_PATH in members:
        images = _manifest_images(archive, members[MANIFEST_PATH], image_paths)
        if sorting == "lexicographical":
            return sorted(images), "lexicographical"
        return images, "manifest"

    if sorting != "lexicographical":
        raise BackupError("Predefined and random frame order require a manifest")
    if any(path.startswith("data/related_images/") for path in image_paths):
        raise BackupError("Backup contains auxiliary images but has no frame manifest")
    return [(path, None, None) for path in sorted(image_paths)], "lexicographical"


def _labels(task):
    labels = {}
    for raw_label in _list(task.get("labels"), "task labels"):
        label = _object(raw_label, "task label")
        name = label.get("name")
        if not isinstance(name, str) or not name.strip() or name in labels:
            raise BackupError(f"Invalid or duplicate task label: {name!r}")
        labels[name] = label.get("type", "any")
    return labels


def _coordinate(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _shape_warning(annotation):
    shape_type = annotation["type"]
    if shape_type not in {"polygon", "rectangle"}:
        return None
    points = annotation.get("points")
    required = 6 if shape_type == "polygon" else 4
    if not isinstance(points, list) or len(points) < required or len(points) % 2:
        return f"Invalid point list for {shape_type}"
    if shape_type == "rectangle" and len(points) != 4:
        return "Rectangle must have exactly four coordinates"
    if not all(_coordinate(value) for value in points):
        return f"Non-finite or non-numeric coordinates for {shape_type}"
    return None


def _jobs(task, annotations, frame_count, labels):
    job_specs = _list(task.get("jobs"), "task jobs")
    job_annotations = _list(annotations, "backup annotations")
    if not job_specs or len(job_specs) != len(job_annotations):
        raise BackupError("The task job count and annotation job count do not match")

    by_frame = defaultdict(list)
    covered = set()
    warnings = []
    for index, (raw_job, raw_annotations) in enumerate(zip(job_specs, job_annotations)):
        job = _object(raw_job, "job")
        job_data = _object(raw_annotations, "job annotations")
        if job.get("type", "annotation") != "annotation" or job.get("files"):
            raise BackupError("Only regular image annotation jobs are supported in stage 1")
        start = _frame(job.get("start_frame"), frame_count, "job start")
        stop = _frame(job.get("stop_frame"), frame_count, "job stop")
        if stop < start:
            raise BackupError(f"Job {index} has an inverted frame range")
        covered.update(range(start, stop + 1))
        if job_data.get("tracks") or job_data.get("intervals"):
            raise BackupError("Tracks and intervals are not supported in stage 1")

        for kind in ("shapes", "tags"):
            for raw_annotation in _list(job_data.get(kind, []), kind):
                annotation = _object(raw_annotation, "annotation")
                name = annotation.get("label")
                frame = _frame(annotation.get("frame"), frame_count, "annotation frame")
                if not start <= frame <= stop:
                    raise BackupError(f"Annotation at frame {frame} is outside job {index}")
                if not isinstance(name, str) or name not in labels:
                    raise BackupError(f"Unknown label at frame {frame}: {name!r}")
                shape_type = "tag" if kind == "tags" else annotation.get("type")
                if not isinstance(shape_type, str) or not shape_type:
                    raise BackupError(f"Missing shape type at frame {frame}")
                record = {**annotation, "type": shape_type, "job_index": index}
                by_frame[frame].append(record)
                if warning := _shape_warning(record):
                    warnings.append({"frame": frame, "job_index": index, "message": warning})

    if len(covered) != frame_count:
        raise BackupError("Image order and job ranges do not cover the same frames")
    return by_frame, warnings


def _sha256(archive, member):
    digest = hashlib.sha256()
    with archive.open(member) as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect(archive, path):
    members = _members(archive)
    if "task.json" not in members or "annotations.json" not in members:
        raise BackupError("Expected a CVAT Task backup with task.json and annotations.json")
    task = _object(_json(archive, members["task.json"]), "task")
    if task.get("version") != "1.0":
        raise BackupError(f"Unsupported CVAT backup version: {task.get('version')!r}")
    data = _object(task.get("data"), "task data")
    labels = _labels(task)
    ordered_images, ordering = _image_order(archive, members, data)
    by_frame, warnings = _jobs(
        task, _json(archive, members["annotations.json"]), len(ordered_images), labels
    )
    deleted = {
        _frame(value, len(ordered_images), "deleted frame")
        for value in _list(data.get("deleted_frames") or [], "deleted frames")
    }

    frames = []
    class_counts = Counter()
    shape_counts = Counter()
    for index, (member_path, width, height) in enumerate(ordered_images):
        records = by_frame.get(index, [])
        if index not in deleted:
            class_counts.update(record["label"] for record in records)
            shape_counts.update(record["type"] for record in records)
        frames.append({
            "frame": index,
            "path": member_path,
            "width": width,
            "height": height,
            "sha256": _sha256(archive, members[member_path]),
            "deleted": index in deleted,
            "annotations": records,
        })

    return {
        "archive": str(path),
        "task": task.get("name", path.stem),
        "ordering": ordering,
        "labels": labels,
        "frame_count": len(frames),
        "unlabeled_frames": [
            item["frame"] for item in frames if not item["deleted"] and not item["annotations"]
        ],
        "class_counts": dict(class_counts),
        "shape_counts": dict(shape_counts),
        "warnings": warnings,
        "frames": frames,
    }


class ImageFolder:
    def __init__(self,path):
        self.root = Path(path).resolve()

    def open(self,name):
        path = (self.root/name).resolve()
        if path.parent!=self.root:
            raise BackupError("Image is outside its source folder.")
        return path.open("rb")

    def read(self,name):
        with self.open(name) as fp:
            return fp.read()


def open_source(path):
    return nullcontext(ImageFolder(path)) if Path(path).is_dir() else ZipFile(path)


def inspect_folder(path):
    source = ImageFolder(path)
    members = sorted(p.name for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not members:
        raise BackupError("No supported images in this folder.")
    frames = [dict(frame=i,path=name,width=None,height=None,sha256=_sha256(source,name),
                   deleted=False,annotations=[]) for i,name in enumerate(members)]
    return dict(archive=str(path),task=path.name,ordering="filename",labels={},frames=frames,
                frame_count=len(frames),unlabeled_frames=list(range(len(frames))),class_counts={},shape_counts={},
                warnings=[],kind="image_folder")


def inspect_backup(path):
    path = Path(path)
    try:
        if path.is_dir():
            return inspect_folder(path)
        with ZipFile(path) as archive:
            return _inspect(archive, path)
    except (OSError, BadZipFile, RuntimeError, NotImplementedError, UnicodeError) as error:
        raise BackupError(f"Cannot read ZIP: {error}") from error


def inspect_backups(paths):
    tasks = []
    errors = []
    locations = defaultdict(list)
    for path in paths:
        try:
            task = inspect_backup(path)
        except BackupError as error:
            errors.append({"archive": str(path), "message": str(error)})
            continue
        tasks.append(task)
        for frame in task["frames"]:
            if not frame["deleted"]:
                locations[frame["sha256"]].append({
                    "archive": task["archive"], "task": task["task"],
                    "frame": frame["frame"], "path": frame["path"],
                })
    return {
        "report_version": 1,
        "tasks": tasks,
        "errors": errors,
        "exact_duplicate_groups": [
            {"sha256": digest, "frames": matches}
            for digest, matches in sorted(locations.items()) if len(matches) > 1
        ],
    }
