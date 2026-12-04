"""Persistent review decisions and their original CVAT records."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from .backup import open_source

from PIL import Image, ImageOps

from .backup import inspect_backup
from .imaging import coordinate_image, geometry, quality, color_signature
from .audit_config import capture


def new_project():
    return dict(version=1, archives={}, images={}, rejected=[])


def save(project, path, *, exclusive=False):
    with NamedTemporaryFile("w", dir=Path(path).parent, delete=False, encoding="utf-8") as tmp:
        try:
            json.dump(project, tmp, ensure_ascii=False, allow_nan=False)
        except BaseException:
            tmp.close()
            os.unlink(tmp.name)
            raise
    try:
        if exclusive:
            if os.name=="nt":
                os.rename(tmp.name,path)
            else:
                os.link(tmp.name,path)
        else:
            os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load(path):
    project = json.loads(Path(path).read_text(encoding="utf-8"))
    if project.get("version") != 1 or not isinstance(project.get("images"), dict):
        raise ValueError("Unsupported AeroPrep project")
    return project


def read_image(archive, source, digest, inspect=False):
    data = archive.read(source["path"])
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Source image changed: {source['path']}")
    with Image.open(BytesIO(data)) as original:
        if inspect:
            source["capture"] = capture(original)
            source["bytes"] = len(data)
        if source.get("unannotated_folder"):
            image, ok = ImageOps.exif_transpose(original).convert("RGB"), True
        else:
            image, ok = coordinate_image(original, source["manifest"])
    if not ok:
        raise ValueError(f"Unconfirmed annotation coordinates: {source['path']}")
    return image


def import_archive(project, path):
    path = str(Path(path).resolve())
    if path in project["archives"]:
        raise ValueError(f"Already imported: {path}")
    task = inspect_backup(path)
    records = []
    with open_source(path) as archive:
        for f in task["frames"]:
            if f["deleted"]:
                continue
            digest = f["sha256"]
            source = dict(archive=path, task=task["task"], path=f["path"], frame=f["frame"],
                          unannotated_folder=task.get("kind")=="image_folder",
                          manifest=[f["width"], f["height"]], objects=[], errors=[], tags=[])
            size, descriptor = None, None
            try:
                image = read_image(archive, source, digest, inspect=True)
                source["quality"] = quality(image)
                source["color_signature"] = color_signature(image)
                size = list(image.size)
                # A small intensity grid retains layout for rotation-aware candidate retrieval.
                descriptor = list(image.convert("L").resize((16, 16), Image.Resampling.BOX).tobytes())
                for idx, a in enumerate(f["annotations"]):
                    if a["type"] == "tag":
                        source["tags"].append(a["label"])
                        continue
                    points, error = geometry(a, image.size, task["labels"][a["label"]])
                    if error:
                        source["errors"].append(f"Object {idx}: {error}")
                        continue
                    xs, ys = zip(*points)
                    source["objects"].append(dict(id=idx, label=a["label"], type=a["type"], points=points,
                                                  box=[min(xs), min(ys), max(xs), max(ys)], job=a["job_index"]))
            except (OSError, ValueError, Image.DecompressionBombError) as err:
                source["errors"].append(str(err))
            source["size"] = size
            records.append((digest, source, descriptor))
    project["archives"][path] = dict(task=task["task"], labels=task["labels"],
                                     mapping={name: name for name in task["labels"]})
    for digest, source, descriptor in records:
        row = project["images"].setdefault(digest, dict(sources=[], chosen=None, site="", excluded=False,
                                                        background=False, descriptor=descriptor))
        if row["descriptor"] is None:
            row["descriptor"] = descriptor
        row["sources"].append(source)
        row["chosen"] = None
        row["background"] = False


def mapped(project, source):
    mapping = project["archives"][source["archive"]]["mapping"]
    return [{**obj, "class": mapping[obj["label"]]} for obj in source["objects"]]


def set_mapping(project, archive, label, target):
    archive = str(Path(archive).resolve())
    target = target.strip()
    if not target:
        raise ValueError("Enter a canonical class name.")
    project["archives"][archive]["mapping"][label] = target
    for row in project["images"].values():
        if any(s["archive"] == archive for s in row["sources"]):
            row["chosen"] = None


def selected(project, row):
    sources = row["sources"]
    if row["chosen"] is not None:
        return row["chosen"]
    if len(sources) == 1:
        return 0
    first = mapped(project, sources[0])

    def signature(objects):
        return sorted((o["class"], o["type"], tuple(map(tuple, o["points"]))) for o in objects)
    expected = signature(first)
    for source in sources[1:]:
        if (source["errors"] or sources[0]["errors"] or source["size"] != sources[0]["size"] or
                expected != signature(mapped(project, source))):
            return None
    return 0


def candidates(project):
    from .site_graph import candidates as edges
    return [(tuple(edge["pair"]),edge["similarity"]) for edge in edges(project)]
