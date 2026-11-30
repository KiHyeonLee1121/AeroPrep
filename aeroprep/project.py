"""Persistent review decisions and their original CVAT records."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .backup import inspect_backup
from .imaging import coordinate_image, geometry


def new_project():
    return dict(version=1, archives={}, images={}, rejected=[])


def save(project, path):
    with NamedTemporaryFile("w", dir=Path(path).parent, delete=False, encoding="utf-8") as tmp:
        try:
            json.dump(project, tmp, ensure_ascii=False, allow_nan=False)
        except BaseException:
            tmp.close()
            os.unlink(tmp.name)
            raise
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load(path):
    project = json.loads(Path(path).read_text(encoding="utf-8"))
    if project.get("version") != 1 or not isinstance(project.get("images"), dict):
        raise ValueError("Unsupported AeroPrep project")
    return project


def read_image(archive, source, digest):
    data = archive.read(source["path"])
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Source image changed: {source['path']}")
    with Image.open(BytesIO(data)) as original:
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
    with ZipFile(path) as archive:
        for f in task["frames"]:
            if f["deleted"]:
                continue
            digest = f["sha256"]
            source = dict(archive=path, task=task["task"], path=f["path"], frame=f["frame"],
                          manifest=[f["width"], f["height"]], objects=[], errors=[], tags=[])
            size, descriptor = None, None
            try:
                image = read_image(archive, source, digest)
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
    keys = [k for k, r in sorted(project["images"].items()) if r["descriptor"] and not r["excluded"]]
    if len(keys) < 2:
        return []
    grids = np.asarray([project["images"][k]["descriptor"]
                       for k in keys], dtype=np.float32).reshape(-1, 16, 16)
    vectors = (grids - grids.mean(axis=(1, 2), keepdims=True)).reshape(-1, 256)
    norms = np.linalg.norm(vectors, axis=1)
    vectors /= np.maximum(norms[:, None], 1)
    rotations = [np.rot90(vectors.reshape(-1, 16, 16), r, axes=(1, 2)
                          ).reshape(-1, 256).T.copy() for r in range(4)]
    rejected = {tuple(p) for p in project["rejected"]}
    found = {}
    for start in range(0, len(keys), 64):
        batch = vectors[start:start+64]
        scores = np.maximum.reduce([batch @ other for other in rotations])
        for idx, values in enumerate(scores, start):
            values[idx] = -1
            for j in np.argsort(-values, kind="stable")[:5]:
                pair = tuple(sorted((keys[idx], keys[j])))
                a, b = (project["images"][k]["site"] for k in pair)
                if values[j] >= .65 and pair not in rejected and not (a and a == b):
                    found[pair] = float(values[j])
    return sorted(found.items(), key=lambda item: (-item[1], item[0]))
