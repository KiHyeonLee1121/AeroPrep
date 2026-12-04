"""Stream hashes as the exporter writes each archive member."""

from hashlib import sha256
import json


class HashWriter:
    def __init__(self, fp):
        self.fp = fp
        self.digest = sha256()

    def write(self, data):
        self.digest.update(data)
        return self.fp.write(data)

    def flush(self):
        self.fp.flush()


def verify(archive, tick=lambda: None, required=True):
    if "integrity.json" not in archive.namelist():
        if required:
            raise ValueError("Legacy archive has no content hashes.")
        return None
    manifest = json.loads(archive.read("integrity.json"))
    entries = manifest["sha256"]
    names = archive.namelist()
    if len(names) != len(set(names)) or set(names) - {"integrity.json"} != set(entries):
        raise ValueError("Dataset archive member inventory changed.")
    for name, expected in entries.items():
        h = sha256()
        with archive.open(name) as fp:
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                tick()
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"Dataset content hash changed: {name}")
    report = json.loads(archive.read("split-report.json"))
    lineage = json.loads(archive.read("provenance.json"))
    image_names = {name for name in entries if name.startswith("images/")}
    sites = {}
    seen = set()
    for row in lineage:
        tick()
        name, key = row["image"], row["sha256_original"]
        parent = report["assignments"].get(key)
        if parent is None or name in seen:
            raise ValueError("Missing parent or duplicate provenance record.")
        split, site = parent["split"], parent["site"]
        if (
            row["site"] != site
            or row["split"] != split
            or not name.startswith(f"images/{split}/")
            or sites.setdefault(site, split) != split
        ):
            raise ValueError("Derived image or site crosses its assigned split.")
        seen.add(name)
    if seen != image_names:
        raise ValueError("Image inventory does not match parent provenance.")
    return dict(verified_members=len(entries), verified_parent_links=len(seen), algorithm="SHA-256")
