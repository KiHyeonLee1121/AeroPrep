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
    return dict(verified_members=len(entries), algorithm="SHA-256")
