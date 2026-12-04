"""Fingerprints of reviewed source data and constraints on independent evaluation."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from .flight import metadata
from .project import mapped
from .site_graph import candidates, contradictions


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def classes(project):
    return sorted(
        {v for a in project["archives"].values() for k, v in a["mapping"].items() if a["labels"][k] != "tag"}
    )


def signature(project, key, idx):
    row = project["images"][key]
    src = row["sources"][idx]
    return digest(
        dict(
            size=src["size"],
            background=row["background"],
            labels=[(o["class"], o["type"], o["points"]) for o in mapped(project, src)],
        )
    )


class FixedSet(dict):
    def __init__(self, report):
        super().__init__((k, v["site"]) for k, v in report["assignments"].items() if v["split"] == "test")
        self.manifest = report.get("manifest")
        if self.manifest and set(self) - self.manifest["labels"].keys():
            raise ValueError("Incomplete fixed test manifest.")


def manifest(project, assignments, chosen, settings):
    cfg = project.get("profiles", {}).get(project.get("active_profile"))
    known = {k: metadata(project["images"][k]) for k in assignments}
    return dict(
        version=1,
        deployment_profile=cfg,
        observation_digest=digest(known),
        assignment_digest=digest(assignments),
        classes=classes(project),
        labels={k: signature(project, k, chosen[k]) for k in assignments},
        profile=project.get("active_profile"),
        settings=settings,
        profile_digest=digest(project.get("profiles", {}).get(project.get("active_profile"))),
        roles={"val": "development and model selection", "test": "final holdout"},
        mapping_digest=digest({k: v["mapping"] for k, v in project["archives"].items()}),
    )


def diff(a, b):
    old, new = a["assignments"], b["assignments"]
    m, n = a.get("manifest", {}), b.get("manifest", {})
    common = sorted(old.keys() & new.keys())
    return dict(
        added=sorted(new.keys() - old.keys()),
        removed=sorted(old.keys() - new.keys()),
        reassigned=[k for k in common if old[k] != new[k]],
        labels_changed=[k for k in common if m["labels"][k] != n["labels"][k]] if m and n else None,
        settings_changed={
            k: [m.get(k), n.get(k)]
            for k in ("settings", "classes", "mapping_digest", "profile_digest", "observation_digest")
            if m.get(k) != n.get(k)
        },
    )


def leakage(project, report, tick=lambda: None):
    splits = report["assignments"]
    values = defaultdict(set)
    for key, assignment in splits.items():
        row = project["images"][key]
        meta, _ = metadata(row)
        for field, value in (
            ("site", assignment["site"]),
            ("session", meta.get("session")),
            ("video", meta.get("video")),
            ("parent", row.get("parent_sha256", key)),
        ):
            if value:
                values[field, value].add(assignment["split"])
    edges = [
        e
        for e in candidates(project, tick, include_reviewed=True)
        if all(k in splits for k in e["pair"]) and len({splits[k]["split"] for k in e["pair"]}) > 1
    ]
    return dict(
        shared=[
            dict(field=k, value=v, splits=sorted(s)) for (k, v), s in sorted(values.items()) if len(s) > 1
        ],
        candidates=edges,
        conflicts=contradictions(project),
    )


def strata(project, keys, chosen):
    result = Counter()
    for k in keys:
        row = project["images"][k]
        result.update({("class", o["class"]): 1 for o in mapped(project, row["sources"][chosen[k]])})
        meta, _ = metadata(row)
        result.update({(axis, meta[axis]): 1 for axis in ("environment", "lighting", "view") if axis in meta})
    return result
