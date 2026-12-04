"""Bounded candidate retrieval. Only human decisions assign a physical site."""

from collections import defaultdict

import numpy as np

from .flight import metadata


def candidates(project, tick=lambda: None, include_reviewed=False):
    images = project["images"]
    keys = sorted(k for k, r in images.items() if not r["excluded"])
    buckets = defaultdict(list)
    vectors = {}
    colors = {}
    # Seeded random-hyperplane bands on four orientations of cached descriptors.
    planes = np.random.default_rng(2026).normal(size=(32, 256)).astype("f")
    for key in keys:
        tick()
        row = images[key]
        desc = row.get("descriptor")
        if desc:
            grid = np.asarray(desc, dtype="f").reshape(16, 16)
            grid -= grid.mean()
            norm = np.linalg.norm(grid)
            if norm:
                rotated = np.stack([np.rot90(grid, i).ravel() / norm for i in range(4)])
                vectors[key] = rotated
                hashes = np.packbits(rotated @ planes.T >= 0, axis=1)
                for band in range(4):
                    for h in set(hashes[:, band]):
                        buckets["visual", band, int(h)].append(key)
        histogram = next(
            (s["color_signature"] for s in row.get("sources", []) if s.get("color_signature")), None
        )
        if histogram:
            counts = np.asarray(histogram, dtype=float)
            colors[key] = np.sqrt(counts / counts.sum())
            for band in np.argsort(-counts, kind="stable")[:3]:
                if counts[band]:
                    buckets["color", int(band)].append(key)
        meta, _ = metadata(row)
        for field in ("session", "video"):
            if meta.get(field):
                buckets[field, meta[field]].append(key)
        if "latitude" in meta and "longitude" in meta:
            buckets["gps", round(meta["latitude"], 3), round(meta["longitude"], 3)].append(key)
    evidence = defaultdict(set)
    for bucket, members in buckets.items():
        # Adjacent candidates bound the cost of common hashes and long sessions.
        members.sort(
            key=lambda k: (
                images[k].get("sources", [{}])[0].get("capture", {}).get("datetime_original", ""),
                k,
            )
        )
        for i, key in enumerate(members):
            if i % 256 == 0:
                tick()
            for other in members[i + 1 : i + 9]:
                evidence[tuple(sorted((key, other)))].add(bucket[0])
    rejected = {tuple(sorted(p)) for p in project.get("rejected", [])}
    edges = []
    for pair, reasons in evidence.items():
        a, b = pair
        score = float(max(vectors[a] @ vectors[b][0])) if a in vectors and b in vectors else 0.0
        affinity = float(colors[a] @ colors[b]) if a in colors and b in colors else None
        if affinity is None or affinity < 0.92:
            reasons.discard("color")
        if score < 0.65:
            reasons.discard("visual")
        if (
            not reasons
            or not include_reviewed
            and (pair in rejected or images[a]["site"] and images[a]["site"] == images[b]["site"])
        ):
            continue
        edges.append(
            dict(
                pair=list(pair), similarity=min(1.0, score), color_affinity=affinity, evidence=sorted(reasons)
            )
        )
    return sorted(edges, key=lambda e: (-len(e["evidence"]), -e["similarity"], e["pair"]))


def contradictions(project, assignments=None):
    images = project["images"]
    sites = assignments or {}

    def site(k):
        return sites.get(k, images[k]["site"])

    issues = []
    for field, same in (("rejected", False), ("confirmed_pairs", True)):
        for a, b in project.get(field, []):
            if site(a) and site(b) and (site(a) == site(b)) != same:
                issues.append(dict(pair=[a, b], decision="same" if same else "different"))
    return issues


def assign(project, keys, site):
    changes = dict.fromkeys(keys, site.strip())
    if not site.strip() or contradictions(project, changes):
        raise ValueError("Assignment conflicts with a reviewed relationship. Remove that decision first.")
    for key, value in changes.items():
        project["images"][key]["site"] = value


def decide(project, pair, same, site=""):
    a, b = sorted(pair)
    if a == b:
        raise ValueError("Choose two different images.")
    rows = project["images"]
    if same:
        assign(project, [a, b], site)
    elif rows[a]["site"] and rows[a]["site"] == rows[b]["site"]:
        raise ValueError("Split the assigned sites before recording different places.")
    edges = project.setdefault("confirmed_pairs" if same else "rejected", [])
    if [a, b] not in edges:
        edges.append([a, b])


def report(project, tick=lambda: None):
    groups = defaultdict(list)
    for key, row in project["images"].items():
        groups[row["site"] or "Unknown"].append(key)
    return dict(
        groups=dict(groups),
        candidates=candidates(project, tick),
        contradictions=contradictions(project),
        confirmed=project.get("confirmed_pairs", []),
        different=project.get("rejected", []),
        reviewed_geometry=project.get("review_evidence", {}),
    )
