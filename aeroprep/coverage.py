"""Aggregate verified image conditions without treating missing evidence as absence."""
from collections import Counter, defaultdict
from itertools import combinations, product
import math


from .imaging import raster


def iou(a, b):
    x, y, u, v = a["box"]
    p, q, r, s = b["box"]
    if min(u, r) <= max(x, p) or min(v, s) <= max(y, q):
        return 0.
    if a["points"] == b["points"]:
        return 1.
    left, top = min(x, p), min(y, q)
    w, h = max(u, r)-left, max(v, s)-top
    scale = min(1, 512/max(w, h))
    size = math.ceil(w*scale), math.ceil(h*scale)
    masks = [raster([((x-left)*scale, (y-top)*scale) for x, y in obj["points"]], size)
             for obj in (a, b)]
    union = (masks[0] | masks[1]).sum()
    return float((masks[0] & masks[1]).sum()/union) if union else None


def compare(left, right):
    a, b = [[o for o in row["objects"] if "points" in o] for row in (left, right)]
    candidates = []
    for first, second in product(a, b):
        score = iou(first, second)
        if score is None or score > 0:
            candidates.append((first, second, score))
    differences = []
    used_left, used_right = set(), set()
    ranked = sorted(candidates, key=lambda item: item[2] or 0, reverse=True)
    for first, second, score in ranked:
        if first["id"] in used_left or second["id"] in used_right or score is None:
            continue
        alternatives = [value for f, s, value in ranked if value is not None and
                        f["id"] not in used_left and s["id"] not in used_right and
                        ((f is first) != (s is second))]
        if alternatives and max(alternatives) >= score-.03:
            continue
        used_left.add(first["id"])
        used_right.add(second["id"])
        if score < .85 or first["class"] != second["class"]:
            differences.append(dict(left=first["id"], right=second["id"], iou=score,
                                    reason="class_mismatch" if first["class"] != second["class"] else "boundary_mismatch",
                                    boundary_mismatch=score < .85, classes=sorted({first["class"], second["class"]})))
    for side, objects, index, used in (("left", a, 0, used_left), ("right", b, 1, used_right)):
        for obj in objects:
            if obj["id"] in used:
                continue
            options = [pair for pair in ranked if pair[index] is obj and
                       pair[0]["id"] not in used_left and pair[1]["id"] not in used_right]
            differences.append({side: obj["id"], "reason": "ambiguous" if options else "unmatched",
                                "candidates": [pair[1-index]["id"] for pair in options],
                                "classes": sorted({obj["class"]} | {pair[1-index]["class"] for pair in options})})
    return differences


def interval(k, u, target):
    return dict(known=k, unknown=u, minimum_missing=max(0, target-k-u), maximum_missing=max(0, target-k),
                status="met" if k >= target else "short" if k+u < target else "review_first")


def agreed(rows, key):
    values = {r["meta"][key] for r in rows if key in r["meta"]}
    if any(key in r["meta_conflicts"] for r in rows) or len(values) != 1:
        return None
    return values.pop()


def object_match(row, goal):
    label = goal["class_name"]
    if row["status"] != "decoded" or label not in row["task_labels"] or label in row["uncertain_classes"]:
        return None
    candidates = [o for o in row["objects"] if o["class"] == label]
    if any("short_px" in o and ("object_short_side_px" not in goal or
           o["short_px"] < goal["object_short_side_px"]["lt"]) for o in candidates):
        return True
    if any("short_px" not in o for o in candidates) or row["background"] == "unreviewed":
        return None
    return False


def aggregate(rows, goals, scope):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] != "deleted":
            groups[row["sha256"]].append(row)
    conflicts = []
    disputed = defaultdict(set)
    for digest, records in groups.items():
        usable = [r for r in records if r["status"] == "decoded" and r["coordinates_ok"]]
        for a, b in combinations(usable, 2):
            for diff in compare(a, b):
                disputed[digest].update(diff["classes"])
                conflicts.append(dict(images=[a["id"], b["id"]], **diff))

    metadata_conflicts = []
    for digest, records in groups.items():
        for field in ("view", "site_id", "surface_distance_m", "session"):
            values = {r["meta"][field] for r in records if field in r["meta"]}
            if len(values) > 1:
                metadata_conflicts.append(dict(sha256=digest, field=field, values=sorted(values),
                                               images=[r["id"] for r in records]))
    counts = Counter()
    class_views = Counter()
    sites = set()
    sites_unknown = 0
    for digest, records in groups.items():
        site = agreed(records, "site_id")
        if site:
            sites.add(site)
        else:
            sites_unknown += 1
        labels = {o["class"] for row in records for o in row["objects"] if "short_px" in o}
        for label in labels - disputed[digest]:
            counts[label] += 1
            class_views[(label, agreed(records, "view") or "unknown")] += 1
    distributions = {"class_by_view": {f"{label} | {view}": count
                     for (label, view), count in sorted(class_views.items())}}
    for axis in ("view", "site_id", "session", "focus", "exposure", "background"):
        histogram = Counter()
        for records in groups.values():
            if axis in ("view", "site_id", "session"):
                value = agreed(records, axis)
            else:
                values = {r.get(axis) for r in records}
                value = values.pop() if len(values) == 1 else None
            histogram[value or "unknown"] += 1
        distributions[axis] = dict(sorted(histogram.items()))
    size_hist = Counter()
    for records in groups.values():
        buckets = set()
        for row in records:
            for o in row["objects"]:
                if "short_px" in o and o["class"] not in disputed[row["sha256"]]:
                    v = o["short_px"]
                    bucket = "<8 px" if v < 8 else "8–31 px" if v < 32 else "≥32 px"
                    buckets.add(f"{o['class']} | {bucket}")
        size_hist.update(buckets)
    distributions["input_short_side_unique_images"] = dict(sorted(size_hist.items()))
    results = []
    for goal in goals:
        known, unknown = [], []
        confirmed_sites = set()
        possible_sites = set()
        unidentified = 0
        for digest, records in groups.items():
            matches = [object_match(row, goal) for row in records]
            match = matches[0] if all(m is matches[0] for m in matches) else None
            if goal["class_name"] in disputed[digest]:
                match = None
            checks = [match]
            for axis in ("view", "focus", "exposure"):
                if axis in goal:
                    val = agreed(records, axis) if axis == "view" else records[0].get(axis)
                    checks.append(None if val in (None, "insufficient_evidence") else val == goal[axis])
            if "min_surface_distance_m" in goal:
                distance = agreed(records, "surface_distance_m")
                checks.append(None if distance is None else distance >= goal["min_surface_distance_m"])
            if False in checks:
                continue
            ids = [r["id"] for r in records]
            sure = None not in checks
            (known if sure else unknown).append(ids)
            site = agreed(records, "site_id")
            if site:
                possible_sites.add(site)
                if sure:
                    confirmed_sites.add(site)
            else:
                unidentified += 1
        site_min = goal["min_confirmed_sites"]
        site_status = ("met" if len(confirmed_sites) >= site_min else
                       "review_first" if unidentified or len(possible_sites) >= site_min else "short")
        results.append(dict(scope=scope, goal=goal, **interval(len(known), len(unknown), goal["min_unique_images"]),
                            sites=len(confirmed_sites), site_status=site_status,
                            missing_sites_if_all_known=max(
                                0, site_min-len(possible_sites)) if not unidentified else None,
                            known_images=known, unknown_images=unknown))
    return dict(scope=scope, frames=len(rows), states=dict(Counter(r["status"] for r in rows)),
                unique_files=len(groups), usable_unique_images=sum(any(r["status"] == "decoded" for r in g)
                for g in groups.values()), valid_object_records=sum("points" in o for r in rows for o in r["objects"]),
                sites=len(sites), site_unknown_images=sites_unknown, class_unique_images=dict(sorted(counts.items())),
                distributions=distributions, conflicts=conflicts, metadata_conflicts=metadata_conflicts, goals=results)
