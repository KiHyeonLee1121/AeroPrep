"""Coverage, acquisition priorities and budgeted representative selection."""

from collections import Counter
from heapq import heappush, heappop
import math

from . import coverage, deployment, site_graph


def observations(project, cfg, tick):
    deployment.validate(cfg)
    rows = coverage.project_rows(project, cfg, tick)
    neighbors = {}
    for r in rows:
        source = project["images"][r["id"]]
        grid = source.get("descriptor") or []
        if len(set(grid)) > 1 or any(v.get("color_signature") for v in source["sources"]):
            neighbors[r["id"]] = 0
    for edge in site_graph.candidates(project, tick, include_reviewed=True):
        if {"color", "visual"}.intersection(edge["evidence"]):
            for key in edge["pair"]:
                neighbors[key] += 1
    return rows, neighbors


def analyze(project, cfg, axes=("class", "input_size"), tick=lambda: None):
    rows, neighbors = observations(project, cfg, tick)
    stats = coverage.aggregate(rows, cfg["coverage_goals"], "included reviewed project")
    projections = deployment.project_geometry(cfg)
    observed = {}
    for row in rows:
        for obj in row["objects"]:
            observed.setdefault(obj["class"], []).append(obj["short_px"])
    for item in projections:
        sizes = observed.get(item["class_name"], [])
        item["observed_instances"] = len(sizes)
        item["observed_short_px_range"] = [min(sizes), max(sizes)] if sizes else None
        expected = item["input_wh"]
        item["observed_at_or_below_projected_short_px"] = (
            sum(v <= min(expected) for v in sizes) if expected else None
        )
    meta_by_key = {row["id"]: row["meta"] for row in rows}
    operating_match = {}
    for field in ("view", "lighting", "environment"):
        if cfg[field]:
            states = Counter(
                "unknown"
                if r["meta"].get(field) is None
                else "match"
                if r["meta"][field] == cfg[field]
                else "outside"
                for r in rows
            )
            operating_match[field] = dict(target=cfg[field], counts=dict(states))
    for field, limits in (("incidence_deg", cfg["incidence_deg"]), ("surface_distance_m", cfg["distance_m"])):
        states = Counter(
            "unknown"
            if r["meta"].get(field) is None
            else "match"
            if limits[0] <= r["meta"][field] <= limits[1]
            else "outside"
            for r in rows
        )
        operating_match[field] = dict(target=limits, counts=dict(states))
    guide = []
    for result in stats["goals"]:
        g = result["goal"]
        conditions = {
            k: v
            for k, v in g.items()
            if k not in ("min_unique_images", "min_confirmed_sites", "min_sessions")
        }
        metrics = {"images": result, "sites": result["site_interval"], "sessions": result["session_interval"]}
        deficit = {k: [v["minimum_missing"], v["maximum_missing"]] for k, v in metrics.items()}
        if not any(high for low, high in deficit.values()):
            continue
        fractions = [
            v["minimum_missing"] / max(1, n)
            for v, n in zip(
                metrics.values(), (g["min_unique_images"], g["min_confirmed_sites"], g.get("min_sessions", 0))
            )
        ]
        sizes = [
            min(p["input_wh"]) for p in projections if p["class_name"] == g["class_name"] and p["input_wh"]
        ]
        near = max(cfg["distance_m"][0], g.get("min_surface_distance_m", 0))
        far = min(cfg["distance_m"][1], g.get("max_surface_distance_m", math.inf))
        guide.append(
            dict(
                class_name=g["class_name"],
                conditions=conditions,
                missing=deficit,
                priority=max(fractions),
                action="collect" if any(lo for lo, hi in deficit.values()) else "review",
                distance_m=[near, far] if near <= far else None,
                distance_goal_outside_profile=near > far,
                incidence_deg=g.get("incidence_deg", cfg["incidence_deg"]),
                expected_short_px=[min(sizes), max(sizes)] if sizes else None,
                review_images=sorted(
                    {k for ids in result["unknown_images"] for k in ids}
                    | {
                        k
                        for ids in result["known_images"]
                        for k in ids
                        if (result["site_interval"]["maximum_missing"] and not meta_by_key[k].get("site_id"))
                        or (
                            result["session_interval"]["maximum_missing"]
                            and not meta_by_key[k].get("session")
                        )
                    }
                ),
                reason="Lower deficit assumes every compatible unknown qualifies. Priority is the largest guaranteed deficit / target.",
            )
        )
    guide.sort(key=lambda v: -v["priority"])
    return dict(
        profile=cfg,
        axes=list(axes),
        matrix=coverage.matrix(rows, axes, neighbors),
        goals=stats["goals"],
        projections=projections,
        guide=guide,
        observed_images=len(rows),
        operating_match=operating_match,
        limits="Counts use original image hashes. Similarity is bounded candidate evidence. Geometry assumes a centred planar target tilted around its horizontal axis. No detection probability is estimated.",
    )


def subset(project, cfg, budget_images, budget_bytes=None, tick=lambda: None, exclude=()):
    if (
        type(budget_images) is not int
        or budget_images < 1
        or budget_bytes is not None
        and (type(budget_bytes) is not int or budget_bytes < 1)
    ):
        raise ValueError("Supply positive integer budgets.")
    blocked = set(exclude)
    training = dict(project, images={k: v for k, v in project["images"].items() if k not in blocked})
    rows, neighbors = observations(training, cfg, tick)
    rows = [r for r in rows if r["valid"] and (budget_bytes is None or r["bytes"] is not None)]
    features, frequency, weights = {}, Counter(), {}
    by_key = {r["id"]: r for r in rows}
    for r in rows:
        key = r["id"]
        tags = set()
        for obj in r["objects"] or [{}]:
            dims = coverage.dimensions(r, obj, neighbors.get(key))
            tags.update((k, v) for k, v in dims.items() if v != "Unknown" and k != "visual_neighbors")
        relevance = sum(
            bool(cfg.get(k)) and r["meta"].get(k) == cfg[k] for k in ("view", "environment", "lighting")
        )
        weights[key] = (1 + 0.15 * relevance) / (
            1
            + 0.15 * math.log1p(neighbors.get(key, 0))
            + 0.3 * (r["focus"] == "possible_blur")
            + 0.3 * (r["exposure"] == "clipping")
        )
        frequency.update(tags)
        features[key] = tags
    used, spent, selected = Counter(), 0, []

    def gain(key):
        return weights[key] * sum(
            1 / (math.sqrt(frequency[t]) * (1 + used[t])) for t in sorted(features[key])
        )

    heap = []
    initial = {}
    for key in by_key:
        initial[key] = gain(key)
        heappush(heap, (-initial[key], key, 0))
    while heap and len(selected) < budget_images:
        tick()
        negative, key, iteration = heappop(heap)
        size = by_key[key]["bytes"] or 0
        if budget_bytes is not None and spent + size > budget_bytes:
            continue
        if iteration != len(selected):
            heappush(heap, (-gain(key), key, len(selected)))
            continue
        selected.append(
            dict(
                sha256=key,
                marginal_priority=-negative,
                bytes=by_key[key]["bytes"],
                features=sorted(features[key]),
                visual_neighbors=neighbors.get(key),
            )
        )
        spent += size
        used.update(features[key])
    return dict(
        selected=selected,
        initial_priorities=initial,
        known_source_bytes=spent,
        eligible=len(rows),
        budget_images=budget_images,
        budget_bytes=budget_bytes,
        method="Greedy marginal feature coverage with inverse frequency, repetition discount, visual redundancy, deployment relevance and quality penalties. Unresolved labels are ineligible.",
    )
