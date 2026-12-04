"""User-defined operating envelope and pinhole estimates for a centred planar target."""

import math
from itertools import product

from .audit_config import DEFAULT_MODEL, VIEWS, number, validate_audit_profile
from .imaging import transform


def template():
    return dict(
        version=2,
        name="Untitled",
        sensor="",
        image_px=[1920, 1080],
        fov_deg=[75, 48],
        model_input=dict(DEFAULT_MODEL),
        distance_m=[2, 5],
        incidence_deg=[0, 45],
        view="oblique",
        environment="",
        lighting="",
        exposure="",
        motion_blur_px=[0, 2],
        objects_m={},
        coverage_goals=[],
    )


def pair(value, low, high, ordered=False):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(number(n) and low <= n <= high for n in value)
        and (not ordered or value[0] <= value[1])
    )


def validate(cfg):
    fields = set(template())
    extra = {"intrinsics_px"}
    if (
        not isinstance(cfg, dict)
        or cfg.get("version") != 2
        or cfg.keys() - fields - extra
        or fields - {"fov_deg"} - cfg.keys()
    ):
        raise ValueError("Invalid deployment profile fields or version.")
    if not all(isinstance(cfg[k], str) for k in ("name", "sensor", "environment", "lighting", "exposure")):
        raise ValueError("Profile descriptions must be text.")
    if not cfg["name"].strip() or cfg["view"] not in VIEWS:
        raise ValueError("Specify a profile name and a valid view.")
    if not pair(cfg["image_px"], 1, 100000) or not all(type(v) is int for v in cfg["image_px"]):
        raise ValueError("Invalid native image dimensions.")
    if ("fov_deg" in cfg) == ("intrinsics_px" in cfg):
        raise ValueError("Supply either FOV or calibrated fx, fy, cx, cy.")
    if "fov_deg" in cfg and not pair(cfg["fov_deg"], 0.01, 179.99):
        raise ValueError("FOV must lie inside (0, 180) degrees.")
    if "intrinsics_px" in cfg:
        intr = cfg["intrinsics_px"]
        if not isinstance(intr, list) or len(intr) != 4 or not all(map(number, intr)) or min(intr[:2]) <= 0:
            raise ValueError("Invalid intrinsics in pixels.")
    for k, lo, hi in (("distance_m", 0.000001, 1e7), ("incidence_deg", 0, 89.99), ("motion_blur_px", 0, 1e5)):
        if not pair(cfg[k], lo, hi, True):
            raise ValueError(f"Invalid ordered range for {k}.")
    if not isinstance(cfg["objects_m"], dict) or any(
        not k.strip() or not pair(v, 1e-9, 1e6) for k, v in cfg["objects_m"].items()
    ):
        raise ValueError("Object dimensions must be positive width and height in metres.")
    validate_audit_profile(
        dict(version=1, model_input=cfg["model_input"], coverage_goals=cfg["coverage_goals"])
    )
    return cfg


def project_geometry(cfg):
    validate(cfg)
    w, h = cfg["image_px"]
    if "intrinsics_px" in cfg:
        fx, fy, cx, cy = cfg["intrinsics_px"]
    else:
        fx, fy = [n / (2 * math.tan(math.radians(f) / 2)) for n, f in zip((w, h), cfg["fov_deg"])]
        cx, cy = w / 2, h / 2
    sx, sy, _, _ = transform((w, h), cfg["model_input"])
    rows = []
    for dist, angle in product(sorted(set(cfg["distance_m"])), sorted(set(cfg["incidence_deg"]))):
        sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        footprint = []
        for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
            v = (y - cy) / fy
            denominator = cos - v * sin
            if denominator <= 0:
                footprint = None
                break
            depth = dist * cos / denominator
            footprint.append([(x - cx) * depth / fx, v * depth / cos])
        for label, (ow, oh) in (cfg["objects_m"] or {"": (0, 0)}).items():
            corners = []
            for x, y in ((-ow, -oh), (ow, -oh), (ow, oh), (-ow, oh)):
                z = dist + y * sin / 2
                if z <= 0:
                    corners = []
                    break
                corners.append([cx + fx * x / (2 * z), cy + fy * y * cos / (2 * z)])
            native = model = None
            if corners and label:
                native = [max(c[i] for c in corners) - min(c[i] for c in corners) for i in range(2)]
                model = [native[0] * sx, native[1] * sy]
            rows.append(
                dict(
                    class_name=label,
                    distance_m=dist,
                    incidence_deg=angle,
                    surface_footprint_m=footprint,
                    projected_corners_px=corners or None,
                    native_wh=native,
                    input_wh=model,
                    short_under_8px=min(model) < 8 if model else None,
                    fully_in_frame=all(0 <= x <= w and 0 <= y <= h for x, y in corners)
                    if label and corners
                    else None,
                )
            )
    return rows
