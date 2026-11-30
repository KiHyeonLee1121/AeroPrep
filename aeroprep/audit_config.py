import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree


DEFAULT_MODEL = dict(width=640, height=640, resize="letterbox", allow_upscale=True)
VIEWS = {"oblique", "nadir", "horizontal", "other"}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def profile(path):
    data = json.loads(path.read_text(encoding="utf-8")) if path else {"version": 1}
    if not isinstance(data, dict) or data.get("version") != 1 or set(data)-{"version", "model_input", "coverage_goals"}:
        raise ValueError("Expected a version 1 profile with model_input and/or coverage_goals")
    model = data.get("model_input", DEFAULT_MODEL)
    if (not isinstance(model, dict) or set(model) != set(DEFAULT_MODEL) or model["resize"] != "letterbox"
            or type(model["allow_upscale"]) is not bool or any(type(model[k]) is not int or
                                                               not 1 <= model[k] <= 8192 for k in ("width", "height"))):
        raise ValueError("Invalid letterbox model_input (dimensions must be 1..8192 px)")
    goals = data.get("coverage_goals", [])
    if not isinstance(goals, list):
        raise ValueError("Expected a list of coverage_goals")
    for g in goals:
        required = {"class_name", "min_unique_images", "min_confirmed_sites"}
        optional = {"view", "object_short_side_px", "focus", "exposure", "min_surface_distance_m"}
        if not isinstance(g, dict) or not required <= g.keys() or g.keys()-required-optional:
            raise ValueError("Invalid coverage goal fields")
        if not isinstance(g["class_name"], str) or not g["class_name"].strip() or any(
                type(g[k]) is not int or g[k] < 0 for k in required-{"class_name"}):
            raise ValueError("Invalid class or target count")
        if "object_short_side_px" in g:
            bound = g["object_short_side_px"]
            if not isinstance(bound, dict) or set(bound) != {"lt"} or not number(bound["lt"]) or bound["lt"] <= 0:
                raise ValueError("Expected positive object_short_side_px.lt")
        for key, allowed in (("view", VIEWS), ("focus", {"possible_blur", "no_flag"}),
                             ("exposure", {"clipping", "no_flag"})):
            if key in g and (not isinstance(g[key], str) or g[key] not in allowed):
                raise ValueError(f"Unknown {key} category")
        if "min_surface_distance_m" in g and (not number(g["min_surface_distance_m"]) or g["min_surface_distance_m"] < 0):
            raise ValueError("Invalid surface distance")
    return dict(version=1, model_input=model, input_assumed="model_input" not in data, coverage_goals=goals)


def sidecar(path, archives):
    result = {}
    if not path:
        return result
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = {"archive", "path", "site_id", "session", "view", "review", "surface_distance_m"}
        if not {"archive", "path"} <= set(reader.fieldnames or []) or set(reader.fieldnames)-columns:
            raise ValueError("Unexpected metadata columns; archive and path are required")
        for row in reader:
            key = str(Path(row.pop("archive")).resolve()), row.pop("path")
            if key[0] not in archives or not key[1] or key in result or None in row:
                raise ValueError(f"Unmatched or duplicate CSV key: {key}")
            values = {k: v.strip() for k, v in row.items() if v and v.strip()}
            if "view" in values and values["view"] not in VIEWS:
                raise ValueError("Unknown CSV view")
            if values.get("review") not in {None, "verified_background", "reviewed"}:
                raise ValueError("Unknown CSV review state")
            if "surface_distance_m" in values:
                distance = float(values["surface_distance_m"])
                if not math.isfinite(distance) or distance < 0:
                    raise ValueError("Invalid CSV surface_distance_m")
                values["surface_distance_m"] = distance
            result[key] = values
    return result


def capture(image):
    exif = image.getexif()
    values = {name: str(exif[tag]) for tag, name in (
        (272, "camera_model"), (306, "timestamp")) if tag in exif}
    xml = image.info.get("xmp") or exif.get(700)
    if xml:
        wanted = {"GimbalPitchDegree", "FlightPitchDegree", "GimbalRollDegree", "FlightRollDegree",
                  "RelativeAltitude", "AbsoluteAltitude"}
        try:
            root = ElementTree.fromstring(xml)
            for node in root.iter():
                for name, value in [*node.attrib.items(), (node.tag, node.text)]:
                    name = name.rsplit("}", 1)[-1]
                    if name in wanted and value:
                        val = float(value)
                        if math.isfinite(val):
                            values[name] = val
        except (ElementTree.ParseError, ValueError, TypeError):
            values["xmp_issue"] = "unreadable"
    return values
