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
    if isinstance(data, dict) and data.get("version") == 2:
        from .deployment import validate
        validate(data)
        data = dict(version=1, model_input=data["model_input"], coverage_goals=data["coverage_goals"])
    return validate_audit_profile(data)


def validate_audit_profile(data):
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
        optional = {"view", "object_short_side_px", "focus", "exposure", "min_surface_distance_m", "min_sessions", "max_surface_distance_m",
                    "incidence_deg", "lighting", "environment", "background_type", "session", "site_id"}
        if not isinstance(g, dict) or not required <= g.keys() or g.keys()-required-optional:
            raise ValueError("Invalid coverage goal fields")
        if not isinstance(g["class_name"], str) or not g["class_name"].strip() or any(
                type(g[k]) is not int or g[k] < 0 for k in required-{"class_name"}):
            raise ValueError("Invalid class or target count")
        if "min_sessions" in g and (type(g["min_sessions"]) is not int or g["min_sessions"] < 0):
            raise ValueError("Invalid session target")
        for key in ("lighting", "environment", "background_type", "session", "site_id"):
            if key in g and (not isinstance(g[key], str) or not g[key].strip()):
                raise ValueError(f"Invalid {key}")
        if "incidence_deg" in g:
            angle = g["incidence_deg"]
            if not isinstance(angle, list) or len(angle) != 2 or not all(map(number, angle)) or not 0 <= angle[0] <= angle[1] <= 90:
                raise ValueError("Invalid incidence angle range")
        if "max_surface_distance_m" in g and (not number(g["max_surface_distance_m"]) or
                not 0 <= g.get("min_surface_distance_m", 0) <= g["max_surface_distance_m"]):
            raise ValueError("Invalid distance range")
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
        from .flight import FIELDS, validated
        columns = {"archive", "path", "review"} | FIELDS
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
            result[key] = {k:validated(k,v) if k in FIELDS else v for k,v in values.items()}
    return result


def capture(image):
    exif = image.getexif()
    values = {name: str(exif[tag]) for tag, name in (
        (272, "camera_model"), (306, "timestamp")) if tag in exif}
    details = exif.get_ifd(34665) if 34665 in exif else {}
    stamp = details.get(36867, exif.get(36867))
    if stamp:
        from datetime import datetime
        values["datetime_original"] = str(stamp)
        subseconds = str(details.get(37521,exif.get(37521,""))).strip()
        digits = subseconds[:9] if subseconds.isascii() and subseconds.isdigit() else ""
        values["subsecond_s"] = float("0."+digits) if digits else 0.
        values["timestamp_resolution_s"] = 10.**-len(digits)
        offset = details.get(36881, exif.get(36881))
        if offset:
            try:
                values["capture_epoch_s"] = datetime.strptime(str(stamp)+str(offset), "%Y:%m:%d %H:%M:%S%z").timestamp()+values["subsecond_s"]
            except ValueError:
                pass
    gps = exif.get_ifd(34853) if 34853 in exif else {}
    for tag, field, negative in ((2, "latitude", "S"), (4, "longitude", "W")):
        if tag in gps and gps.get(tag-1) in (("N", "S") if tag == 2 else ("E", "W")):
            try:
                d,m,s = map(float, gps[tag])
                value = (d+m/60+s/3600)*(-1 if gps[tag-1]==negative else 1)
                if math.isfinite(value):
                    values[field] = value
            except (TypeError, ValueError, ZeroDivisionError):
                pass
    xml = image.info.get("xmp") or exif.get(700)
    if xml:
        wanted = {"GimbalPitchDegree", "GimbalYawDegree", "FlightPitchDegree", "GimbalRollDegree", "FlightRollDegree",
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
    for key, name in (("GimbalPitchDegree","camera_pitch_deg"),("GimbalYawDegree","camera_yaw_deg")):
        if key in values:
            values[name] = values[key]
    return values
