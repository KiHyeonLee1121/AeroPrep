"""Read-only observations. Each imported field retains its source, clock and units."""

from bisect import bisect_left
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path

from .audit_config import VIEWS

TEXT = {"site_id", "session", "view", "lighting", "environment", "background_type", "video", "frame_id"}
NUMERIC = {
    "latitude",
    "longitude",
    "altitude_msl_m",
    "altitude_ellipsoid_m",
    "height_agl_m",
    "surface_distance_m",
    "incidence_deg",
    "speed_m_s",
    "camera_pitch_deg",
    "camera_yaw_deg",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "position_sigma_m",
}
FIELDS = TEXT | NUMERIC


def finite(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def validated(field, value):
    if field in TEXT:
        value = str(value).strip()
        if not value or field == "view" and value not in VIEWS:
            raise ValueError(f"Invalid {field}")
        return value
    value = finite(value)
    bounds = {"latitude": (-90, 90), "longitude": (-180, 180), "incidence_deg": (0, 90)}
    low, high = bounds.get(field, (-math.inf, math.inf))
    if field in {"speed_m_s", "surface_distance_m", "position_sigma_m"}:
        low = 0
    if value is None or not low <= value <= high:
        raise ValueError(f"Invalid {field}")
    return value


def csv_records(path):
    with open(path, encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        names = set(reader.fieldnames or ())
        if names - FIELDS - {"time_s", "sha256"} or not names & {"time_s", "sha256"}:
            raise ValueError("CSV needs time_s or sha256 and supported field names.")
        for row in reader:
            values = {k: validated(k, v) for k, v in row.items() if k in FIELDS and v}
            time = finite(row.get("time_s"))
            key = row.get("sha256") or None
            if not values or (not key and time is None) or (row.get("time_s") and time is None):
                raise ValueError(f"Invalid CSV row {reader.line_num}")
            yield time, key, values


def attitudes(q):
    w, x, y, z = map(float, q)
    if not all(map(math.isfinite, q)) or abs(sum(v * v for v in q) - 1) > 0.03:
        return {}
    angles = [
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    ]
    return dict(zip(("roll_deg", "pitch_deg", "yaw_deg"), map(math.degrees, angles)))


def ulog_records(path):
    from pyulog import ULog

    names = ["vehicle_gps_position", "sensor_gps", "vehicle_attitude", "vehicle_local_position"]
    log = ULog(str(path), message_name_filter_list=names)
    gps = next((d for n in names[:2] for d in log.data_list if d.name == n and d.multi_id == 0), None)
    for topic in log.data_list:
        if topic.multi_id or topic.name in names[:2] and topic is not gps:
            continue
        d = topic.data
        for i, stamp in enumerate(d["timestamp"]):

            def at(k, default=None):
                return d[k][i] if k in d else default

            fields = {}
            if topic is gps and at("fix_type", 0) >= 3:
                if "latitude_deg" in d:
                    fields.update(
                        latitude=at("latitude_deg"),
                        longitude=at("longitude_deg"),
                        altitude_msl_m=at("altitude_msl_m"),
                    )
                elif "lat" in d:
                    fields.update(
                        latitude=at("lat") / 1e7, longitude=at("lon") / 1e7, altitude_msl_m=at("alt") / 1000
                    )
                fields["position_sigma_m"] = at("eph")
                if at("vel_ned_valid"):
                    fields["speed_m_s"] = at("vel_m_s")
            elif topic.name == "vehicle_attitude":
                fields = attitudes([at(f"q[{j}]") for j in range(4)])
                fields["frame_id"] = "PX4 FRD to NED"
            elif topic.name == "vehicle_local_position" and at("dist_bottom_valid"):
                fields["height_agl_m"] = at("dist_bottom")
            yield (
                float(stamp) / 1e6,
                None,
                {
                    k: (v if k in TEXT else float(v))
                    for k, v in fields.items()
                    if k in TEXT or finite(v) is not None
                },
            )


def mcap_records(path):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    with open(path, "rb") as fp:
        reader = make_reader(fp, decoder_factories=[DecoderFactory()])
        yield from ros_observations(reader)


def ros_observations(reader):
    for schema, channel, record, msg in reader.iter_decoded_messages():
        kind = schema.name.split("/")[-1]
        fields = {}
        if kind == "NavSatFix" and msg.status.status >= 0:
            fields.update(latitude=msg.latitude, longitude=msg.longitude, altitude_ellipsoid_m=msg.altitude)
        elif kind == "Odometry":
            v = msg.twist.twist.linear
            fields["speed_m_s"] = math.hypot(v.x, v.y, v.z)
            q = msg.pose.pose.orientation
            fields.update(attitudes((q.w, q.x, q.y, q.z)))
        else:
            continue
        fields["frame_id"] = msg.header.frame_id or "unspecified ROS frame"
        yield (
            record.log_time / 1e9,
            None,
            {k: v for k, v in fields.items() if k in TEXT or finite(v) is not None},
        )


def capture_time(source, utc_offset_h):
    capture = source.get("capture", {})
    if "capture_epoch_s" in capture:
        return capture["capture_epoch_s"]
    if utc_offset_h is None or not capture.get("datetime_original"):
        return None
    try:
        dt = datetime.strptime(capture["datetime_original"], "%Y:%m:%d %H:%M:%S")
        return (
            dt.replace(tzinfo=timezone.utc).timestamp() + capture.get("subsecond_s", 0) - 3600 * utc_offset_h
        )
    except ValueError:
        return None


def integrate(project, path, archive, offset_s=0.0, tolerance_s=0.25, utc_offset_h=None, tick=lambda: None):
    """log_time = camera_epoch + offset. Scope each run to the selected source archive."""
    path = Path(path)
    archive = str(Path(archive).resolve())
    if (
        archive not in project["archives"]
        or finite(offset_s) is None
        or finite(tolerance_s) is None
        or tolerance_s < 0
    ):
        raise ValueError("Select an imported archive, finite clock offset and nonnegative tolerance.")
    if utc_offset_h is not None and (finite(utc_offset_h) is None or abs(utc_offset_h) > 14):
        raise ValueError("Invalid camera UTC offset.")
    readers = {".csv": csv_records, ".ulg": ulog_records, ".mcap": mcap_records}
    kind = path.suffix.lower()
    if kind not in readers:
        raise ValueError("Expected CSV, ULog or MCAP.")
    file_hash = sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1048576), b""):
            file_hash.update(chunk)
    by_field = defaultdict(list)
    direct = {}
    for i, (stamp, key, values) in enumerate(readers[kind](path)):
        if i % 256 == 0:
            tick()
        if key:
            if key in direct:
                raise ValueError(f"Duplicate CSV image {key}")
            direct[key] = values
        else:
            for field, value in values.items():
                by_field[field].append((stamp, value))
    series = {}
    for field, records in by_field.items():
        records.sort(key=lambda v: v[0])
        times, values = [], []
        for stamp, value in records:
            if times and times[-1] == stamp:
                if values[-1] != value:
                    values[-1] = None
            else:
                times.append(stamp)
                values.append(value)
        series[field] = times, values
    changes = {}
    found = set()
    for key, row in project["images"].items():
        tick()
        src = next((s for s in row["sources"] if s["archive"] == archive), None)
        if src is None:
            continue
        epoch = capture_time(src, utc_offset_h)
        evidence = {}
        if epoch is not None:
            target = epoch + offset_s
            for field, (times, values) in series.items():
                i = bisect_left(times, target)
                choices = [j for j in (i - 1, i) if 0 <= j < len(times)]
                j = min(choices, key=lambda j: abs(times[j] - target))
                delta = times[j] - target
                ambiguous = any(
                    values[j] != values[k]
                    and math.isclose(abs(delta), abs(times[k] - target), abs_tol=1e-9, rel_tol=0)
                    for k in choices
                    if k != j
                )
                if abs(delta) <= tolerance_s and values[j] is not None and not ambiguous:
                    evidence[field] = dict(
                        value=values[j],
                        delta_s=delta,
                        log_time_s=times[j],
                        camera_time_resolution_s=src.get("capture", {}).get("timestamp_resolution_s"),
                    )
        if key in direct:
            evidence.update({k: dict(value=v, delta_s=None) for k, v in direct[key].items()})
            found.add(key)
        changes[key] = evidence
    if direct.keys() - found:
        raise ValueError("CSV image hash does not belong to the selected archive.")
    source_id = file_hash.hexdigest() + ":" + archive
    matched = sum(bool(v) for v in changes.values())
    for key, fields in changes.items():
        row = project["images"][key]
        records = row.setdefault("flight", {})
        if fields:
            records[source_id] = fields
        else:
            records.pop(source_id, None)
    project.setdefault("flight_logs", {})[source_id] = dict(
        path=str(path),
        sha256=file_hash.hexdigest(),
        archive=archive,
        kind="user_csv" if kind == ".csv" else "logged_observation",
        offset_s=offset_s,
        tolerance_s=tolerance_s,
        camera_utc_offset_h=utc_offset_h,
        matched=matched,
        total=len(changes),
    )
    return project["flight_logs"][source_id]


def metadata(row):
    evidence = defaultdict(set)
    for record in row.get("flight", {}).values():
        for field, item in record.items():
            evidence[field].add(item["value"])
    for src in row.get("sources", []):
        for k, v in src.get("capture", {}).items():
            if k in FIELDS:
                evidence[k].add(v)
    if row.get("site"):
        evidence["site_id"].add(row["site"])
    return (
        {k: next(iter(v)) for k, v in evidence.items() if len(v) == 1},
        sorted(k for k, v in evidence.items() if len(v) > 1),
    )
