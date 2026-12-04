"""Training tiles and simulated evaluation variants on CVAT's pixel-edge grid."""

from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .imaging import transform

CONDITIONS = (
    "baseline",
    "object_scale",
    "resolution",
    "motion_blur",
    "defocus",
    "perspective",
    "low_light",
    "overexposure",
    "noise",
    "compression",
)


def windows(size, edge, overlap, engine="native"):
    w, h = size
    tw, th = min(edge, w), min(edge, h)
    if engine == "sahi":
        from sahi.slicing import get_slice_bboxes

        return get_slice_bboxes(
            h,
            w,
            th,
            tw,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            auto_slice_resolution=False,
        )

    def starts(length, cut):
        step = max(1, cut - int(cut * overlap))
        return sorted(set(range(0, length - cut + 1, step)) | {length - cut})

    return [(x, y, x + tw, y + th) for y in starts(h, th) for x in starts(w, tw)]


def recommend(size, objects, model, max_tiles=64, engine="native"):
    if not size or type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("Supply valid image dimensions and tile budget.")
    w, h = size
    largest = max(w, h)
    native_x, native_y, _, _ = transform(size, model)
    boxes = [o["box"] for o in objects]
    original = [min((u - x) * native_x, (v - y) * native_y) for x, y, u, v in boxes]
    options = []
    for edge in sorted(
        {
            largest,
            min(largest, max(model["width"], model["height"])),
            max(1, math.ceil(largest / 2)),
            max(1, math.ceil(largest / 4)),
        },
        reverse=True,
    ):
        for overlap in (0.0,) if edge == largest else (0.15, 0.30):
            tw, th = min(w, edge), min(h, edge)
            grid_bound = (1 + math.ceil((w - tw) / max(1, tw - int(tw * overlap)))) * (
                1 + math.ceil((h - th) / max(1, th - int(th * overlap)))
            )
            if grid_bound > max_tiles:
                continue
            tiles = windows(size, edge, overlap, engine)
            sx, sy, _, _ = transform((tw, th), model)
            after = [min((u - x) * sx, (v - y) * sy) for x, y, u, v in boxes]
            intact = [
                any(l <= x and t <= y and r >= u and b >= v for l, t, r, b in tiles) for x, y, u, v in boxes
            ]
            fragments = sum(
                1
                for l, t, r, b in tiles
                for x, y, u, v in boxes
                if l < u and t < v and r > x and b > y and not (l <= x and t <= y and r >= u and b >= v)
            )
            score = sum(min(1, v / 8) * ok for v, ok in zip(after, intact)) / max(1, len(after))
            score -= 0.02 * math.log2(len(tiles)) + 0.03 * fragments / max(1, len(boxes))
            options.append(
                dict(
                    score=score,
                    edge=edge,
                    overlap=overlap,
                    windows=tiles,
                    short_before=original,
                    short_after_if_intact=after,
                    objects_without_intact_tile=intact.count(False),
                    boundary_intersections=fragments,
                    raw_rgb_bytes=len(tiles) * tw * th * 3,
                    object_count=len(objects),
                    engine=engine,
                )
            )
    return max(options, key=lambda o: o["score"])


def tile_objects(objects, window):
    from shapely.geometry import Polygon, box

    left, top, right, bottom = window
    rect = box(*window)
    labels = []
    for o in objects:
        poly = Polygon(o["points"])
        cut = poly.intersection(rect)
        if cut.area <= 0:
            continue
        pieces = getattr(cut, "geoms", [cut])
        rings = [
            [(x - left, y - top) for x, y in list(p.exterior.coords)[:-1]]
            for p in pieces
            if p.geom_type == "Polygon" and p.area > 0
        ]
        x, y, u, v = cut.bounds
        labels.append(
            dict(
                o,
                points=rings[0],
                rings=rings,
                box=[x - left, y - top, u - left, v - top],
                retained_area_fraction=cut.area / poly.area,
            )
        )
    return labels


def simulate(image, objects, condition, severity, seed):
    if condition not in CONDITIONS or not (0 < severity <= 1 or condition == "baseline" and severity == 0):
        raise ValueError("Invalid stress condition or severity (0,1].")
    w, h = image.size
    matrix = np.eye(3)
    if condition == "object_scale":
        scale = 1 - 0.7 * severity
        matrix = np.array([[scale, 0, w * (1 - scale) / 2], [0, scale, h * (1 - scale) / 2], [0, 0, 1]])
    elif condition == "perspective":
        # Trapezoid narrowing toward the lower edge, entirely inside the canvas.
        k = 0.65 * severity
        matrix = np.array([[1, k * w / (2 * h), 0], [0, 1 + k, 0], [0, k / h, 1]])
    if condition in ("object_scale", "perspective"):
        inv = np.linalg.inv(matrix)
        image = image.transform(
            (w, h),
            Image.Transform.PERSPECTIVE,
            tuple((inv / inv[2, 2]).ravel()[:8]),
            Image.Resampling.BICUBIC,
            fillcolor=(114, 114, 114),
        )
        labels = []
        for obj in objects:
            pts = np.column_stack((obj["points"], np.ones(len(obj["points"])))) @ matrix.T
            pts = pts[:, :2] / pts[:, 2, None]
            labels.append(
                dict(obj, points=pts.tolist(), box=[*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()])
            )
        objects = labels
    elif condition == "resolution":
        factor = 1 - 0.8 * severity
        image = image.resize(
            (max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.BOX
        ).resize((w, h), Image.Resampling.BILINEAR)
    elif condition == "motion_blur":
        radius = max(1, round(8 * severity))
        # Horizontal line-spread function with replicated edges.
        band = np.pad(np.asarray(image), ((0, 0), (radius, radius), (0, 0)), mode="edge")
        cum = np.pad(band.cumsum(axis=1, dtype=np.uint64), ((0, 0), (1, 0), (0, 0)))
        width = 2 * radius + 1
        image = Image.fromarray(((cum[:, width:] - cum[:, :-width]) / width).astype("uint8"))
    elif condition == "defocus":
        image = image.filter(ImageFilter.GaussianBlur(4 * severity))
    elif condition in ("low_light", "overexposure"):
        gain = 1 - 0.85 * severity if condition == "low_light" else 1 + 2 * severity
        image = ImageEnhance.Brightness(image).enhance(gain)
    elif condition == "noise":
        rng = np.random.default_rng(seed)
        pixels = np.asarray(image).astype("float32")
        for start in range(0, h, 128):
            part = pixels[start : start + 128]
            part += rng.normal(0, 30 * severity, part.shape)
        image = Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))
    elif condition == "compression":
        buf = BytesIO()
        image.save(buf, "JPEG", quality=max(2, round(85 - 82 * severity)))
        buf.seek(0)
        with Image.open(buf) as decoded:
            image = decoded.convert("RGB")
    return image, objects, matrix.tolist()


def variants(image, objects, key, split, options):
    mode = options.get("mode")
    if mode == "tiling" and split == "train":
        plan = recommend(
            image.size,
            objects,
            options["model_input"],
            options.get("max_tiles", 64),
            options.get("engine", "native"),
        )
        for i, window in enumerate(plan["windows"]):
            yield (
                f"{key}-t{i}",
                image.crop(window),
                tile_objects(objects, window),
                dict(kind="tile", window=window, overlap=plan["overlap"], edge=plan["edge"]),
            )
    elif mode == "stress":
        levels = options.get("severities", [options.get("severity")])
        if (
            not levels
            or any(type(n) not in (float, int) or not 0 < n <= 1 for n in levels)
            or len(set(levels)) != len(levels)
        ):
            raise ValueError("Choose distinct finite severities in (0,1].")
        seed = (int(key[:16], 16) + options["seed"]) % (2**64)
        for cond in options["conditions"]:
            for severity in [0.0] if cond == "baseline" else sorted(levels):
                group = f"{cond}-{severity}" if cond != "baseline" and len(levels) > 1 else cond
                result, labels, matrix = simulate(image, objects, cond, severity, seed)
                yield (
                    f"{key}-{group}",
                    result,
                    labels,
                    dict(
                        kind="simulation",
                        condition=cond,
                        group=group,
                        severity=severity,
                        seed=seed,
                        homography=matrix,
                    ),
                )
    else:
        yield key, image, objects, dict(kind="original")
