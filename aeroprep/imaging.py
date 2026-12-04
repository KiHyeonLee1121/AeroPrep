"""Measurements on the same pixel grid used for annotations."""
import math

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .backup import _shape_warning


def coordinate_image(image, manifest):
    orientation = image.getexif().get(274, 1)
    declared = tuple(manifest)
    if orientation == 1:
        return image.convert("RGB"), declared in {(None, None), image.size}
    upright = ImageOps.exif_transpose(image)
    if image.size != upright.size:
        if declared == image.size:
            return image.convert("RGB"), True
        if declared == upright.size:
            return upright.convert("RGB"), True
    return upright.convert("RGB"), False


def quality(image, limit=512):
    sample = image.convert("L")
    sample.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    gray = np.asarray(sample, dtype=float)
    clean = np.asarray(sample.filter(ImageFilter.MedianFilter(3)), dtype=float)
    noise = float(np.mean(np.abs(gray - clean)))
    low, high = np.percentile(gray, [2, 98])
    output = dict(sample_px=list(sample.size), dark_fraction=float((gray <= 3).mean()),
                  bright_fraction=float((gray >= 252).mean()), range_p02_p98=float(high-low),
                  median_residual=noise)
    tiles = []
    total = 0
    for y in range(0, sample.height, 32):
        for x in range(0, sample.width, 32):
            tile = clean[y:y+32, x:x+32]
            if min(tile.shape) < 8:
                continue
            total += 1
            if np.ptp(tile) < 20:
                continue
            gx = tile[:-2, 2:] + 2*tile[1:-1, 2:] + tile[2:, 2:] - (
                tile[:-2, :-2] + 2*tile[1:-1, :-2] + tile[2:, :-2])
            gy = tile[2:, :-2] + 2*tile[2:, 1:-1] + tile[2:, 2:] - (
                tile[:-2, :-2] + 2*tile[:-2, 1:-1] + tile[:-2, 2:])
            lap = (tile[:-2, 1:-1] + tile[2:, 1:-1] + tile[1:-1, :-2]
                   + tile[1:-1, 2:] - 4*tile[1:-1, 1:-1])
            tiles.append((np.mean((gx*gx + gy*gy)/64), np.var(lap)))
    output.update(tiles=total, textured=len(tiles), tenengrad=None, laplacian_variance=None,
                  focus="insufficient_evidence")
    if tiles:
        energy, lap = map(float, np.median(tiles, axis=0))
        output.update(tenengrad=energy, laplacian_variance=lap)
        if noise <= 12 and min(sample.size) >= 16:
            output["focus"] = "possible_blur" if energy < 25 and lap < 12 else "no_flag"
    return output


def intersects(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(a[axis], b[axis]):
            return False
    return cross(a, b, c)*cross(a, b, d) <= 0 and cross(c, d, a)*cross(c, d, b) <= 0


def geometry(a, size, declared):
    kind = a["type"]
    if kind not in {"polygon", "rectangle"} or a.get("rotation", 0):
        return [], "unsupported_geometry"
    if declared not in {kind, "any", None}:
        return [], "label_type_mismatch"
    warning = _shape_warning(a)
    if warning:
        return [], "invalid_coordinates"
    pts = list(zip(a["points"][::2], a["points"][1::2]))
    if any(not (0 <= x <= size[0] and 0 <= y <= size[1]) for x, y in pts):
        return [], "outside_image"
    if kind == "rectangle":
        (x, y), (u, v) = pts
        if x >= u or y >= v:
            return [], "inverted_or_empty_rectangle"
        pts = [(x, y), (u, y), (u, v), (x, v)]
    if pts[-1] == pts[0]:
        pts.pop()
    if len(set(pts)) < 3:
        return [], "zero_area"
    edges = list(zip(pts, pts[1:]+pts[:1]))
    for i, (a, b) in enumerate(edges):
        for j in range(i+2, len(edges)):
            if (i or j != len(edges)-1) and intersects(a, b, *edges[j]):
                return [], "self_intersection"
    if not area(pts):
        return [], "zero_area"
    return pts, None


def area(points):
    return abs(sum(x*v-y*u for (x, y), (u, v) in zip(points, points[1:]+points[:1])))/2


def raster(points, size):
    """Even-odd fill sampled at pixel centers, including thin masks with zero pixels."""
    w, h = size
    mask = np.zeros((h, w), dtype=bool)
    edges = list(zip(points, points[1:]+points[:1]))
    for row in range(max(0, math.floor(min(y for x, y in points))), min(h, math.ceil(max(y for x, y in points)))):
        y = row + .5
        cuts = sorted(x+(y-a)*(u-x)/(b-a) for (x, a), (u, b) in edges if min(a, b) <= y < max(a, b))
        for lo, hi in zip(cuts[::2], cuts[1::2]):
            mask[row, max(0, math.ceil(lo-.5)):max(0, math.ceil(hi-.5))] = True
    return mask


def transform(size, model):
    w, h = size
    tw, th = model["width"], model["height"]
    scale = min(tw/w, th/h)
    if not model["allow_upscale"]:
        scale = min(scale, 1)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    return rw/w, rh/h, (tw-rw)//2, (th-rh)//2


def measure(points, image, model, polygon):
    xs, ys = zip(*points)
    box = min(xs), min(ys), max(xs), max(ys)
    x, y, u, v = box
    sx, sy, dx, dy = transform(image.size, model)
    w, h = (u-x)*sx, (v-y)*sy
    pad = max(4, min(u-x, v-y)*.25)
    roi = (max(0, int(x-pad)), max(0, int(y-pad)), min(image.width,
           math.ceil(u+pad)), min(image.height, math.ceil(v+pad)))
    result = dict(points=points, box=box, roi=roi, native_wh=[u-x, v-y], input_wh=[w, h],
                  short_px=min(w, h), quality=quality(image.crop(roi)))
    if polygon:
        scaled = [(px*sx+dx, py*sy+dy) for px, py in points]
        # Translate by whole pixels to preserve sampling while allocating only the object's bounds.
        left, top = math.floor(min(px for px, py in scaled)), math.floor(min(py for px, py in scaled))
        extent = math.ceil(max(px for px, py in scaled))-left, math.ceil(max(py for px, py in scaled))-top
        result.update(area_px2=area(points), input_area_px2=area(points)*sx*sy,
                      mask_pixels=int(raster([(px-left, py-top) for px, py in scaled], extent).sum()))
    return result


def color_signature(image):
    """Compact normalized RGB histogram on a thumbnail; independent of rotation."""
    sample = image.resize((min(96,image.width), min(96,image.height)), Image.Resampling.BOX)
    pixels = np.asarray(sample.convert("RGB"),dtype=np.uint8)//64
    bins = pixels[:,:,0]*16 + pixels[:,:,1]*4 + pixels[:,:,2]
    counts = np.bincount(bins.ravel(), minlength=64)
    # A nearly single-color frame has little discriminating appearance evidence.
    if counts.max()/counts.sum() > .95:
        return None
    return np.round(255*counts/counts.sum()).astype(int).tolist()
