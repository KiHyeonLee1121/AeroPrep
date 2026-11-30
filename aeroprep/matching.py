"""Local corner correspondences for interactive site candidate review."""
from itertools import combinations

import numpy as np


def features(image):
    thumb = image.convert("L")
    thumb.thumbnail((480, 480))
    pixels = np.asarray(thumb, dtype=np.float32)
    if min(pixels.shape) < 21:
        return [], []
    gy, gx = np.gradient(pixels)
    # Structure tensor eigenvalue, aggregated over a 5x5 area.

    def smooth(values):
        padded = np.pad(values, ((2, 2), (2, 2)), mode="edge")
        integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0, dtype=float).cumsum(1)
        return integral[5:, 5:] - integral[:-5, 5:] - integral[5:, :-5] + integral[:-5, :-5]
    a, b, c = smooth(gx*gx), smooth(gx*gy), smooth(gy*gy)
    response = (a+c-np.hypot(a-c, 2*b))/2
    locations = []
    for y in range(8, thumb.height-8, 16):
        for x in range(8, thumb.width-8, 16):
            tile = response[y:min(y+16, thumb.height-8), x:min(x+16, thumb.width-8)]
            dy, dx = np.unravel_index(tile.argmax(), tile.shape)
            if tile[dy, dx] > 500:
                locations.append((tile[dy, dx], x+dx, y+dy))
    descriptors = []
    coords = []
    for _, x, y in sorted(locations, reverse=True)[:180]:
        patch = pixels[y-6:y+7:2, x-6:x+7:2].copy()
        patch -= patch.mean()
        norm = np.linalg.norm(patch)
        if norm > 0:
            descriptors.append(patch.ravel()/norm)
            coords.append(complex(x, y))
    return np.array(coords), np.array(descriptors)


def evidence(first, second):
    p, d = features(first)
    q, e = features(second)
    if min(len(d), len(e)) < 3:
        return 0, 0
    scores = d@e.T
    best = np.argsort(scores, axis=1)[:, -2:]
    matches = [(i, j) for i, (k, j) in enumerate(best) if scores[i, j] > .80 and
               (1-scores[i, j]) < .7*(1-scores[i, k]) and scores[:, j].argmax() == i]
    if len(matches) < 3:
        return len(matches), 0
    left, right = zip(*matches)
    src, dst = p[list(left)], q[list(right)]
    support = 0
    for i, j in combinations(range(min(40, len(src))), 2):
        if abs(src[j]-src[i]) < 12:
            continue
        scale = (dst[j]-dst[i])/(src[j]-src[i])
        if .2 < abs(scale) < 5:
            support = max(support, int((abs((src-src[i])*scale+dst[i]-dst) < 4).sum()))
    return len(matches), support
