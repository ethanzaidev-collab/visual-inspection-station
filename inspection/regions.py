"""Turns the segmenter's probability maps into findings with a place, a score and a size in millimetres."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from inspection.spec import PART, Part

CLASSES = ("scratch", "edge_chip", "stain")  # holes are measured, not learned: see locate.py
JOIN = 2  # map cells; pieces of a scratch closer than twice this belong together
FLOOR = 0.10  # below this probability a pixel belongs to nothing


@dataclass
class Region:
    kind: str
    score: float  # mean of the region's strongest pixels
    size: float
    unit: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the straightened crop
    from_edge: float = 0.0  # mm between the region and the nearest outer edge of the plate

    def as_dict(self):
        return asdict(self)


def _extent_mm(ys, xs, weight, step):
    """Length of a thin region along its main direction, bends included."""
    if len(xs) < 3:
        return step * len(xs)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= np.average(pts, axis=0, weights=weight)
    _, vec = np.linalg.eigh(np.cov(pts.T, aweights=weight) + 1e-9 * np.eye(2))
    u, v = pts @ vec[:, 1], pts @ vec[:, 0]
    # Walk along the main direction in 2 mm steps and add up the pieces of the centre line.
    n = max(2, int(np.ptp(u) * step / 2.0) + 1)
    bins = np.clip(((u - u.min()) / max(np.ptp(u), 1e-9) * n).astype(int), 0, n - 1)
    total = np.bincount(bins, weight, n)
    ok = total > 0
    mid_v = np.bincount(bins, weight * v, n)[ok] / total[ok]
    mid_u = np.bincount(bins, weight * u, n)[ok] / total[ok]
    inner = np.hypot(np.diff(mid_u), np.diff(mid_v)).sum()
    ends = (mid_u[0] - u.min()) + (u.max() - mid_u[-1])
    return float((inner + ends + 1) * step)


def _inward_mm(ys, xs, part):
    """How far in from the nearest nominal edge each map cell lies."""
    w, h = part.crop_px
    x = np.abs((xs + 0.5) * 2 - w / 2) / part.px_per_mm
    y = np.abs((ys + 0.5) * 2 - h / 2) / part.px_per_mm
    return np.minimum(part.width / 2 - x, part.height / 2 - y)


def find_regions(maps: np.ndarray, part: Part = PART) -> list[Region]:
    step = 2.0 / part.px_per_mm  # one map cell, in mm
    out = []
    for plane, kind in zip(maps, CLASSES, strict=True):
        on = plane > FLOOR
        if kind == "scratch":
            # A long scratch seen in two short pieces must not be taken for two allowed ones.
            labels, n = ndimage.label(ndimage.binary_dilation(on, np.ones((3, 3)), iterations=JOIN), structure=np.ones((3, 3)))
            labels = labels * on
        else:
            labels, n = ndimage.label(on, structure=np.ones((3, 3)))
        for i, where in enumerate(ndimage.find_objects(labels), 1):
            inside = labels[where] == i
            p = plane[where][inside]
            if len(p) < 2:
                continue
            strongest = np.sort(p)[-max(3, len(p) // 4) :]
            ys, xs = np.nonzero(inside)
            ys, xs = ys + where[0].start, xs + where[1].start
            sure = p >= max(0.5 * strongest.mean(), FLOOR)
            inward = _inward_mm(ys[sure], xs[sure], part)
            if kind == "scratch":
                size, unit = _extent_mm(ys[sure], xs[sure], p[sure], step), "mm"
            elif kind == "edge_chip":
                size, unit = float(inward.max()) + step / 2, "mm"
            else:
                size, unit = float(sure.sum()) * step**2, "mm2"
            box = (int(xs.min()) * 2, int(ys.min()) * 2, int(xs.max()) * 2 + 2, int(ys.max()) * 2 + 2)
            out.append(
                Region(
                    kind, float(strongest.mean()), round(size, 2), unit, box, round(max(0.0, float(inward.min()) - step / 2), 2)
                )
            )
    return out
