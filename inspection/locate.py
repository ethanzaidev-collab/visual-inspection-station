"""Finds the plate in the frame, straightens it, and measures its holes.

Plain geometry, no learning: edges are located to a fraction of a pixel along lines that cross them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage

from inspection.spec import PART, Part


class PartNotFound(Exception):
    """No plate of about the right size and shape is in the picture."""


@dataclass
class Pose:
    cx: float  # plate centre in the frame, pixels
    cy: float
    angle: float  # radians
    width_mm: float
    height_mm: float

    def to_frame(self, x_mm, y_mm, px):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return self.cx + px * (c * x_mm - s * y_mm), self.cy + px * (s * x_mm + c * y_mm)


@dataclass
class HoleMeasurement:
    name: str
    present: bool
    diameter_mm: float | None = None
    nominal_mm: float = 0.0
    offset_mm: float | None = None
    fit_error_mm: float | None = None

    @property
    def deviation_mm(self):
        return None if self.diameter_mm is None else self.diameter_mm - self.nominal_mm


@dataclass
class Located:
    pose: Pose
    crop: np.ndarray
    holes: list[HoleMeasurement] = field(default_factory=list)


def _otsu(gray):
    if np.ptp(gray) < 0.02:
        raise PartNotFound("the picture is a single flat shade")
    hist, edges = np.histogram(gray, bins=128)
    mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mid)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - (m0[-1] - m0) / w1) ** 2
    return float(mid[int(np.nanargmax(between))])


def _first_crossing(profiles, steps):
    """Where each profile first rises through the halfway level between its two ends (nan if never)."""
    n = max(3, len(steps) // 6)
    low, high = np.median(profiles[:, :n], 1), np.median(profiles[:, -n:], 1)
    level = (low + high) / 2
    above = profiles >= level[:, None]
    i = np.argmax(above, 1)
    ok = above.any(1) & (i > 0) & (high - low > 0.25 * np.median(high))
    j = np.maximum(i, 1)
    row = np.arange(len(profiles))
    a, b = profiles[row, j - 1], profiles[row, j]
    pos = steps[j - 1] + (level - a) / np.where(b == a, 1, b - a) * (steps[1] - steps[0])
    return np.where(ok, pos, np.nan)


def _robust_line(s, r):
    """Fits r = a + b*s, ignoring points that disagree with the rest (chips, stains on the edge)."""
    keep = np.isfinite(r)
    if keep.sum() < 12:
        return None
    # Start from the median of pairwise slopes, which up to about 29% bad points cannot move.
    si, ri = s[keep], r[keep]
    i, j = np.triu_indices(len(si), max(1, len(si) // 4))
    b = np.median((ri[j] - ri[i]) / (si[j] - si[i]))
    a = np.median(ri - b * si)
    for _ in range(3):
        res = np.abs(r - a - b * s)
        good = keep & (res < max(0.5, 3 * np.nanmedian(res[keep])))
        if good.sum() < 12:
            return None
        b, a = np.polyfit(s[good], r[good], 1)
    return a, b


def _initial_pose(gray, part):
    level = _otsu(gray)
    labels, n = ndimage.label(gray > level)
    if n == 0:
        raise PartNotFound("nothing brighter than the belt")
    biggest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    mask = ndimage.binary_fill_holes(labels == biggest)
    area = mask.sum() / part.px_per_mm**2
    nominal = part.width * part.height
    if not 0.8 * nominal < area < 1.2 * nominal:
        raise PartNotFound(f"the bright region covers {area:.0f} mm2, the plate should cover about {nominal:.0f}")
    y, x = np.nonzero(mask)
    cx, cy = x.mean(), y.mean()
    cov = np.cov(np.stack([x - cx, y - cy]))
    angle = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    return cx, cy, float(angle)


def find_pose(gray: np.ndarray, part: Part = PART) -> Pose:
    px = part.px_per_mm
    cx, cy, angle = _initial_pose(gray, part)
    smooth = ndimage.gaussian_filter(gray, 0.6)
    hw, hh = part.width / 2, part.height / 2
    steps = np.arange(-2.6, 2.6, 0.1)  # mm, from outside the plate to inside
    width = height = None
    for _ in range(3):
        pose = Pose(cx, cy, angle, 0, 0)
        fits = {}
        for side, (ux, uy, half, reach) in {
            "top": (0, -1, hh, hw), "bottom": (0, 1, hh, hw), "left": (-1, 0, hw, hh), "right": (1, 0, hw, hh),
        }.items():  # fmt: skip
            s = np.linspace(-(reach - part.corner_radius - 1), reach - part.corner_radius - 1, 90)
            along, across = np.meshgrid(s, half - steps, indexing="ij")
            xm, ym = (along, across * uy) if ux == 0 else (across * ux, along)
            fx, fy = pose.to_frame(xm, ym, px)
            prof = ndimage.map_coordinates(smooth, [fy, fx], order=1, mode="nearest")
            fits[side] = _robust_line(s, half - _first_crossing(prof, steps))
        if any(f is None for f in fits.values()):
            raise PartNotFound("one side of the plate could not be located")
        (at, bt), (ab, bb), (al, bl), (ar, br) = (fits[k] for k in ("top", "bottom", "left", "right"))
        # Each fit gives the distance of a side from the current centre and how it tilts along the side.
        w2, h2 = hw**2, hh**2
        turn = (w2 * (bb - bt) / 2 + h2 * (bl - br) / 2) / (w2 + h2)
        dx, dy = (ar - al) / 2, (ab - at) / 2
        c, sn = np.cos(angle), np.sin(angle)
        cx, cy = cx + px * (c * dx - sn * dy), cy + px * (sn * dx + c * dy)
        angle += float(np.arctan(turn))
        width, height = al + ar, at + ab
    if abs(width - part.width) > 2.5 or abs(height - part.height) > 2.5:
        raise PartNotFound(f"the plate measures {width:.1f} x {height:.1f} mm, not {part.width:.0f} x {part.height:.0f}")
    return Pose(float(cx), float(cy), float(angle), float(width), float(height))


def _fit_circle(x, y):
    keep = np.isfinite(x)
    for _ in range(4):
        if keep.sum() < 20:
            return None
        a = np.stack([2 * x[keep], 2 * y[keep], np.ones(keep.sum())], 1)
        (cx, cy, k), *_ = np.linalg.lstsq(a, x[keep] ** 2 + y[keep] ** 2, rcond=None)
        r = np.sqrt(max(k + cx**2 + cy**2, 0))
        err = np.abs(np.hypot(x - cx, y - cy) - r)
        spread = np.nanmedian(err[keep])
        keep = np.isfinite(x) & (err < max(0.06, 3 * spread))
    return cx, cy, r, spread


def measure_holes(gray: np.ndarray, pose: Pose, part: Part = PART, bias_mm: float = 0.0) -> list[HoleMeasurement]:
    px = part.px_per_mm
    smooth = ndimage.gaussian_filter(gray, 0.4)
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    out = []
    for name, h in part.holes.items():
        nominal_r = h.diameter / 2
        steps = np.arange(max(0.2, nominal_r - 2.2), nominal_r + 2.0, 0.05)
        rr, tt = np.meshgrid(steps, theta)
        fx, fy = pose.to_frame(h.x + rr * np.cos(tt), h.y + rr * np.sin(tt), px)
        prof = ndimage.map_coordinates(smooth, [fy, fx], order=1, mode="nearest")
        inner, outer = np.median(prof[:, :6]), np.median(prof[:, -8:])
        m = HoleMeasurement(name, present=bool(inner < 0.6 * outer), nominal_mm=h.diameter)
        if m.present:
            r = _first_crossing(prof, steps)
            fit = _fit_circle(r * np.cos(theta), r * np.sin(theta))
            if fit is not None:
                cx, cy, radius, err = fit
                m.diameter_mm = float(2 * radius - bias_mm)
                m.offset_mm = float(np.hypot(cx, cy))
                m.fit_error_mm = float(err)
        out.append(m)
    return out


def straighten(image: np.ndarray, pose: Pose, part: Part = PART) -> np.ndarray:
    """The plate alone, level and centred, at the size the models expect."""
    w, h = part.crop_px
    c, s = np.cos(pose.angle), np.sin(pose.angle)
    # PIL maps output pixel centres to input pixel centres, hence the half pixels.
    ox, oy = w / 2, h / 2
    coef = (c, -s, pose.cx + 0.5 - c * ox + s * oy, s, c, pose.cy + 0.5 - s * ox - c * oy)
    return np.asarray(Image.fromarray(image).transform((w, h), Image.Transform.AFFINE, coef, Image.Resampling.BICUBIC))


def locate(image: np.ndarray, part: Part = PART, bias_mm: float = 0.0) -> Located:
    gray = image.astype(np.float32).mean(2) / 255.0
    pose = find_pose(gray, part)
    return Located(pose, straighten(image, pose, part), measure_holes(gray, pose, part, bias_mm))
