"""Renders one photograph of a mounting plate from a seed.

Everything random comes from the generator passed in, so the same seed gives the same picture.
Lengths are in millimetres in the part's own frame (origin at the plate centre) until the very end.
A picture is a small shading model, not a photograph: the README says what that means for the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from inspection.spec import PART

PX = PART.px_per_mm
W, H = PART.frame_px
MASK_CLASSES = ("scratch", "edge_chip", "stain", "missing_hole")

KNOWN_DEFECTS = ("scratch", "edge_chip", "missing_hole", "stain", "hole_size")
UNSEEN_DEFECTS = ("crack", "rust", "swarf", "dent")  # only ever in the sealed test split
# Stand-ins for "something new" while the anomaly check is being developed. Choosing a method or a
# threshold by looking at UNSEEN_DEFECTS would spoil the test, so these three are used instead.
PROXY_DEFECTS = ("paint", "pitting", "scuff")

# Good parts may carry marks up to these sizes; defective ones start at the second number. The gap
# around each acceptance limit is about 10% either way: nobody could label a part inside it reliably.
SCRATCH_OK, SCRATCH_BAD = (1.0, 5.4), (6.6, 38.0)
STAIN_OK, STAIN_BAD = (2.0, 18.0), (22.0, 240.0)
CHIP_BAD = (1.3, 6.0)
HOLE_OK, HOLE_BAD = 0.18, (0.45, 1.6)


@dataclass
class Camera:
    """How the picture is taken. The defaults are the normal station; the drift tests change them."""

    shift_px: tuple[float, float] = (0.0, 0.0)
    rotation_deg: float = 0.0
    light: float = 1.0
    blur: float = 0.0
    noise: float = 0.0


@dataclass
class Render:
    image: np.ndarray  # H x W x 3, uint8
    masks: np.ndarray  # one H x W bool plane per MASK_CLASSES entry
    unseen_mask: np.ndarray
    label: str  # "good" or "defective"
    kind: str  # "good" or the defect that makes the part defective
    truth: dict = field(default_factory=dict)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _noise(rng, shape, sigma):
    n = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="wrap")
    return n / (n.std() + 1e-9)


def _u(rng, lo, hi):
    return float(lo + (hi - lo) * rng.random())


def _log_u(rng, lo, hi):
    return float(np.exp(_u(rng, np.log(lo), np.log(hi))))


def _curve_distance(x, y, pts):
    """Distance from every pixel to a polyline, and how far along it the nearest point lies (0..1)."""
    best = np.full(x.shape, 1e9, np.float32)
    along = np.zeros(x.shape, np.float32)
    seg = np.diff(pts, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    total, run = lens.sum(), 0.0
    for (ax, ay), (dx, dy), ln in zip(pts[:-1], seg, lens, strict=True):
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(ln * ln, 1e-9), 0, 1)
        d = np.hypot(x - ax - t * dx, y - ay - t * dy)
        near = d < best
        best = np.where(near, d, best)
        along = np.where(near, (run + t * ln) / max(total, 1e-9), along)
        run += ln
    return best, along


def _bezier(rng, cx, cy, length, bend=0.12, n=14):
    a = _u(rng, 0, np.pi)
    d = np.array([np.cos(a), np.sin(a)])
    nrm = np.array([-d[1], d[0]])
    p0, p2 = np.array([cx, cy]) - d * length / 2, np.array([cx, cy]) + d * length / 2
    p1 = np.array([cx, cy]) + nrm * length * _u(rng, -bend, bend) * 2
    t = np.linspace(0, 1, n)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t**2 * p2
    ln = np.hypot(*np.diff(pts, axis=0).T).sum()
    return (pts - [cx, cy]) * length / ln + [cx, cy]


def _on_metal(pts, holes, margin):
    """True when every point lies on the plate, clear of its edge and of every hole."""
    hw, hh = PART.width / 2 - margin, PART.height / 2 - margin
    if (np.abs(pts[:, 0]) > hw).any() or (np.abs(pts[:, 1]) > hh).any():
        return False
    return all((np.hypot(pts[:, 0] - h["x"], pts[:, 1] - h["y"]) > h["d"] / 2 + margin).all() for h in holes)


class _Scene:
    def __init__(self, rng, camera):
        self.rng = rng
        self.cam = camera
        # Pose jitter of a part on the belt, plus whatever the camera adds.
        self.tx = _u(rng, -7, 7) + camera.shift_px[0]
        self.ty = _u(rng, -7, 7) + camera.shift_px[1]
        self.rot = np.deg2rad(_u(rng, -2.0, 2.0) + camera.rotation_deg)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        u, v = xx - (W - 1) / 2 - self.tx, yy - (H - 1) / 2 - self.ty
        c, s = np.cos(self.rot), np.sin(self.rot)
        self.x, self.y = (c * u + s * v) / PX, (-s * u + c * v) / PX
        self.holes = [
            {"name": n, "x": h.x, "y": h.y, "d": h.diameter + _u(rng, -HOLE_OK, HOLE_OK), "present": True}
            for n, h in PART.holes.items()
        ]
        self.chip = None
        self.albedo = np.ones((H, W, 3), np.float32)
        self.nx = np.zeros((H, W), np.float32)
        self.ny = np.zeros((H, W), np.float32)
        self.masks = np.zeros((len(MASK_CLASSES), H, W), bool)
        self.unseen = np.zeros((H, W), bool)
        self.overlay = None
        self.truth = {}

    def _spot(self, margin):
        for _ in range(400):
            p = np.array([[_u(self.rng, -PART.width / 2, PART.width / 2), _u(self.rng, -PART.height / 2, PART.height / 2)]])
            if _on_metal(p, self.holes, margin):
                return p[0]
        raise RuntimeError("no free spot on the plate")

    def scratch(self, length, faint):
        rng = self.rng
        for _ in range(4000):
            cx, cy = self._spot(1.0)
            pts = _bezier(rng, cx, cy, length)
            if _on_metal(pts, self.holes, 0.8):
                break
        else:
            raise RuntimeError("scratch does not fit")
        width = _u(rng, 0.14, 0.30)
        d, along = _curve_distance(self.x, self.y, pts)
        taper = _smoothstep(np.minimum(along, 1 - along) * 12 + 0.45)
        line = np.exp(-((d / width) ** 2)) * taper
        contrast = _u(rng, 0.20, 0.34) if faint else _u(rng, 0.24, 0.55)
        sign = 1.0 if rng.random() < 0.45 else -1.0
        self.albedo *= (1 + sign * contrast * line)[..., None]
        self.masks[0] |= d < max(width, 0.45)
        return round(length, 2)

    def stain(self, area):
        rng = self.rng
        r = np.sqrt(area / np.pi)
        for _ in range(200):
            cx, cy = self._spot(min(1.0, r))
            stretch, a = _u(rng, 0.75, 1.3), _u(rng, 0, np.pi)
            dx, dy = self.x - cx, self.y - cy
            p, q = (np.cos(a) * dx + np.sin(a) * dy) * stretch, (-np.sin(a) * dx + np.cos(a) * dy) / stretch
            ang = np.arctan2(q, p)
            edge = 1.0
            for k in range(2, 6):
                edge = edge + _u(rng, 0.02, 0.20) / k * np.cos(k * ang + _u(rng, 0, 2 * np.pi))
            field_ = np.hypot(p, q) / edge
            metal = self.metal_sdf() < 0
            # Scale the outline until the part of it that is on metal has the area asked for.
            inside = np.sort(field_[metal])
            n = int(round(area * PX * PX))
            limit = float(inside[n]) if n < len(inside) else 1e9
            if limit < 1.8 * r:
                break
        soft = _smoothstep((limit - field_) / max(0.10 * limit, 0.35) + 0.5)
        rim = np.exp(-(((field_ - limit * 0.93) / (0.09 * limit + 0.1)) ** 2))
        depth = _u(rng, 0.30, 0.52)
        tint = np.array([0.80, 1.0, 1.32], np.float32) * depth
        self.albedo *= 1 - soft[..., None] * tint * (0.85 + 0.25 * rim[..., None])
        self.masks[2] |= (field_ < limit) & metal
        return round(area, 1)

    def metal_sdf(self):
        hw, hh, r = PART.width / 2, PART.height / 2, PART.corner_radius
        qx, qy = np.abs(self.x) - hw + r, np.abs(self.y) - hh + r
        sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        for h in self.holes:
            if h["present"]:
                sd = np.maximum(sd, h["d"] / 2 - np.hypot(self.x - h["x"], self.y - h["y"]))
        if self.chip is not None:
            sd = np.maximum(sd, -self.chip)
        return sd

    def edge_chip(self, depth):
        rng = self.rng
        hw, hh = PART.width / 2, PART.height / 2
        before = self.metal_sdf()
        r = depth * _u(rng, 0.9, 1.9) + 0.4
        top = rng.random() < 0.5
        side = 1 if rng.random() < 0.5 else -1
        if top:
            cx, cy = _u(rng, -hw + 9, hw - 9), (hh + r - depth) * side
        else:
            cx, cy = (hw + r - depth) * side, _u(rng, -hh + 9, hh - 9)
        ang = np.arctan2(self.y - cy, self.x - cx)
        wobble = sum(_u(rng, 0.0, 0.07) * np.cos(k * ang + _u(rng, 0, 2 * np.pi)) for k in (3, 5, 8, 13))
        chip = np.hypot(self.x - cx, self.y - cy) - r * (1 + wobble)
        # The ragged outline changes how deep the chip goes, so measure the depth that was drawn
        # and move the outline until it is the one asked for.
        inward = (hh - side * self.y) if top else (hw - side * self.x)
        for _ in range(8):
            hit = (chip < 0) & (before < 0)
            drawn = float(inward[hit].max()) if hit.any() else 0.0
            if abs(drawn - depth) < 0.08:
                break
            chip = chip - 0.8 * (depth - drawn)
        self.chip = chip
        self.masks[1] |= (before < 0) & (chip < 0)
        return round(drawn, 2)

    # --- defects no model is shown during training ---

    def crack(self):
        rng = self.rng
        h = self.holes[int(rng.integers(len(self.holes)))]
        length, a = _u(rng, 7, 20), np.arctan2(-h["y"], -h["x"]) + _u(rng, -0.9, 0.9)
        if h["x"] == 0:
            a = _u(rng, 0, 2 * np.pi)
        p = np.array([h["x"] + h["d"] / 2 * np.cos(a), h["y"] + h["d"] / 2 * np.sin(a)])
        pts, heading = [p], a
        for _ in range(int(length / 0.8)):
            heading = a + 0.6 * (heading - a) + _u(rng, -0.75, 0.75)
            pts.append(pts[-1] + 0.8 * np.array([np.cos(heading), np.sin(heading)]))
        paths = [np.array(pts)]
        if rng.random() < 0.6 and len(pts) > 8:
            q, b, branch = pts[len(pts) // 2], a + (0.8 if rng.random() < 0.5 else -0.8), []
            branch.append(q)
            for _ in range(int(_u(rng, 3, 7))):
                branch.append(branch[-1] + 0.7 * np.array([np.cos(b + _u(rng, -0.5, 0.5)), np.sin(b + _u(rng, -0.5, 0.5))]))
            paths.append(np.array(branch))
        width = _u(rng, 0.12, 0.24)
        for path in paths:
            d, along = _curve_distance(self.x, self.y, path)
            w = width * (1.15 - 0.8 * along)
            self.albedo *= (1 - 0.78 * np.exp(-((d / w) ** 2)))[..., None]
            self.unseen |= (d < 0.5) & (self.metal_sdf() < 0)
        return {"length_mm": round(length, 1)}

    def rust(self):
        rng = self.rng
        metal = self.metal_sdf() < 0
        r = _u(rng, 2.2, 6.5)
        for _ in range(50):
            cx, cy = self._spot(2.0)
            blotch = _noise(rng, (H, W), 5.0) * 0.5 + _noise(rng, (H, W), 2.0) * 0.3
            dist = np.hypot(self.x - cx, self.y - cy)
            cover = _smoothstep((1 - dist / r + 0.45 * blotch) * 2.2) * (dist < 2.0 * r)
            area = float(((cover > 0.4) & metal).sum()) / PX**2
            if area > 6.0:
                break
        grain = 1 + 0.16 * _noise(rng, (H, W), 0.7)
        colour = np.array([0.80, 0.43, 0.22], np.float32) * _u(rng, 0.75, 1.05)
        self.albedo = self.albedo * (1 - 0.85 * cover[..., None]) + 0.85 * cover[..., None] * colour * grain[..., None]
        self.unseen |= (cover > 0.4) & metal
        return {"area_mm2": round(area, 1)}

    def swarf(self):
        """A curl of metal lying on the plate."""
        rng = self.rng
        cx, cy = self._spot(3.0)
        r0, turns, a0 = _u(rng, 1.4, 3.2), _u(rng, 0.8, 1.7), _u(rng, 0, 2 * np.pi)
        t = np.linspace(0, 1, 26)
        rad = r0 * (0.55 + 0.65 * t)
        pts = np.stack([cx + rad * np.cos(a0 + 2 * np.pi * turns * t), cy + 0.8 * rad * np.sin(a0 + 2 * np.pi * turns * t)], 1)
        w = _u(rng, 0.28, 0.5)
        d, along = _curve_distance(self.x, self.y, pts)
        ds, _ = _curve_distance(self.x - 0.5, self.y - 0.6, pts)
        self.albedo *= (1 - 0.5 * np.exp(-((ds / (w * 1.4)) ** 2)))[..., None]
        glint = 0.55 + 0.55 * np.cos(along * 2 * np.pi * turns * 2 + a0) ** 2
        self.overlay = (_smoothstep((w - d) * PX + 0.5), glint)
        self.unseen |= d < w
        return {"radius_mm": round(r0, 1)}

    def dent(self):
        rng = self.rng
        cx, cy = self._spot(4.0)
        r, amp = _u(rng, 1.6, 4.0), _u(rng, 0.55, 1.1)
        dx, dy = self.x - cx, self.y - cy
        g = np.exp(-(dx**2 + dy**2) / (2 * (r * 0.55) ** 2))
        self.nx += amp * dx / r * g * 2.2
        self.ny += amp * dy / r * g * 2.2
        self.unseen |= np.hypot(dx, dy) < r
        return {"radius_mm": round(r, 1), "depth": round(amp, 2)}

    # --- stand-ins used during development ---

    def paint(self):
        rng = self.rng
        cx, cy = self._spot(2.0)
        r = _u(rng, 1.0, 3.5)
        ang = np.arctan2(self.y - cy, self.x - cx)
        edge = 1 + sum(_u(rng, 0, 0.12) * np.cos(k * ang + _u(rng, 0, 2 * np.pi)) for k in (2, 3, 5))
        cover = _smoothstep((r * edge - np.hypot(self.x - cx, self.y - cy)) * 3 + 0.5)[..., None]
        colour = np.array([[0.45, 0.62, 1.25], [1.45, 1.42, 1.35], [0.55, 1.05, 0.60]][int(rng.integers(3))], np.float32)
        self.albedo = self.albedo * (1 - cover) + cover * colour
        self.unseen |= cover[..., 0] > 0.5
        return {"radius_mm": round(r, 1)}

    def pitting(self):
        rng = self.rng
        cx, cy = self._spot(3.0)
        spread, n = _u(rng, 1.5, 3.5), int(rng.integers(6, 18))
        for _ in range(n):
            a, q = _u(rng, 0, 2 * np.pi), spread * np.sqrt(rng.random())
            d = np.hypot(self.x - cx - q * np.cos(a), self.y - cy - q * np.sin(a))
            w = _u(rng, 0.18, 0.42)
            self.albedo *= (1 - _u(rng, 0.45, 0.8) * np.exp(-((d / w) ** 2)))[..., None]
            self.unseen |= d < 0.5
        return {"pits": n}

    def scuff(self):
        """A rubbed patch: many fine marks at an angle to the brushing."""
        rng = self.rng
        cx, cy = self._spot(4.0)
        a, lx, ly = _u(rng, 0.5, 2.6), _u(rng, 3.0, 6.0), _u(rng, 1.5, 3.0)
        dx, dy = self.x - cx, self.y - cy
        u, v = np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy
        patch = np.exp(-(((u / lx) ** 2 + (v / ly) ** 2) ** 2))
        lines = ndimage.gaussian_filter1d(rng.standard_normal(400), 1.1)
        rub = np.interp(v, np.linspace(-20, 20, 400), lines / lines.std())
        self.albedo *= (1 + patch * (0.10 + 0.13 * rub))[..., None]
        self.unseen |= patch > 0.4
        return {"length_mm": round(2 * lx, 1)}

    def shade(self):
        rng, cam = self.rng, self.cam
        sd = self.metal_sdf()
        cover = np.clip(0.5 - sd * PX, 0, 1)
        gy, gx = np.gradient(sd, 1 / PX)
        bevel = 1 - np.clip(-sd / 0.55, 0, 1)
        nx, ny = self.nx + 0.55 * gx * bevel, self.ny + 0.55 * gy * bevel

        # Brushed finish: noise stretched along the part's long axis, sampled in the part's frame.
        n = 640
        grain = rng.standard_normal((n, n)).astype(np.float32)
        grain = ndimage.uniform_filter1d(ndimage.gaussian_filter1d(grain, 0.65, axis=0, mode="wrap"), 61, axis=1, mode="wrap")
        grain /= grain.std() + 1e-9
        coords = [self.y * PX + n / 2, self.x * PX + n / 2]
        grain = ndimage.map_coordinates(grain, coords, order=1, mode="wrap")
        cloud = ndimage.zoom(_noise(rng, (32, 32), 3.0), 16, order=1)

        lx, ly = -0.42 + _u(rng, -0.04, 0.04), -0.50 + _u(rng, -0.04, 0.04)
        diffuse = np.clip(0.76 - (nx * lx + ny * ly) * -0.62, 0, 2)
        band_at = _u(rng, -16, 16)
        band = np.exp(-(((self.y - band_at) / _u(rng, 17, 26)) ** 2))
        lum = 0.545 * diffuse * (1 + 0.040 * grain + 0.016 * cloud) + 0.10 * band * (1 + 0.10 * grain) * np.clip(diffuse, 0, 1.2)
        metal = lum[..., None] * np.array([0.985, 1.0, 1.02], np.float32) * self.albedo
        if self.overlay is not None:
            a, glint = self.overlay
            metal = metal * (1 - a[..., None]) + (a * glint)[..., None]

        belt = 0.135 + 0.010 * _noise(rng, (H, W), 0.8) + 0.008 * _noise(rng, (H, W), 6.0)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        belt = belt + 0.007 * np.sin(xx * 0.9) * np.sin((yy + _u(rng, 0, 40)) * 0.9)
        shadow = ndimage.gaussian_filter(ndimage.shift(cover, (5, 4), order=1), 3.2)
        belt = belt * (1 - 0.62 * shadow)
        img = metal * cover[..., None] + (belt[..., None] * np.array([0.96, 1.0, 1.0], np.float32)) * (1 - cover[..., None])

        r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W / 2) ** 2
        img = img * (1 - 0.07 * r2)[..., None] * _u(rng, 0.95, 1.05) * cam.light
        sigma = float(np.hypot(_u(rng, 0.45, 0.70), cam.blur))
        img = np.stack([ndimage.gaussian_filter(img[..., c], sigma) for c in range(3)], -1)
        noise = float(np.hypot(0.0075, cam.noise))
        img = img + rng.standard_normal(img.shape).astype(np.float32) * noise * np.sqrt(np.clip(img, 0.02, 1) / 0.5)
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def render(kind: str, seed, camera: Camera | None = None, scratch_mm: float | None = None) -> Render:
    """Draws a part. ``kind`` is "good" or the one defect that makes it a reject.

    ``scratch_mm`` sets the length of a scratch. No split uses it: it is there to show a part at the limit.
    """
    rng = np.random.default_rng(seed)
    s = _Scene(rng, camera or Camera())
    marks: dict = {}
    if kind == "scratch":
        s.truth["scratch_length_mm"] = s.scratch(scratch_mm or _log_u(rng, *SCRATCH_BAD), faint=False)
    elif kind == "stain":
        s.truth["stain_area_mm2"] = s.stain(_log_u(rng, *STAIN_BAD))
    elif kind == "edge_chip":
        s.truth["edge_chip_depth_mm"] = s.edge_chip(_log_u(rng, *CHIP_BAD))
    elif kind == "missing_hole":
        h = s.holes[int(rng.integers(len(s.holes)))]
        h["present"] = False
        s.masks[3] |= np.hypot(s.x - h["x"], s.y - h["y"]) < h["d"] / 2
        s.truth["hole"] = h["name"]
    elif kind == "hole_size":
        h = s.holes[int(rng.integers(len(s.holes)))]
        nominal = PART.holes[h["name"]].diameter
        h["d"] = nominal + _u(rng, *HOLE_BAD) * (1 if rng.random() < 0.6 else -1)
        s.truth.update(hole=h["name"], deviation_mm=round(h["d"] - nominal, 2))
    elif kind in UNSEEN_DEFECTS + PROXY_DEFECTS:
        s.truth[kind] = getattr(s, kind)()
    elif kind != "good":
        raise ValueError(f"unknown kind: {kind}")

    # Marks the acceptance rules allow. They appear on good and bad parts alike, so that "any mark
    # at all" is not a usable shortcut.
    if rng.random() < 0.30:
        marks["scratch_length_mm"] = s.scratch(_u(rng, *SCRATCH_OK), faint=True)
    if rng.random() < 0.25:
        marks["stain_area_mm2"] = s.stain(_u(rng, *STAIN_OK))
    if marks:
        s.truth["allowed_marks"] = marks
    s.truth["diameters_mm"] = {h["name"]: round(h["d"], 3) for h in s.holes if h["present"]}
    s.truth["pose"] = [round(s.tx, 2), round(s.ty, 2), round(float(np.rad2deg(s.rot)), 3)]
    return Render(s.shade(), s.masks, s.unseen, "good" if kind == "good" else "defective", kind, s.truth)
