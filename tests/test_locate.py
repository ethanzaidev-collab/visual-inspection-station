"""Geometry against the truth the renderer used."""

import numpy as np
import pytest
from PIL import Image

from inspection.locate import PartNotFound, locate
from inspection.spec import PART
from synth.render import Camera, render

BIAS = 0.044


@pytest.mark.parametrize("kind", ["good", "edge_chip", "stain", "missing_hole", "hole_size"])
def test_pose_and_holes(kind):
    for i in range(6):
        r = render(kind, [21, i])
        got = locate(r.image, bias_mm=BIAS)
        tx, ty, deg = r.truth["pose"]
        w, h = PART.frame_px
        assert abs(got.pose.cx - (w - 1) / 2 - tx) < 0.6 and abs(got.pose.cy - (h - 1) / 2 - ty) < 0.6
        assert abs(np.rad2deg(got.pose.angle) - deg) < 0.08
        for m in got.holes:
            assert m.present == (m.name in r.truth["diameters_mm"])
            if m.present and m.fit_error_mm < 0.04:
                assert abs(m.diameter_mm - r.truth["diameters_mm"][m.name]) < 0.08


def test_straightened_crop_puts_the_holes_where_the_drawing_has_them():
    crop = locate(render("good", [22, 0], Camera(rotation_deg=4, shift_px=(9, -6))).image).crop.astype(float).mean(2)
    for h in PART.holes.values():
        x, y = PART.crop_px[0] / 2 + h.x * PART.px_per_mm, PART.crop_px[1] / 2 + h.y * PART.px_per_mm
        assert crop[int(y), int(x)] < 60 < crop[int(y), int(x + (h.diameter / 2 + 1.5) * PART.px_per_mm)]


@pytest.mark.parametrize("value", [0, 30, 128, 255])
def test_an_empty_frame_is_not_a_part(value):
    with pytest.raises(PartNotFound):
        locate(np.full((512, 512, 3), value, np.uint8))


def test_noise_is_not_a_part():
    with pytest.raises(PartNotFound):
        locate(np.random.default_rng(0).integers(0, 255, (512, 512, 3), np.uint8).astype(np.uint8))


def test_half_a_plate_is_not_a_part():
    img = render("good", [23, 0]).image.copy()
    img[:, 256:] = 30
    with pytest.raises(PartNotFound):
        locate(img)


def test_a_plate_leaving_the_frame_is_not_a_part():
    with pytest.raises(PartNotFound):
        locate(render("good", [23, 1], Camera(shift_px=(150, 0))).image)


@pytest.mark.parametrize("scale", [0.965, 1.035])
def test_a_plate_of_another_size_is_not_this_part(scale):
    """Within the rough area check, so only the measured width and height can tell."""
    img = Image.fromarray(render("good", [24, 0]).image)
    n = round(512 * scale)
    canvas = Image.new("RGB", (512, 512), (32, 34, 34))
    canvas.paste(img.resize((n, n), Image.Resampling.BICUBIC), ((512 - n) // 2, (512 - n) // 2))
    with pytest.raises(PartNotFound, match="measures"):
        locate(np.asarray(canvas))
