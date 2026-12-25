"""Sizes read off synthetic maps whose true size is known."""

import numpy as np
import pytest

from inspection.regions import CLASSES, find_regions
from inspection.spec import PART

W, H = PART.crop_px[0] // 2, PART.crop_px[1] // 2
CELL = 2 / PART.px_per_mm


def maps(**planes):
    out = np.zeros((len(CLASSES), H, W), np.float32)
    for name, plane in planes.items():
        out[CLASSES.index(name)] = plane
    return out


def test_empty_maps_give_nothing():
    assert find_regions(maps()) == []
    assert find_regions(maps(scratch=np.full((H, W), 0.05))) == []


@pytest.mark.parametrize("length,angle", [(4, 0), (10, 0.5), (25, 1.2), (30, 2.8)])
def test_scratch_length(length, angle):
    y, x = np.mgrid[0:H, 0:W]
    u = ((x - W / 2) * np.cos(angle) + (y - H / 2) * np.sin(angle)) * CELL
    v = (-(x - W / 2) * np.sin(angle) + (y - H / 2) * np.cos(angle)) * CELL
    (r,) = find_regions(maps(scratch=((np.abs(u) < length / 2) & (np.abs(v) < 0.5)) * 0.9))
    assert r.kind == "scratch" and r.score == pytest.approx(0.9) and r.size == pytest.approx(length, abs=0.9)


def test_a_bent_scratch_is_measured_along_the_bend():
    y, x = np.mgrid[0:H, 0:W]
    r_mm, a = np.hypot(x - W / 2, y - H / 2) * CELL, np.arctan2(y - H / 2, x - W / 2)
    arc = (np.abs(r_mm - 15) < 0.5) & (np.abs(a) < 0.8)
    (r,) = find_regions(maps(scratch=arc * 0.9))
    assert r.size == pytest.approx(15 * 1.6, rel=0.06) and r.size > 2 * 15 * np.sin(0.8) + 1


def test_stain_area_and_two_separate_stains():
    y, x = np.mgrid[0:H, 0:W]
    plane = np.zeros((H, W))
    for cx, r_mm in ((50, 3.0), (150, 5.0)):
        plane[np.hypot(x - cx, y - 80) * CELL < r_mm] = 0.8
    got = sorted(r.size for r in find_regions(maps(stain=plane)))
    assert got == pytest.approx([np.pi * 9, np.pi * 25], rel=0.05)


def test_chip_depth_counts_from_the_nominal_edge():
    plane = np.zeros((H, W))
    top = int(H / 2 - PART.height / 2 / CELL)
    plane[top : top + 6, 100:110] = 0.9
    (r,) = find_regions(maps(edge_chip=plane))
    assert r.size == pytest.approx(3.0, abs=0.3) and r.from_edge < 0.5
    inside = np.zeros((H, W))
    inside[top + 20 : top + 30, 100:110] = 0.9
    (r,) = find_regions(maps(edge_chip=inside))
    assert r.from_edge == pytest.approx(10.0, abs=0.6)


def test_a_scratch_with_gaps_is_one_scratch():
    plane = np.zeros((H, W))
    plane[80:82, 40:56] = plane[80:82, 59:75] = 0.9
    (r,) = find_regions(maps(scratch=plane))
    assert r.size == pytest.approx(35 * CELL, abs=1.0)
    plane[:] = 0
    plane[80:82, 40:56] = plane[120:122, 40:56] = 0.9
    assert len(find_regions(maps(scratch=plane))) == 2
