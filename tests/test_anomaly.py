"""The distance check on made-up features, where the right answer is known."""

import numpy as np
import pytest

from inspection.anomaly import Bank, marked_cells, tone_cells

METAL, SCRATCH, NEW = np.eye(3, dtype=np.float32)


@pytest.fixture()
def bank():
    return Bank(
        plain=METAL[None], marks=SCRATCH[None],
        centre=np.zeros((8, 8), np.float32), spread=np.full((8, 8), 0.1, np.float32),
        tone_centre=np.zeros((8, 8, 2), np.float32), tone_spread=np.full((8, 8, 2), 0.02, np.float32),
    )  # fmt: skip


def features(**cells):
    f = np.tile(METAL, (8, 8, 1))
    for look, where in cells.items():
        f[where] = {"scratch": SCRATCH, "new": NEW}[look]
    return f


def look(bank, f, marked, crop=None, stained=None):
    return bank.score(f, marked, CROP if crop is None else crop, NONE if stained is None else stained)


PATCH = (slice(2, 5), slice(2, 5))
MARKED = np.zeros((8, 8), bool)
MARKED[1:6, 1:6] = True
NONE = np.zeros((8, 8), bool)
CROP = np.full((64, 64, 3), 140, np.uint8)


def test_good_metal_scores_nothing(bank):
    s = look(bank, features(), NONE)
    assert s.plain_score == pytest.approx(0, abs=1e-3) and s.marked_score == 0


def test_anything_new_on_plain_metal_stands_out(bank):
    assert look(bank, features(new=PATCH), NONE).plain_score > 10


def test_an_allowed_mark_is_fine_only_where_a_mark_was_seen(bank):
    assert look(bank, features(scratch=PATCH), MARKED).marked_score == pytest.approx(0, abs=1e-3)
    assert look(bank, features(scratch=PATCH), NONE).plain_score > 10


def test_something_new_mistaken_for_a_mark_still_stands_out(bank):
    s = look(bank, features(new=PATCH), MARKED)
    assert s.marked_score > 1.2 and s.plain_score == pytest.approx(0, abs=1e-3)


def test_marked_cells_reach_a_little_beyond_the_mark():
    plane = np.zeros((1, 80, 80), np.float32)
    assert not marked_cells(plane, (20, 20)).any()
    plane[0, 40, 40] = 0.9
    got = marked_cells(plane, (20, 20))
    assert got.sum() == 25 and got[8:13, 8:13].all()


def test_a_bank_survives_saving(bank, tmp_path):
    bank.save(tmp_path / "b.npz")
    again = Bank.load(tmp_path / "b.npz")
    f = features(new=PATCH)
    assert np.allclose(look(again, f, NONE).values, look(bank, f, NONE).values, atol=0.02)


def painted(colour):
    crop = CROP.copy()
    crop[24:40, 24:40] = colour
    return crop


@pytest.mark.parametrize("colour", [(230, 230, 230), (60, 60, 60), (90, 130, 200)])
def test_a_patch_of_another_colour_stands_out_unless_it_is_a_stain(bank, colour):
    assert look(bank, features(), NONE).tone_score == pytest.approx(0, abs=0.01)
    assert look(bank, features(), NONE, painted(colour)).tone_score > 5
    under = np.zeros((8, 8), bool)
    under[2:6, 2:6] = True
    assert look(bank, features(), NONE, painted(colour), under).tone_score < 1


def test_tone_ignores_the_overall_light():
    a, b = tone_cells(painted((200, 200, 200))), tone_cells((painted((200, 200, 200)) * 0.6).astype(np.uint8))
    assert np.abs(a - b).max() < 0.03


def test_one_plain_defect_hardly_moves_the_typical_score(bank):
    assert abs(look(bank, features(new=PATCH), NONE).typical - look(bank, features(), NONE).typical) < 0.01
