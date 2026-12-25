"""The distance check on made-up features, where the right answer is known."""

import numpy as np
import pytest

from inspection.anomaly import Bank, marked_cells

METAL, SCRATCH, NEW = np.eye(3, dtype=np.float32)


@pytest.fixture()
def bank():
    return Bank(
        plain=METAL[None], marks=SCRATCH[None], centre=np.zeros((8, 8), np.float32), spread=np.full((8, 8), 0.1, np.float32)
    )


def features(**cells):
    f = np.tile(METAL, (8, 8, 1))
    for look, where in cells.items():
        f[where] = {"scratch": SCRATCH, "new": NEW}[look]
    return f


PATCH = (slice(2, 5), slice(2, 5))
MARKED = np.zeros((8, 8), bool)
MARKED[1:6, 1:6] = True
NONE = np.zeros((8, 8), bool)


def test_good_metal_scores_nothing(bank):
    s = bank.score(features(), NONE)
    assert s.plain_score == pytest.approx(0, abs=1e-3) and s.marked_score == 0


def test_anything_new_on_plain_metal_stands_out(bank):
    assert bank.score(features(new=PATCH), NONE).plain_score > 10


def test_an_allowed_mark_is_fine_only_where_a_mark_was_seen(bank):
    assert bank.score(features(scratch=PATCH), MARKED).marked_score == pytest.approx(0, abs=1e-3)
    assert bank.score(features(scratch=PATCH), NONE).plain_score > 10


def test_something_new_mistaken_for_a_mark_still_stands_out(bank):
    s = bank.score(features(new=PATCH), MARKED)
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
    assert np.allclose(again.score(f, NONE).values, bank.score(f, NONE).values, atol=0.02)
