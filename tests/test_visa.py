"""The experiment on real photographs: its arithmetic, and the rule that a kind it was not adapted on is run once."""

import json

import numpy as np
import pytest

from eval import visa


def test_the_limit_keeps_its_promise_on_new_scores():
    rng = np.random.default_rng(0)
    for n, aim in ((5, 1 / 6), (20, 1 / 21), (200, 0.02)):
        over = []
        for _ in range(3000):
            limit, promise = visa.conformal(rng.lognormal(size=n), 0.02)
            assert promise == pytest.approx(aim)
            over.append(rng.lognormal() > limit)
        assert np.mean(over) <= aim + 0.012


def test_auroc_counts_the_pairs_in_the_right_order():
    assert visa.auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 1
    assert visa.auroc(np.array([1.0, 4.0]), np.array([2.0, 3.0])) == 0.5
    assert visa.auroc(np.array([1.0, 2.0]), np.array([2.0, 2.0])) == 0.75, "a tie counts half"


def test_a_good_picture_is_not_scored_against_its_own_cells(monkeypatch):
    """Otherwise every good picture looks perfect, and the limit is far too low for new ones."""
    pytest.importorskip("torch")
    monkeypatch.setattr(visa, "POOL", 400)
    monkeypatch.setattr(visa, "BANK", 400)
    rng = np.random.default_rng(1)
    good = rng.normal(size=(8, 50, 16)).astype(np.float32)

    def cells(f):
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    memory = visa.learn(cells, good, 0)
    assert len(memory.bank) == 400 and memory.promise == pytest.approx(1 / 9)
    assert all(visa.unusual(cells(p), memory.bank) < 0.01 for p in good), "with its own cells there, it looks perfect"
    assert memory.limit > 0.3
    assert visa.learn(cells, good[:1], 0).limit is None, "one picture cannot say how much good ones differ"


def test_a_kind_it_was_not_adapted_on_is_measured_once(monkeypatch, tmp_path):
    monkeypatch.setattr(visa, "OUT", tmp_path)
    monkeypatch.setattr(visa, "check_archive", lambda: pytest.fail("must not get this far"))
    (tmp_path / "candle.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["visa", "candle"])
    with pytest.raises(SystemExit, match="run once"):
        visa.main()
    monkeypatch.setattr(visa, "git", lambda *a: " M inspection/anomaly.py")
    monkeypatch.setattr("sys.argv", ["visa", "fryum"])
    with pytest.raises(SystemExit, match="uncommitted"):
        visa.main()


def test_the_table_adds_up(monkeypatch, tmp_path):
    monkeypatch.setattr(visa, "OUT", tmp_path)
    few = [
        {"good_pictures": k, "runs": [{"auroc": 0.8} | ({"noticed": 5, "flagged": 1, "promise": 0.1} if k > 1 else {})] * 5}
        for k in visa.FEW
    ]
    for kind, noticed in (("candle", 6), ("fryum", 8), ("pcb1", 10)):
        r = {
            "kind": kind,
            "adapted_on_this_kind": kind == "pcb1",
            "test_pictures": {"normal": 20, "anomalous": 10},
            "few_good_pictures": few,
        }
        r["all_good_pictures"] = {
            "good_pictures": 99,
            "auroc": 0.9,
            "noticed": visa.share(noticed, 10),
            "flagged": visa.share(1, 20),
        }
        (tmp_path / f"{kind}.json").write_text(json.dumps(r))
    text = visa.table()
    assert "| **The 2 it had not seen** | | 0.900 | 14 of 20 (70.0%) | 2 of 40 (5.0%) |" in text
    assert "| 5 | 0.800 | 50% | 50% to 50% | 5.0% | 10.0% |" in text and "| 1 | 0.800 | no limit can be set" in text


def test_the_readme_shows_what_was_measured():
    text = (visa.ROOT / "README.md").read_text()
    for part in visa.table().split("\n\n"):
        assert part in text
    results = [json.loads((visa.OUT / f"{k}.json").read_text()) for k in visa.KINDS]
    assert len({r["commit"] for r in results}) == 1, "all from one frozen state"
