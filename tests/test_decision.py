"""The rules, one by one, without any model."""

import json

import numpy as np
import pytest

from inspection.anomaly import AnomalyScores
from inspection.decision import FAIL, PASS, REVIEW, AnomalyLimits, ClassRule, Thresholds, cannot_inspect, decide
from inspection.locate import HoleMeasurement
from inspection.regions import Region
from inspection.spec import PART

T = Thresholds(
    classes={
        "scratch": ClassRule(0.3, 0.7, 0.1), "stain": ClassRule(0.3, 0.7, 0.1),
        "edge_chip": ClassRule(0.3, 0.7, 0.1),
    },
    anomaly=AnomalyLimits(6.0, 0.6), anomaly_strict=AnomalyLimits(4.0, 0.4), hole_guard_mm=0.06, hole_max_fit_error_mm=0.04, hole_max_offset_mm=0.15,
    hole_bias_mm=0.0,
)  # fmt: skip
BOX = (0, 0, 10, 10)


def holes(**change):
    out = []
    for name, h in PART.holes.items():
        m = HoleMeasurement(name, True, h.diameter, h.diameter, 0.02, 0.01)
        for k, v in change.get(name, {}).items():
            setattr(m, k, v)
        out.append(m)
    return out


def scores(plain=1.0, marked=0.0):
    """A map of 10 x 10 cells whose corner is a mark, with the given score on either kind of cell."""
    where = np.zeros((10, 10), bool)
    where[:3, :3] = True
    return AnomalyScores(np.where(where, marked, plain).astype(np.float64), where)


def verdict(regions=(), h=None, anomaly=1.0, marked=0.0, strict=False):
    return decide(list(regions), h or holes(), scores(anomaly, marked), T, strict=strict)


def scratch(score, size):
    return Region("scratch", score, size, "mm", BOX)


def test_a_clean_part_passes():
    d = verdict()
    assert d.verdict == PASS and not d.findings


@pytest.mark.parametrize(
    "score,size,expected",
    [
        (0.95, 12.0, FAIL),  # sure and clearly over the limit
        (0.70, 6.61, FAIL),  # both exactly good enough
        (0.95, 6.5, REVIEW),  # sure, but too close to the limit
        (0.95, 5.5, REVIEW),
        (0.95, 5.39, PASS),  # sure, and clearly allowed
        (0.69, 12.0, REVIEW),  # long, but not sure
        (0.30, 12.0, REVIEW),
        (0.29, 12.0, PASS),  # too faint to count
        (0.50, 2.0, PASS),
    ],
)
def test_scratch_rule(score, size, expected):
    assert verdict([scratch(score, size)]).verdict == expected


def test_allowed_marks_are_still_reported():
    d = verdict([scratch(0.9, 3.0)])
    assert d.verdict == PASS and d.findings[0].outcome == "allowed" and "within the 6 mm limit" in d.findings[0].reason


@pytest.mark.parametrize(
    "off,expected", [(0.0, PASS), (0.23, PASS), (0.25, REVIEW), (0.35, REVIEW), (0.37, FAIL), (-0.37, FAIL), (-0.3, REVIEW)]
)
def test_hole_size_rule(off, expected):
    nominal = PART.holes["B"].diameter
    assert verdict(h=holes(B={"diameter_mm": nominal + off})).verdict == expected


@pytest.mark.parametrize("bad", [{"fit_error_mm": 0.05}, {"offset_mm": 0.2}, {"diameter_mm": None}])
def test_an_unreliable_measurement_goes_to_a_person(bad):
    d = verdict(h=holes(A={**{"diameter_mm": 9.0}, **bad}))
    assert d.verdict == REVIEW and "reliably" in d.headline


def test_a_missing_hole_fails_by_measurement():
    d = verdict(h=holes(bore={"present": False}))
    assert d.verdict == FAIL and d.headline == "Centre bore is missing." and d.findings[0].by == "measurement"


def test_a_known_overreading_is_taken_off_before_the_limit_is_applied():
    rule = ClassRule(0.3, 0.7, 0.1, offset=1.0)
    assert rule.corrected(scratch(0.9, 7.0)) == 6.0
    assert rule.corrected(Region("stain", 0.9, 36.0, "mm2", BOX)) == 25.0
    assert rule.corrected(scratch(0.9, 0.4)) == 0.0


def test_an_unknown_anomaly_never_passes_and_never_rejects_by_itself():
    d = verdict(anomaly=6.0)
    assert d.verdict == REVIEW and d.findings[0].kind == "unknown"
    assert verdict(anomaly=5.99).verdict == PASS


def test_a_mark_that_does_not_look_like_an_allowed_one_goes_to_a_person():
    short = scratch(0.95, 2.0)
    assert verdict([short], marked=0.59).verdict == PASS
    d = verdict([short], marked=0.61)
    assert d.verdict == REVIEW and d.findings[0].kind == "unknown"
    x0, y0, x1, y1 = d.findings[0].box
    assert (x0, y0) == (0, 0) and x1 <= PART.crop_px[0] * 0.3 + 1 and y1 <= PART.crop_px[1] * 0.3 + 1


def test_an_anomaly_counts_even_next_to_an_allowed_mark():
    assert verdict([scratch(0.9, 3.0)], anomaly=9).verdict == REVIEW


def test_a_reject_stays_a_reject_whatever_else_is_found():
    d = verdict([scratch(0.9, 12), scratch(0.5, 12)], anomaly=50)
    assert d.verdict == FAIL and d.findings[0].outcome == "reject"


def test_strict_mode_only_ever_tightens():
    rank = {PASS: 0, REVIEW: 1, FAIL: 1}
    tightened = 0
    for score in (0.1, 0.16, 0.29, 0.5, 0.9):
        for size in (2, 5.5, 6, 9):
            for anomaly in (1, 4, 5, 7):
                a, b = (verdict([scratch(score, size)], anomaly=anomaly, strict=s).verdict for s in (False, True))
                assert rank[b] >= rank[a] and (a != FAIL or b == FAIL)
                tightened += rank[b] > rank[a]
    assert tightened


def test_what_cannot_be_checked_is_not_passed():
    assert cannot_inspect("nothing there").verdict == REVIEW


@pytest.mark.parametrize(
    "path,value",
    [
        (("classes", "scratch", "review"), 0.8), (("classes", "scratch", "reject"), 1.1), (("classes", "stain", "guard"), 1.0),
        (("anomaly_strict", "plain"), 7.0), (("anomaly_strict", "marked"), 0.0), (("hole_guard_mm",), 0.3), (("classes", "stain", "review"), 0.0),
    ],
)  # fmt: skip
def test_nonsense_thresholds_are_refused(path, value):
    raw = json.loads(json.dumps(T.as_dict()))
    Thresholds.from_dict(raw)
    spot = raw
    for p in path[:-1]:
        spot = spot[p]
    spot[path[-1]] = value
    with pytest.raises(ValueError):
        Thresholds.from_dict(raw)


def test_an_edge_chip_away_from_the_edge_is_something_unknown():
    chip = Region("edge_chip", 0.99, 12.0, "mm", BOX, from_edge=10.0)
    d = verdict([chip])
    assert d.verdict == REVIEW and d.findings[0].kind == "unknown" and "10 mm in from the edge" in d.headline
    assert verdict([Region("edge_chip", 0.99, 3.0, "mm", BOX, from_edge=0.0)]).verdict == FAIL
    assert verdict([Region("edge_chip", 0.29, 12.0, "mm", BOX, from_edge=10.0)]).verdict == PASS


def test_strict_mode_uses_the_tighter_anomaly_limits():
    assert verdict(anomaly=5.0).verdict == PASS and verdict(anomaly=5.0, strict=True).verdict == REVIEW
    assert verdict(marked=0.5).verdict == PASS and verdict(marked=0.5, strict=True).verdict == REVIEW
