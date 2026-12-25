"""The rules, one by one, without any model."""

import json

import numpy as np
import pytest

from inspection.anomaly import AnomalyScores
from inspection.decision import FAIL, PASS, REVIEW, AnomalyLimits, ClassRule, OperatingPoint, Thresholds, cannot_inspect, decide
from inspection.locate import HoleMeasurement
from inspection.regions import Region
from inspection.spec import PART

T = Thresholds(
    classes={
        "scratch": ClassRule(0.3, 0.7, 0.1, 0.1), "stain": ClassRule(0.3, 0.7, 0.1, 0.1),
        "edge_chip": ClassRule(0.3, 0.7, 0.1, 0.1),
    },
    anomaly=AnomalyLimits(6.0, 0.6, 9.0), anomaly_strict=AnomalyLimits(4.0, 0.4, 7.0),
    hole_below_mm=0.06, hole_above_mm=0.06, hole_max_fit_error_mm=0.04, hole_max_offset_mm=0.15,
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


def scores(plain=1.0, marked=0.0, tone=0.0):
    """A map of 10 x 10 cells whose corner is a mark, with the given score on either kind of cell."""
    where = np.zeros((10, 10), bool)
    where[:3, :3] = True
    return AnomalyScores(np.where(where, marked, plain).astype(np.float64), where, np.full((10, 10), float(tone)))


def verdict(regions=(), h=None, anomaly=1.0, marked=0.0, tone=0.0, care=0.0, certainty=1.0):
    return decide(list(regions), h or holes(), scores(anomaly, marked, tone), T.at(OperatingPoint(care, certainty)))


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
    rule = ClassRule(0.3, 0.7, offset=1.0)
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


GRID = [
    dict(regions=[scratch(score, size)], anomaly=anomaly, h=holes(A={"diameter_mm": 6.6 + off}))
    for score in (0.1, 0.16, 0.29, 0.5, 0.8, 0.98)
    for size in (2, 5, 5.5, 6, 6.5, 9)
    for anomaly in (1, 4, 5, 7)
    for off in (0.0, 0.25, 0.33, 0.5)
]


def test_the_calibrated_point_changes_nothing():
    assert T.at(OperatingPoint()) == T


def test_more_care_never_passes_more():
    changed = 0
    for case in GRID:
        got = [verdict(**case, care=c).verdict for c in (-2, -1, 0, 1, 2, 3)]
        passed = [g == PASS for g in got]
        assert passed == sorted(passed, reverse=True), (case, got)
        assert len({g == FAIL for g in got}) == 1, "care decides what passes, not what is rejected"
        changed += len(set(got)) > 1
    assert changed > 20


def test_more_certainty_never_rejects_more():
    changed = 0
    for case in GRID:
        got = [verdict(**case, certainty=c).verdict for c in (-1, 0, 1, 1.5, 2)]
        rejected = [g == FAIL for g in got]
        assert rejected == sorted(rejected, reverse=True), (case, got)
        assert len({g == PASS for g in got}) == 1, "certainty decides what is rejected, not what passes"
        changed += len(set(got)) > 1
    assert changed > 20


def test_one_step_of_care_is_the_strict_calibration():
    a, b = T.at(OperatingPoint(1.0)).anomaly, T.anomaly_strict
    assert (a.plain, a.marked, a.tone) == pytest.approx((b.plain, b.marked, b.tone))
    assert OperatingPoint(0.5).tightened() == OperatingPoint(1.5) and OperatingPoint(2.8).tightened() == OperatingPoint(3.0)


@pytest.mark.parametrize(
    "care,certainty", [(-2.1, 1), (3.1, 1), (0, -1.1), (0, 2.1), (float("nan"), 1), (0, float("inf")), ("1", 1), (None, 1)]
)
def test_operating_points_outside_the_range_are_refused(care, certainty):
    with pytest.raises(ValueError):
        OperatingPoint(care, certainty)


def test_a_strange_colour_goes_to_a_person():
    assert verdict(tone=8.9).verdict == PASS
    d = verdict(tone=9.0)
    assert d.verdict == REVIEW and d.findings[0].kind == "unknown"


def test_what_cannot_be_checked_is_not_passed():
    assert cannot_inspect("nothing there").verdict == REVIEW


@pytest.mark.parametrize(
    "path,value",
    [
        (("classes", "scratch", "review"), 0.8), (("classes", "scratch", "reject"), 1.1), (("classes", "stain", "below"), 1.0), (("classes", "stain", "above"), -0.1),
        (("anomaly_strict", "plain"), 7.0), (("anomaly_strict", "marked"), 0.0), (("hole_below_mm",), 0.3), (("hole_above_mm",), -0.01), (("anomaly_strict", "tone"), 9.5), (("classes", "stain", "review"), 0.0),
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


def test_extra_care_uses_the_tighter_anomaly_limits():
    assert verdict(anomaly=5.0).verdict == PASS and verdict(anomaly=5.0, care=1).verdict == REVIEW
    assert verdict(marked=0.5).verdict == PASS and verdict(marked=0.5, care=1).verdict == REVIEW
    assert verdict(tone=8.0).verdict == PASS and verdict(tone=8.0, care=1).verdict == REVIEW


def test_scratches_are_added_up():
    a, b = scratch(0.9, 3.0), Region("scratch", 0.9, 3.0, "mm", (20, 30, 40, 50))
    d = verdict([a, b])
    assert d.verdict == REVIEW and "2 scratches add up to 6.0 mm" in d.headline and d.findings[0].box == (0, 0, 40, 50)
    assert verdict([a, scratch(0.9, 2.0)]).verdict == PASS
    assert verdict([a, scratch(0.2, 3.0)]).verdict == PASS, "what is too faint to count does not add up either"
    assert verdict([scratch(0.9, 12), a, b]).verdict == FAIL
