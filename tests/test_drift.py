"""The drift chart: quiet on normal parts, quick on a changed camera, and it never forgets by accident."""

import numpy as np
import pytest

from inspection import registry
from inspection.drift import CALM_PARTS, SIGNALS, Monitor
from inspection.pipeline import Inspector
from synth.render import Camera, render

REF = {k: [10.0, 2.0] for k in SIGNALS}
NORMAL = dict.fromkeys(SIGNALS, 10.0)


def noisy(rng, **shift):
    return {
        k: float(10 + 2 * (rng.uniform(-1.732, 1.732) if k in ("x", "y", "angle") else rng.standard_normal()) + shift.get(k, 0))
        for k in SIGNALS
    }


def test_normal_parts_rarely_raise_an_alarm():
    """Eight signals over 40,000 parts, about a week of two-shift work at one part every ten seconds."""
    rng, m, alarms = np.random.default_rng(1), Monitor(REF), 0
    for _ in range(40_000):
        alarms += m.add(noisy(rng)) == "alarm"
    assert alarms <= 2


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("sign", [1, -1])
def test_every_signal_can_raise_the_alarm_in_either_direction(signal, sign):
    rng, m = np.random.default_rng(2), Monitor(REF)
    for _ in range(50):
        m.add(noisy(rng))
    for n in range(1, 40):  # noqa: B007
        if m.add(noisy(rng, **{signal: sign * 6})) == "alarm":
            break
    assert m.active and n <= 12 and m.causes()[0] == signal


def test_a_single_wild_part_is_not_drift():
    m = Monitor(REF)
    for _ in range(30):
        m.add(NORMAL)
    assert m.add({**NORMAL, "metal": 1e9}) is None
    for _ in range(30):
        assert m.add(NORMAL) is None


def test_the_alarm_ends_only_after_a_calm_stretch():
    m = Monitor(REF)
    for _ in range(20):
        m.add({**NORMAL, "x": 20.0})
    assert m.active
    said = [m.add(NORMAL) for _ in range(60)]
    assert said.count("clear") == 1 and said.index("clear") >= CALM_PARTS
    assert not m.active


def test_defects_alone_do_not_look_like_drift(inspector):
    m = Monitor(inspector.reference)
    kinds = ["scratch", "stain", "edge_chip", "missing_hole", "hole_size", "paint"]
    for i in range(36):
        ev, _ = inspector.examine(render(kinds[i % 6], [61, i]).image)
        assert m.add(ev.stats) is None, m.causes()


@pytest.mark.parametrize(
    "camera,cause",
    [(Camera(light=0.72), {"metal"}), (Camera(light=1.3), {"metal"}), (Camera(shift_px=(16, -11), rotation_deg=1.5), {"x", "y", "angle"}),
     (Camera(blur=1.2), {"sharpness", "typical"})],
)  # fmt: skip
def test_a_changed_station_is_noticed_within_fifteen_parts(inspector, camera, cause):
    m = Monitor(inspector.reference)
    for i in range(15):
        ev, _ = inspector.examine(render("good", [62, i]).image)
        assert m.add(ev.stats) is None
    for n in range(1, 16):
        ev, _ = inspector.examine(render("good", [63, n], camera).image)
        if m.add(ev.stats) == "alarm":
            break
    assert m.active and set(m.causes()) & cause


def test_every_model_carries_its_reference():
    ref = Inspector(registry.folder_of(registry.active_name()), threads=1).reference
    assert set(ref) == set(SIGNALS) and all(sd > 0 for _, sd in ref.values())


def test_the_very_first_part_cannot_raise_an_alarm():
    m = Monitor(REF)
    assert m.add({**NORMAL, "belt": 1e9}) is None
    for _ in range(40):
        assert m.add(NORMAL) is None


@pytest.mark.parametrize(
    "camera,word",
    [(Camera(light=0.45), "too dark"), (Camera(light=1.8), "too bright"), (Camera(noise=0.03), "too noisy"), (Camera(blur=2.0), "too blurred"),
     (Camera(shift_px=(45, 0)), "too far right"), (Camera(rotation_deg=-9), "turned too far")],
)  # fmt: skip
def test_a_picture_that_is_too_poor_decides_nothing(inspector, camera, word):
    """Neither way: under strong noise every good part used to be rejected."""
    for kind in ("good", "missing_hole", "scratch"):
        d = inspector.inspect(render(kind, [64, 1], camera).image).decision
        assert d.verdict == "review" and word in d.headline, d.headline


def test_usual_pictures_are_all_usable(inspector):
    for i in range(20):
        ev, _ = inspector.examine(render("good", [65, i], Camera(light=0.75 if i % 2 else 1.3)).image)
        assert inspector.fault(ev) is None
