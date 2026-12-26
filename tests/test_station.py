"""The station as a whole, below the HTTP layer."""

import json
import shutil
import time

import numpy as np
import pytest

from inspection import gate, registry
from inspection.decision import OperatingPoint
from inspection.registry import ModelError
from inspection.station import MIN_REVIEWED, NotAllowed, Station
from inspection.store import Conflict
from synth.render import Camera, render

DIM = Camera(light=0.72)


def feed(station, n, camera=None, seed=81, kind="good"):
    return [station.receive_pixels(render(kind, [seed, i], camera).image, "t")[0] for i in range(n)]


def test_drift_makes_the_station_more_careful_until_it_is_over(station):
    before = feed(station, 25)
    assert not station.monitor.active and not any(r["tightened"] for r in before)
    during = feed(station, 16, DIM, seed=82)
    assert station.monitor.active
    first = next(i for i, r in enumerate(during) if r["tightened"])
    assert first <= 15 and all(r["care"] == 1.0 and r["tightened"] for r in during[first:])
    assert station.store.open_drift()["causes"][0] in ("brightness of the metal", "brightness of the belt")
    checked = [r for r in during if r["findings"][:1] and r["findings"][0]["kind"] == "spot_check"]
    assert checked and all(r["verdict"] == "review" and r["tightened"] for r in checked)
    after = feed(station, 45, seed=83)
    assert not station.monitor.active and station.store.open_drift() is None and after[-1]["care"] == 0
    assert [e["action"] for e in station.store.log()][:2] == ["drift over", "drift noticed"]


def test_one_in_four_passes_is_checked_while_drift_lasts(station):
    feed(station, 6, DIM, seed=85)
    assert station.monitor.active
    rows = feed(station, 24, DIM, seed=86)
    checked = [r["verdict"] == "review" and r["findings"][0]["kind"] == "spot_check" for r in rows]
    spot = [c for c, r in zip(checked, rows, strict=True) if c or r["verdict"] == "pass"]
    assert len(spot) > 12 and sum(spot) in (len(spot) // 4, len(spot) // 4 + 1)
    assert not any(all(spot[i : i + 4]) or not any(spot[i : i + 4]) for i in range(len(spot) - 3))


def test_a_restart_does_not_end_an_alarm(station, inspector, tmp_path):
    feed(station, 16, DIM)
    assert station.monitor.active
    again = Station(tmp_path / "data", store=station.store, inspector=inspector)
    assert again.monitor.active and again.store.log()[0]["action"] == "drift noticed"


def test_a_restart_remembers_the_operating_point_and_gives_up_training(station, inspector, tmp_path):
    station.set_operating_point("Sven", 1.0, 0.5)
    station.store.start_job("Sven", "v2", "v1", 10)
    again = Station(tmp_path / "data", store=station.store, inspector=inspector)
    assert again.chosen == OperatingPoint(1.0, 0.5) and again.store.jobs()[0]["state"] == "failed"


# --- the gate. Models are made by copying v1 and changing what it is said to have measured.


@pytest.fixture()
def variant(station):
    def make(name, change, split="gate"):
        base = registry.folder_of("v1")
        folder = station.data / "models" / name
        shutil.copytree(base, folder)
        parts = registry.seen(base, split)
        change(parts)
        import gzip

        (folder / f"seen-{split}.json.gz").write_bytes(gzip.compress(json.dumps(parts).encode()))
        registry.write_card(folder, {**registry.card_of(base), "name": name, "parent": "v1"})
        return folder

    return make


def blind_to(kind, n):
    def change(parts):
        for p in [p for p in parts if p["kind"] == kind][:n]:
            p["evidence"] = next(q["evidence"] for q in parts if q["kind"] == "good" and not q["evidence"]["regions"])

    return change


def same(parts):
    pass


def test_an_equal_model_may_be_used_and_the_old_one_can_come_back(station, variant):
    variant("v2", same)
    assert station.compare("v2")["allowed"]
    station.activate("v2", "Sven")
    assert station.inspector.name == "v2" and station.receive_pixels(render("good", [84, 0]).image, "t")[0]["model"] == "v2"
    assert station.activate("v1", "Sven") == "model brought back"
    assert [(e["who"], e["action"]) for e in station.store.log()[:2]] == [
        ("Sven", "model brought back"),
        ("Sven", "model put in use"),
    ]


@pytest.mark.parametrize(
    "kind,word", [("scratch", "misses more defects"), ("missing_hole", "misses more defects"), ("pitting", "passes more unknown")]
)
def test_a_worse_model_is_refused_even_by_one_part(station, variant, kind, word):
    already = {i for i, (_, v) in gate.measure(registry.folder_of("v1"), "gate", OperatingPoint())[1].items() if v == "pass"}

    def change(parts):
        worse = next(p for p in parts if p["kind"] == kind and p["id"] not in already)
        worse["evidence"] = next(q["evidence"] for q in parts if q["kind"] == "good" and q["id"] in already)

    variant("v2", change)
    c = station.compare("v2")
    assert not c["allowed"] and word in c["reasons"][0] and len(c["changed"]) == 1
    with pytest.raises(NotAllowed, match="may not be used"):
        station.activate("v2", "Sven")
    assert station.inspector.name == "v1" and station.store.log()[0]["action"] == "model refused"


def test_a_defect_missed_on_the_validation_parts_counts_too(station, variant):
    """The gate's own parts can look the same while a model has got worse on the larger validation split."""
    variant("v2", blind_to("scratch", 1), split="val")
    c = station.compare("v2")
    assert not c["changed"] and not c["allowed"]
    assert c["reasons"] == ["On the validation parts it misses more defects: 1 instead of 0 of 750."]
    station.set_operating_point("Sven", 1.0, 1.0)
    assert station.compare("v2")["reasons"] == c["reasons"], "the same reason is not given twice"
    with pytest.raises(NotAllowed, match="may not be used"):
        station.activate("v2", "Sven")


def test_loosening_the_limits_does_not_open_the_gate(station, variant):
    loose = OperatingPoint(-2.0, 1.0)
    strict = {i: v for i, (_, v) in gate.measure(registry.folder_of("v1"), "gate", OperatingPoint())[1].items()}

    def change(parts):  # an unknown defect that v1 sends to a person now looks almost normal
        p = next(p for p in parts if p["kind"] == "pitting" and strict[p["id"]] == "review")
        p["evidence"] = {**p["evidence"], "regions": [], "anomaly": [1.0, 0.0, 1.0]}

    variant("v2", change)
    assert not station.compare("v2")["allowed"]
    station.set_operating_point("Sven", loose.care, loose.certainty)
    c = station.compare("v2")
    assert not c["allowed"] and any("calibrated limits" in r for r in c["reasons"])


def test_sending_everything_to_review_is_not_an_improvement(station, variant):
    def change(parts):
        for p in parts:
            p["evidence"]["anomaly"][0] = 1e6

    variant("v2", change)
    c = station.compare("v2")
    assert not c["allowed"] and c["new"]["missed_defects"]["count"] == 0 and "good parts to review" in c["reasons"][0]


def test_models_measured_on_other_parts_cannot_be_compared(station, variant):
    variant("v2", lambda parts: parts.pop())
    with pytest.raises(ModelError, match="same parts"):
        station.compare("v2")


def test_a_model_with_a_changed_file_is_not_put_in_use(station, variant):
    folder = variant("v2", same)
    t = json.loads((folder / "thresholds.json").read_text())
    t["anomaly"]["plain"] = 1e9
    (folder / "thresholds.json").write_text(json.dumps(t))
    with pytest.raises(ModelError, match="not the file"):
        station.activate("v2", "Sven")
    assert station.inspector.name == "v1"


def test_a_new_model_does_not_silence_an_alarm(station, variant):
    variant("v2", same)
    feed(station, 16, DIM)
    station.activate("v2", "Sven")
    assert station.monitor.active


# --- learning from reviews


def test_training_waits_for_enough_reviews(station):
    with pytest.raises(NotAllowed, match=f"{MIN_REVIEWED} reviewed parts are needed. There are 0"):
        station.start_training("Sven")


def test_what_a_review_teaches():
    pytest.importorskip("torch")
    from training.retrain import mask_from_review

    maps = np.zeros((3, 168, 224), np.float32)
    maps[0, 50:52, 40:60] = 0.4  # seen faintly as a scratch
    maps[2, 100:110, 150:160] = 0.9  # a clear, allowed stain elsewhere
    box = [76, 96, 124, 108]
    chip = mask_from_review(maps, {"good": False, "kind": "edge_chip", "box": box})
    assert chip[1, 50:52, 40:60].all() and not chip[0].any() and chip[2, 100:110, 150:160].all()
    maps[0, 50:52, 40:60] = 0.9  # now seen clearly, as the wrong thing: the person's word replaces it
    chip = mask_from_review(maps, {"good": False, "kind": "edge_chip", "box": box})
    assert chip[1, 50:52, 40:60].all() and not chip[0].any()
    maps[0, 50:52, 40:60] = 0.4
    good = mask_from_review(maps, {"good": True, "kind": None, "box": None})
    assert not good[:2].any() and good[2].sum() == 100
    assert mask_from_review(maps, {"good": False, "kind": "other", "box": box}) is None
    assert mask_from_review(maps, {"good": False, "kind": "scratch", "box": None}) is None
    assert mask_from_review(maps, {"good": False, "kind": "scratch", "box": [300, 10, 320, 30]}) is None


def test_reviewing_needs_a_kind_for_a_defect(station):
    n = feed(station, 1)[0]["id"]
    with pytest.raises(NotAllowed):
        station.review(n, "Rene", good=False, kind=None, box=None, note="", replaces=None)
    station.review(n, "Rene", good=True, kind="stain", box=None, note="", replaces=None)
    assert station.store.inspection(n)["kind"] is None
    with pytest.raises(Conflict):
        station.review(n, "Rene", good=True, kind=None, box=None, note="", replaces=None)


def test_a_whole_training_from_reviews_to_a_registered_model(tmp_path, inspector):
    """With the tiny settings: about a minute, and only where PyTorch is installed."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    s = Station(tmp_path / "data", inspector=inspector, retrain_settings="tiny")
    for i, r in enumerate(feed(s, MIN_REVIEWED, seed=87, kind="stain")):
        good = i % 2 == 0
        s.review(r["id"], "Rene", good=good, kind=None if good else "stain", box=None, note="", replaces=None)
    assert s.start_training("Sven") == "v2"
    with pytest.raises(NotAllowed, match="already being trained"):
        s.start_training("Sven")
    assert s._job.wait(240) == 0, (s.data / "training" / "v2" / "log.txt").read_text()[-2000:]
    for _ in range(100):
        if s.store.jobs()[0]["state"] != "running":
            break
        time.sleep(0.05)
    assert s.store.jobs()[0]["state"] == "done"
    card = registry.verified_card(s.folder("v2"))
    assert (
        card["parent"] == "v1" and card["trained_on"]["reviewed"] == MIN_REVIEWED and card["trained_on"]["reviewed_released"] == 5
    )
    assert s.inspector.name == "v1", "a new model is never put in use by itself"
    assert any(p.get("step") == "calibration" for p in s.training_progress("v2"))
    s.close()
