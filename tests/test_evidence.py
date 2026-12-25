"""A stored inspection, judged again, has to give the verdict the station gave."""

import json

import numpy as np
import pytest

from inspection.decision import OperatingPoint
from inspection.evidence import judge_again, pack
from synth.render import KNOWN_DEFECTS, PROXY_DEFECTS, Camera, render


@pytest.mark.parametrize(
    "camera", [None, Camera(light=0.72), Camera(noise=0.03), Camera(light=0.4)], ids=["usual", "dim", "noisy", "dark"]
)
def test_judging_again_gives_the_same_verdict(inspector, camera):
    for i, kind in enumerate(("good", "good", *KNOWN_DEFECTS, *PROXY_DEFECTS)):
        got = inspector.inspect(render(kind, [95, i], camera).image)
        stored = json.loads(json.dumps(pack(got.evidence, inspector.fault(got.evidence))))
        again = judge_again(stored, inspector.thresholds, OperatingPoint())
        assert (again.verdict, again.headline) == (got.decision.verdict, got.decision.headline)


def test_a_picture_not_judged_stays_that_way_at_any_limits(inspector):
    got = inspector.inspect(render("missing_hole", [95, 1], Camera(light=0.4)).image)
    stored = pack(got.evidence, inspector.fault(got.evidence))
    for care, certainty in ((-2, -1), (0, 1), (2, 2)):
        assert "Not judged" in judge_again(stored, inspector.thresholds, OperatingPoint(care, certainty)).headline


def test_an_empty_frame_is_stored_as_nothing_and_goes_to_a_person(inspector):
    got = inspector.inspect(np.full((512, 512, 3), 40, np.uint8))
    assert pack(got.evidence) is None and judge_again(None, inspector.thresholds, OperatingPoint(-2)).verdict == "review"
