"""Loads a model folder and inspects one good and one bad part. Fails if anything on the way does."""

import sys
from pathlib import Path

from inspection.pipeline import Inspector
from synth.render import render

station = Inspector(Path(sys.argv[1]))
for kind in ("good", "missing_hole"):
    r = station.inspect(render(kind, [71, 0]).image)
    print(kind, "->", r.decision.verdict, "|", r.decision.headline, r.milliseconds)
if r.decision.verdict != "fail":
    sys.exit("a missing hole is measured, not learned: any model must reject it")
