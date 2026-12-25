"""Runs the committed model on a fixed part of the validation split and fails if it got worse.

This is a tripwire for CI, not a result: the thresholds were chosen on these same parts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from inspection.metrics import summarise
from inspection.pipeline import Inspector
from synth.dataset import read_manifest
from synth.render import render

PER_KIND = {"good": 100}
OTHERS = 25


def main() -> int:
    floors = json.loads((Path(__file__).parent / "regression_floors.json").read_text())
    station, taken, rows = Inspector.active(), {}, []
    for r in read_manifest("val"):
        taken[r["kind"]] = taken.get(r["kind"], 0) + 1
        if taken[r["kind"]] <= PER_KIND.get(r["kind"], OTHERS):
            rows.append(r)
    out = summarise(
        [r["kind"] for r in rows], [station.inspect(render(r["kind"], r["seed"]).image).decision.verdict for r in rows]
    )
    ok = True
    for name, most in floors.items():
        got = out[name]["count"]
        ok &= got <= most
        print(f"{name}: {got} of {out[name]['of']} (at most {most} allowed)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
