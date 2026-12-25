"""How the verdicts hold up as the pictures get worse: five disturbances, five strengths each.

The parts are the same at every strength and appear in no other split. Every picture is judged on its own,
without drift monitoring, which would step in after a few parts of any of these.
"""

from __future__ import annotations

import json

from inspection import registry
from inspection.gate import tally
from inspection.pipeline import Inspector
from inspection.registry import RESULTS
from synth.dataset import DATASET_SEED, pool
from synth.render import KNOWN_DEFECTS, UNSEEN_DEFECTS, Camera, render

COUNTS = {"good": 200, **dict.fromkeys(KNOWN_DEFECTS, 30), **dict.fromkeys(UNSEEN_DEFECTS, 25)}
STRENGTHS = {
    "light": [0.4, 0.6, 0.8, 1.25, 1.5],
    "blur": [0.3, 0.6, 0.9, 1.2, 1.6],
    "rotation": [1, 2, 4, 6, 10],
    "shift": [5, 10, 20, 35, 60],
    "noise": [0.005, 0.01, 0.015, 0.02, 0.03],
}
UNITS = {
    "light": "times the usual light", "blur": "px added blur (sigma)", "rotation": "degrees", "shift": "px along the diagonal",
    "noise": "added noise (share of full scale)",
}  # fmt: skip
_station: Inspector | None = None


def camera(what, x) -> Camera:
    if what == "light":
        return Camera(light=x)
    if what == "shift":
        return Camera(shift_px=(x * 0.8, x * 0.6))
    if what == "rotation":
        return Camera(rotation_deg=x)
    return Camera(**{what: x}) if what else Camera()


def _load(folder):
    global _station
    _station = Inspector(folder, threads=1)


def _one(job):
    what, x, kind, i = job
    d = _station.inspect(render(kind, [DATASET_SEED, 7, list(COUNTS).index(kind), i], camera(what, x)).image).decision
    return kind, d.verdict, bool(d.findings) and d.findings[0].kind in ("picture", "no_part")


def main():
    folder = registry.folder_of(registry.active_name())
    settings = [("", 0)] + [(w, x) for w, xs in STRENGTHS.items() for x in xs]
    parts = [(k, i) for k, n in COUNTS.items() for i in range(n)]
    with pool(initializer=_load, initargs=(folder,)) as p:
        got = list(p.map(_one, [(w, x, k, i) for w, x in settings for k, i in parts], chunksize=16))
    out = []
    for n, (what, x) in enumerate(settings):
        mine = got[n * len(parts) : (n + 1) * len(parts)]
        t = tally([(k, v) for k, v, _ in mine])
        keep = {k: t[k] for k in ("missed_defects", "unknown_passed", "false_rejects", "good_to_review")}
        out.append(
            {
                "disturbance": what or "none",
                "strength": x,
                "unit": UNITS.get(what, ""),
                "not_judged": sum(f for *_, f in mine),
                **keep,
            }
        )
        s = "  ".join(f"{k} {v['count']}/{v['of']}" for k, v in keep.items())
        print(f"{what or 'none':9}{x:<7}{s}  not judged {out[-1]['not_judged']}/{len(parts)}", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"robustness-{folder.name}.json").write_text(
        json.dumps({"model": folder.name, "parts": COUNTS, "results": out}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
