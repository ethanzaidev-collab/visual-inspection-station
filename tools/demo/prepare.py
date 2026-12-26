"""Give a freshly started demo station the parts and reviews of an earlier part of the shift.

    INSPECT_API_KEYS=line-1:... python -m tools.demo.prepare

The parts are sent through the same interface a camera uses, and the reviewer answers with what was drawn. Without
this, the film would show a shift of twenty parts, too few reviews to train from.
"""

from __future__ import annotations

import io
import json
import os
import urllib.request

import numpy as np
from PIL import Image

from inspection.camera import SETTINGS
from synth.render import KNOWN_DEFECTS, render

URL = os.environ.get("DEMO_URL", "http://127.0.0.1:8280")
PARTS, SEED = 160, 6161


def send(path: str, body: bytes, **headers):
    ask = urllib.request.Request(URL + path, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(ask) as answer:
        return json.load(answer), answer.headers.get("Set-Cookie")


def main():
    key = os.environ["INSPECT_API_KEYS"].split(",")[0].split(":", 1)[1]
    as_json = {"Content-Type": "application/json", "X-Station": "1"}
    _, cookie = send("/api/session/demo", b'{"role": "reviewer"}', **as_json)
    as_json["Cookie"] = cookie.split(";")[0]
    said, waiting = {"pass": 0, "fail": 0, "review": 0}, []
    for n in range(PARTS):
        rng = np.random.default_rng([SEED, n])
        kind = "good"
        if rng.random() > SETTINGS["good_share"]:
            unknown = rng.random() < SETTINGS["unknown_share_of_defects"]
            kind = str(rng.choice(SETTINGS["unknown_defects" if unknown else "known_defects"]))
        file = io.BytesIO()
        Image.fromarray(render(kind, [SEED, n, 1]).image).save(file, "PNG")
        part, _ = send("/api/inspections", file.getvalue(), **{"X-API-Key": key})
        said[part["verdict"]] += 1
        if part["verdict"] == "review":
            waiting.append((part["id"], kind))
    for number, kind in waiting:
        defect = None if kind == "good" else kind if kind in KNOWN_DEFECTS else "other"
        answer = {"good": kind == "good", "kind": defect, "note": "", "replaces": None}
        send(f"/api/inspections/{number}/review", json.dumps(answer).encode(), **as_json)
    print(said)


if __name__ == "__main__":
    main()
