"""What if a reviewer releases bad parts, and the station learns from it?

    python -m eval.poisoned_reviews OUT_FOLDER

Twelve parts with pitting and two good ones are all marked "released as good", a new model is trained from
them, and the gate compares it with the one in use. The parts are drawn for this alone. Needs PyTorch.
"""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from inspection import gate, registry
from inspection.decision import OperatingPoint
from synth.render import render

if __name__ == "__main__":
    out = Path(sys.argv[1])
    reviewed = out / "reviewed"
    reviewed.mkdir(parents=True)
    items = []
    for i, kind in enumerate(["pitting"] * 12 + ["good"] * 2):
        Image.fromarray(render(kind, [505, i]).image).save(reviewed / f"{i}.png")
        items.append({"image": f"{i}.png", "good": True, "kind": None, "box": None})
    (reviewed / "reviewed.json").write_text(json.dumps(items))
    base = registry.folder_of(registry.active_name())
    command = [
        "-m",
        "training.retrain",
        "--base",
        str(base),
        "--name",
        "poisoned",
        "--reviewed",
        str(reviewed),
        "--out",
        str(out),
    ]
    subprocess.run([sys.executable, *command], check=True)
    c = gate.compare(base, out / "poisoned", OperatingPoint())
    kept = {
        k: [c[w][k]["count"] for w in ("old", "new")]
        for k in ("missed_defects", "unknown_passed", "false_rejects", "good_to_review")
    }
    result = {"allowed": c["allowed"], "reasons": c["reasons"], "old_and_new": kept}
    print(json.dumps(result, indent=1))
    registry.RESULTS.mkdir(parents=True, exist_ok=True)
    (registry.RESULTS / "poisoned-reviews.json").write_text(json.dumps(result, indent=1) + "\n")
