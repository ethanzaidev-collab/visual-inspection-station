"""Writes a small set of reviewed parts, in the form a station hands to training. For CI."""

import json
import sys
from pathlib import Path

from PIL import Image

from synth.render import render

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
items = []
for i, (kind, good) in enumerate([("good", True)] * 4 + [("stain", False), ("scratch", False), ("paint", False)]):
    name = f"{i}.png"
    Image.fromarray(render(kind, [404, i]).image).save(folder / name)
    items.append(
        {
            "image": name,
            "good": good,
            "kind": None if good else ("other" if kind == "paint" else kind),
            "box": None if good else [60, 60, 390, 280],
        }
    )
(folder / "reviewed.json").write_text(json.dumps(items))
print(len(items), "reviewed parts")
