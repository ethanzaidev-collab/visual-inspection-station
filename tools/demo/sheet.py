"""One still per caption, on one sheet, to look at before encoding.

python tools/demo/sheet.py runs/film/take1
"""

import json
import sys
from pathlib import Path

from PIL import Image

take = sys.argv[1]
d = json.loads(Path(f"{take}/frames.json").read_text())
F = d["frames"]
starts = [n["t"] for n in d["notes"] if "caption" in n] + [F[-1]["t"] - 7.0]
ends = starts[1:] + [F[-1]["t"]]
print("frame sizes:", {Image.open(f"{take}/frames/{f['file']}").size for f in F[::40]})
cols = 3
sheet = Image.new("RGB", (cols * 960, -(-len(starts) // cols) * 540), "white")
for i, end in enumerate(ends):
    still = max((f for f in F if f["t"] <= end - 0.4), key=lambda f: f["t"])["file"]
    sheet.paste(
        Image.open(f"{take}/frames/{still}").crop((0, 0, 1920, 1080)).resize((960, 540)), ((i % cols) * 960, i // cols * 540)
    )
sheet.save(f"{take}/sheet.jpg", quality=88)
