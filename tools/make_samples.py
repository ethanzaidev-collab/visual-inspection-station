"""Writes the sample pictures that come with the repository. Their seeds are in no split."""

from PIL import Image

from inspection.spec import ROOT
from synth.render import KNOWN_DEFECTS, PROXY_DEFECTS, render

SAMPLE_SEED = 303

if __name__ == "__main__":
    out = ROOT / "data" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for kind, n in {"good": 6, **dict.fromkeys(KNOWN_DEFECTS, 3), **dict.fromkeys(PROXY_DEFECTS, 1)}.items():
        for i in range(n):
            Image.fromarray(render(kind, [SAMPLE_SEED, i]).image).save(out / f"{kind}-{i}.png", optimize=True)
