"""Draws a few parts of every kind side by side, to look at. Uses its own seeds, never a split's."""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from synth.render import KNOWN_DEFECTS, UNSEEN_DEFECTS, render

PREVIEW_SEED = 909


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--columns", type=int, default=4)
    ap.add_argument("--kinds", nargs="*", default=["good", *KNOWN_DEFECTS, *UNSEEN_DEFECTS])
    ap.add_argument("--scale", type=float, default=0.75)
    args = ap.parse_args()
    size = int(512 * args.scale)
    sheet = Image.new("RGB", (size * args.columns, size * len(args.kinds)))
    for r, kind in enumerate(args.kinds):
        for c in range(args.columns):
            img = Image.fromarray(render(kind, [PREVIEW_SEED, r, c]).image).resize((size, size), Image.LANCZOS)
            ImageDraw.Draw(img).text((6, 4), kind, fill=(255, 220, 90))
            sheet.paste(img, (c * size, r * size))
    sheet.save(args.out, quality=92)
    print(np.asarray(sheet).shape)


if __name__ == "__main__":
    main()
