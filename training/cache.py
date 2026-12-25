"""Straightened crops and label masks of a split, kept as arrays so that training does not redraw them."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from inspection.locate import locate
from inspection.regions import CLASSES
from inspection.spec import PART, ROOT
from synth.dataset import pixel_hash, read_manifest, workers
from synth.render import MASK_CLASSES, render

CACHE = ROOT / "data" / "generated"


def _warp_mask(mask, pose):
    w, h = PART.crop_px
    c, s = np.cos(pose.angle), np.sin(pose.angle)
    coef = (c, -s, pose.cx + 0.5 - c * w / 2 + s * h / 2, s, c, pose.cy + 0.5 - s * w / 2 - c * h / 2)
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(img.transform((w, h), Image.Transform.AFFINE, coef, Image.Resampling.BILINEAR))


def _load(row):
    r = render(row["kind"], row["seed"])
    if pixel_hash(r.image) != row["pixels_sha256"]:
        return None
    found = locate(r.image)
    masks = np.stack([_warp_mask(m, found.pose) for m in r.masks])
    # Label planes at half size, the resolution the network answers at.
    h, w = masks.shape[1:]
    small = masks.reshape(len(MASK_CLASSES), h // 2, 2, w // 2, 2).max((2, 4)) > 127
    return found.crop, np.packbits(small)


def load_split(split: str):
    """Returns crops (N x H x W x 3 uint8), masks (N x C x H/2 x W/2 bool) and the manifest rows."""
    if split == "test":
        raise PermissionError("the test split is sealed: only eval/run_sealed.py may read it")
    rows = read_manifest(split)
    w, h = PART.crop_px
    shape = (len(MASK_CLASSES), h // 2, w // 2)
    version = rows[0]["pixels_sha256"][:8] + rows[-1]["pixels_sha256"][:8]
    path = CACHE / f"{split}-{version}.npz"
    if path.exists():
        z = np.load(path)
        crops, bits = z["crops"], z["masks"]
    else:
        with ProcessPoolExecutor(workers()) as pool:
            got = list(pool.map(_load, rows, chunksize=8))
        wrong = [r["id"] for r, g in zip(rows, got, strict=True) if g is None]
        if wrong:
            raise RuntimeError(f"{len(wrong)} pictures differ from the manifest, first {wrong[0]}. Install the pinned versions.")
        crops, bits = np.stack([g[0] for g in got]), np.stack([g[1] for g in got])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, crops=crops, masks=bits)
    n = int(np.prod(shape))
    masks = np.unpackbits(bits, axis=1)[:, :n].reshape(len(rows), *shape).astype(bool)
    # Missing holes are drawn as a mask too, but they are measured, not learned.
    return crops, masks[:, : len(CLASSES)], rows
