"""Builds the two banks of the anomaly check from training parts."""

from __future__ import annotations

import numpy as np
import torch

from inspection.anomaly import TONE_REACH, Bank, marked_cells, nearest, tone_cells
from inspection.pipeline import MARKS, STAIN


def farthest(feats: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    """Which rows a greedy farthest-point choice keeps: rare but legitimate looks that a random sample would miss.

    Distances are compared in a 64-number random projection, which is much faster and nearly as good.
    """
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(feats @ (rng.standard_normal((feats.shape[1], 64)).astype(np.float32) / 8))
    pick = int(rng.integers(len(x)))
    chosen, nearest = [pick], torch.full((len(x),), 1e9)
    for _ in range(size - 1):
        nearest = torch.minimum(nearest, ((x - x[pick]) ** 2).sum(1))
        pick = int(nearest.argmax())
        chosen.append(pick)
    return np.array(chosen)


def coreset(feats: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    return feats if len(feats) <= size else feats[farthest(feats, size, seed)]


def build(extract, crops, masks, rows, *, size: int, pool: int = 120_000, seed: int = 0) -> Bank:
    """``extract`` maps crops to features. A quarter of the good parts is kept back to learn the usual distances."""
    rng = np.random.default_rng(seed)
    good = np.array([i for i, r in enumerate(rows) if r["kind"] == "good"])
    order = rng.permutation(good)
    held, used = order[: len(order) // 4], order[len(order) // 4 :]
    # Allowed marks also occur on parts rejected for something else. Those count, unless the defect is
    # itself a scratch or a stain: then the picture shows marks that are not allowed.
    also = [
        i for i, r in enumerate(rows) if r["kind"] in ("edge_chip", "missing_hole", "hole_size") and "allowed_marks" in r["truth"]
    ]
    per = max(1, pool // len(used))
    plain, marks, held_feats, held_marked = [], [], [], []

    def feats_of(idx):
        for k in range(0, len(idx), 32):
            part = np.sort(idx[k : k + 32])
            for i, f in zip(part, extract(crops[part]), strict=True):
                yield i, f, marked_cells(masks[i][MARKS], f.shape[:2])

    for i, f, m in feats_of(np.concatenate([used, np.array(also, int)])):
        marks.append(f[m])
        if rows[i]["kind"] == "good":
            clean = f[~m]
            plain.append(clean[rng.choice(len(clean), min(per, len(clean)), replace=False)])
    for _, f, m in feats_of(held):
        held_feats.append(f)
        held_marked.append(m)
    bank = Bank(
        coreset(np.concatenate(plain).astype(np.float32), size, seed),
        coreset(np.concatenate(marks).astype(np.float32), size, seed),
    )
    d = np.stack([np.where(m, np.nan, bank.distances(f)) for f, m in zip(held_feats, held_marked, strict=True)])
    fallback = np.nanmedian(d)
    low, mid, high = np.nan_to_num(np.nanpercentile(d, [10, 50, 90], axis=0), nan=fallback)
    spread = (high - low) / 2.56
    bank.centre = mid.astype(np.float32)
    bank.spread = np.maximum(spread, 0.25 * np.median(spread) + 1e-4).astype(np.float32)
    bank.tone_centre, bank.tone_spread = _usual_tone(crops, masks, good)
    return bank


def _usual_tone(crops, masks, good):
    tones = []
    for i in good:
        t = tone_cells(crops[i])
        t[marked_cells(masks[i][STAIN], t.shape[:2], 2 * TONE_REACH)] = np.nan
        tones.append(t)
    low, mid, high = np.nan_to_num(np.nanpercentile(np.stack(tones), [5, 50, 95], axis=0))
    spread = (high - low) / 3.29
    return mid.astype(np.float32), np.maximum(spread, 0.7 * np.median(spread, axis=(0, 1)) + 1e-4).astype(np.float32)


def extend(bank: Bank, extract, crops, marked, *, size: int, seed: int = 0) -> int:
    """Adds looks from parts a person released to the banks. Returns how many cells were new enough to add.

    This is how the station learns that something it found odd is fine. It is also how it could be taught
    to accept a defect, by releasing bad parts: the gate in inspection/gate.py is there to catch that.
    """
    added = 0
    plain, marks = [], []
    for k in range(0, len(crops), 32):
        for f, m in zip(extract(crops[k : k + 32]), marked[k : k + 32], strict=True):
            plain.append(f[~m])
            marks.append(f[m])
    for name, cells in (("plain", plain), ("marks", marks)):
        cells = np.concatenate(cells).astype(np.float32) if cells else np.zeros((0, bank.plain.shape[1]), np.float32)
        if len(cells):
            known = getattr(bank, name)
            far = np.concatenate([nearest(cells[i : i + 4096], known) for i in range(0, len(cells), 4096)])
            novel = coreset(cells[far > np.quantile(far, 0.95)], size, seed)
            setattr(bank, name, np.concatenate([known, novel]))
            added += len(novel)
    return added
