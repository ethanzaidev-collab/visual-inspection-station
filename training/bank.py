"""Builds the two banks of the anomaly check from training parts."""

from __future__ import annotations

import numpy as np
import torch

from inspection.anomaly import Bank, marked_cells
from inspection.pipeline import MARKS


def coreset(feats: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    """Greedy farthest-point choice: keeps rare but legitimate looks that a random sample would miss.

    Distances are compared in a 64-number random projection, which is much faster and nearly as good.
    """
    if len(feats) <= size:
        return feats
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(feats @ (rng.standard_normal((feats.shape[1], 64)).astype(np.float32) / 8))
    pick = int(rng.integers(len(x)))
    chosen, nearest = [pick], torch.full((len(x),), 1e9)
    for _ in range(size - 1):
        nearest = torch.minimum(nearest, ((x - x[pick]) ** 2).sum(1))
        pick = int(nearest.argmax())
        chosen.append(pick)
    return feats[np.array(chosen)]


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
    return bank
