"""How far a part is from every good part seen so far. Needs no example of any defect.

The idea is PatchCore's (Roth et al., 2022): keep a bank of features from good parts and score each
cell of a new picture by its distance to the nearest one. Two changes:

* Parts arrive straightened, so a cell always shows the same spot of the plate, and its distance is
  judged against what is usual at that spot.
* Good parts may carry small scratches and stains. Under one threshold those would set the bar for
  the whole plate. So cells where the segmenter sees a scratch or a stain are judged apart: they have
  to look like the *allowed* marks in a second bank. A new kind of defect that the segmenter mistakes
  for a small scratch does not, and is caught here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

COVERED = 0.5  # segmenter probability from which a pixel counts as a mark
REACH = 2  # a cell's features also see its neighbours, this many cells away


def marked_cells(prob_maps: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Cells of the feature grid that a scratch or a stain touches. ``prob_maps``: planes x H x W."""
    covered = prob_maps.max(0) > COVERED
    out = np.zeros(grid, bool)
    ys, xs = np.nonzero(covered)
    if len(ys):
        out[ys * grid[0] // covered.shape[0], xs * grid[1] // covered.shape[1]] = True
        out = ndimage.binary_dilation(out, np.ones((3, 3)), iterations=REACH)
    return out


def top_mean(values: np.ndarray) -> float:
    """The mean of the three most unusual cells, so that one noisy cell cannot decide."""
    return float(np.sort(values, axis=None)[-3:].mean()) if values.size >= 3 else 0.0


@dataclass
class AnomalyScores:
    values: np.ndarray  # plain cells: spreads above the usual distance; marked cells: the distance itself
    marked: np.ndarray

    @property
    def plain_score(self) -> float:
        return top_mean(self.values[~self.marked])

    @property
    def marked_score(self) -> float:
        return top_mean(self.values[self.marked])

    def ratio_map(self, plain_limit: float, marked_limit: float) -> np.ndarray:
        """Both kinds of cell on one scale, where 1 is the limit."""
        return np.where(self.marked, self.values / marked_limit, self.values / plain_limit)


def _nearest(cells: np.ndarray, bank: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(2 - 2 * (cells @ bank.T).max(1), 0, None))


def _unit(f):
    f = f.astype(np.float32)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


@dataclass
class Bank:
    plain: np.ndarray  # M x D, unit length: clean metal, edges, holes
    marks: np.ndarray  # the same for allowed scratches and stains
    centre: np.ndarray | float = 0.0  # usual distance of each cell on good parts
    spread: np.ndarray | float = 1.0

    def distances(self, feats: np.ndarray) -> np.ndarray:
        """h x w x D features to h x w distances from the plain bank."""
        return _nearest(feats.reshape(-1, feats.shape[-1]), self.plain).reshape(feats.shape[:2])

    def score(self, feats: np.ndarray, marked: np.ndarray) -> AnomalyScores:
        d = self.distances(feats)
        values = ((d - self.centre) / self.spread).astype(np.float32)
        if marked.any():
            values[marked] = np.minimum(d[marked], _nearest(feats[marked], self.marks)) if len(self.marks) else d[marked]
        return AnomalyScores(values, marked)

    def save(self, path):
        np.savez_compressed(
            path, plain=self.plain.astype(np.float16), marks=self.marks.astype(np.float16), centre=self.centre, spread=self.spread
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(_unit(z["plain"]), _unit(z["marks"]), z["centre"], z["spread"])


def hot_box(ratio: np.ndarray, crop_wh: tuple[int, int]) -> tuple[int, int, int, int]:
    """The patch of unusual cells around the most unusual one, in crop pixels."""
    h, w = ratio.shape
    peak = np.unravel_index(int(ratio.argmax()), ratio.shape)
    labels, _ = ndimage.label(ratio >= 0.6 * ratio[peak], structure=np.ones((3, 3)))
    ys, xs = np.nonzero(labels == labels[peak]) if labels[peak] else ([peak[0]], [peak[1]])
    sx, sy = crop_wh[0] / w, crop_wh[1] / h
    return int(min(xs) * sx), int(min(ys) * sy), int((max(xs) + 1) * sx), int((max(ys) + 1) * sy)
