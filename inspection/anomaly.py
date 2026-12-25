"""How far a part is from every good part seen so far. Needs no example of any defect.

There are two checks. One compares learned features, the other plain brightness and colour.

The idea is PatchCore's (Roth et al., 2022): keep a bank of features from good parts and score each
cell of a new picture by its distance to the nearest one. Two changes:

* Parts arrive straightened, so a cell always shows the same spot of the plate, and its distance is
  judged against what is usual at that spot.
* Good parts may carry small scratches and stains. Under one threshold those would set the bar for
  the whole plate. So cells where the segmenter sees a scratch or a stain are judged apart: they have
  to look like the *allowed* marks in a second bank. A new kind of defect that the segmenter mistakes
  for a small scratch does not, and is caught here.

The features say little about colour, and a drop of white paint has the outline of a bright scratch.
So the second check looks for patches lighter, darker or more coloured than the metal around them. An
allowed scratch is far too thin to change the average of a 2 mm cell. Stains are left out of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

COVERED = 0.5  # segmenter probability from which a pixel counts as a mark
REACH = 2  # a cell's features also see its neighbours, this many cells away
TONE_REACH = 1


def marked_cells(prob_maps: np.ndarray, grid: tuple[int, int], reach: int = REACH) -> np.ndarray:
    """Cells of the feature grid that a scratch or a stain touches. ``prob_maps``: planes x H x W."""
    covered = prob_maps.max(0) > COVERED
    out = np.zeros(grid, bool)
    ys, xs = np.nonzero(covered)
    if len(ys):
        out[ys * grid[0] // covered.shape[0], xs * grid[1] // covered.shape[1]] = True
        out = ndimage.binary_dilation(out, np.ones((3, 3)), iterations=reach)
    return out


def tone_cells(crop: np.ndarray, cell: int = 8) -> np.ndarray:
    """Brightness and warmth of each cell relative to its surroundings: h x w x 2, in log units."""
    h, w = crop.shape[0] // cell, crop.shape[1] // cell
    mean = crop.reshape(h, cell, w, cell, 3).astype(np.float32).mean((1, 3)) + 2.0
    logs = np.log(mean)
    f = np.stack([logs.mean(-1), logs[..., 0] - logs[..., 2]], -1)
    return f - np.stack([ndimage.median_filter(f[..., i], 7) for i in range(2)], -1)


def top_mean(values: np.ndarray) -> float:
    """The mean of the three most unusual cells, so that one noisy cell cannot decide."""
    return float(np.sort(values, axis=None)[-3:].mean()) if values.size >= 3 else 0.0


@dataclass
class AnomalyScores:
    values: np.ndarray  # plain cells: spreads above the usual distance; marked cells: the distance itself
    marked: np.ndarray
    tone: np.ndarray  # spreads away from the usual brightness or warmth, 0 under a stain

    @property
    def plain_score(self) -> float:
        return top_mean(self.values[~self.marked])

    @property
    def marked_score(self) -> float:
        return top_mean(self.values[self.marked])

    @property
    def tone_score(self) -> float:
        return float(np.sort(self.tone, axis=None)[-2:].mean())

    def ratio_map(self, limits) -> np.ndarray:
        """All checks on one scale, where 1 is the limit."""
        look = np.where(self.marked, self.values / limits.marked, self.values / limits.plain)
        return np.maximum(look, self.tone / limits.tone)

    def box(self, limits, crop_wh):
        return hot_box(self.ratio_map(limits), crop_wh)

    @property
    def typical(self) -> float:
        """The middle of the plate's plain cells. A defect hardly moves it; a changed camera does."""
        plain = self.values[~self.marked]
        return float(np.median(plain)) if plain.size else 0.0


@dataclass(frozen=True)
class AnomalySummary:
    """The scores alone, as they are stored with a record. Enough to judge a part again."""

    plain_score: float
    marked_score: float
    tone_score: float

    def box(self, limits, crop_wh):
        return None


def nearest(cells: np.ndarray, bank: np.ndarray) -> np.ndarray:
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
    tone_centre: np.ndarray | float = 0.0
    tone_spread: np.ndarray | float = 1.0

    def distances(self, feats: np.ndarray) -> np.ndarray:
        """h x w x D features to h x w distances from the plain bank."""
        return nearest(feats.reshape(-1, feats.shape[-1]), self.plain).reshape(feats.shape[:2])

    def score(self, feats: np.ndarray, marked: np.ndarray, crop: np.ndarray, stained: np.ndarray) -> AnomalyScores:
        """``marked``: cells under a scratch or stain. ``stained``: cells under a stain."""
        d = self.distances(feats)
        values = ((d - self.centre) / self.spread).astype(np.float32)
        if marked.any():
            values[marked] = np.minimum(d[marked], nearest(feats[marked], self.marks)) if len(self.marks) else d[marked]
        tone = np.abs((tone_cells(crop) - self.tone_centre) / self.tone_spread).max(-1)
        return AnomalyScores(values, marked, np.where(stained, 0, tone).astype(np.float32))

    def save(self, path):
        np.savez_compressed(
            path,
            plain=self.plain.astype(np.float16),
            marks=self.marks.astype(np.float16),
            centre=self.centre,
            spread=self.spread,
            tone_centre=self.tone_centre,
            tone_spread=self.tone_spread,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(_unit(z["plain"]), _unit(z["marks"]), z["centre"], z["spread"], z["tone_centre"], z["tone_spread"])


def hot_box(ratio: np.ndarray, crop_wh: tuple[int, int]) -> tuple[int, int, int, int]:
    """The patch of unusual cells around the most unusual one, in crop pixels."""
    h, w = ratio.shape
    peak = np.unravel_index(int(ratio.argmax()), ratio.shape)
    labels, _ = ndimage.label(ratio >= 0.6 * ratio[peak], structure=np.ones((3, 3)))
    ys, xs = np.nonzero(labels == labels[peak]) if labels[peak] else ([peak[0]], [peak[1]])
    sx, sy = crop_wh[0] / w, crop_wh[1] / h
    return int(min(xs) * sx), int(min(ys) * sy), int((max(xs) + 1) * sx), int((max(ys) + 1) * sy)
