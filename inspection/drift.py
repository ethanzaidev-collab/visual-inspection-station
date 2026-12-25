"""Notices when the pictures stop looking like the ones the model was calibrated on.

A handful of numbers is taken from every picture: how bright the metal and the belt are, how sharp the
brushing is, where the plate lies, how far a typical cell is from the bank of good parts. None of them
says anything about defects. Each is followed with an EWMA chart, the standard tool for spotting a small
lasting shift between noisy parts: one odd part does little, a change that stays adds up quickly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from inspection.locate import Located
from inspection.spec import ROOT

USABLE = json.loads((ROOT / "config" / "usable_pictures.json").read_text())
# The drawn light never changes colour. A real lamp does a little, and that is no news.
LEAST_SPREAD = {"tint": 0.01}
WEIGHT = 0.2  # share of the newest part in the running average
LIMIT = 5.0  # running average, in its own standard deviations; see tests/test_drift.py for what this costs
RELEASE = 2.5
WARM_UP = 5  # parts to see before the first alarm
CALM_PARTS = 20  # parts in a row below RELEASE before the alarm ends
SIGNALS = {
    "metal": "brightness of the metal",
    "belt": "brightness of the belt",
    "tint": "colour of the light",
    "sharpness": "sharpness",
    "x": "position across the belt",
    "y": "position along the belt",
    "angle": "angle",
    "typical": "general likeness to good parts",
}


def picture_stats(image: np.ndarray, found: Located, typical: float) -> dict[str, float]:
    plate = found.crop[60:-60, 50:-50].astype(np.float32) + 1  # inside the plate, away from its edges
    grey = plate.mean(2)
    level = float(np.median(grey))
    corner = np.concatenate([image[:40].reshape(-1, 3), image[-40:].reshape(-1, 3)]).astype(np.float32)
    return {
        "metal": float(np.log(level)),
        "belt": float(np.log(np.median(corner.mean(1)) + 1)),
        "tint": float(np.median(np.log(plate[..., 0] / plate[..., 2]))),
        # Brushing runs along the plate, so its contrast shows between rows. The median ignores marks.
        "sharpness": float(np.log(np.median(np.abs(np.diff(grey, axis=0))) / level)),
        "x": float(found.pose.cx),
        "y": float(found.pose.cy),
        "angle": float(np.rad2deg(found.pose.angle)),
        "typical": float(typical),
    }


def reference(stats: list[dict[str, float]]) -> dict[str, list[float]]:
    """Mean and spread of every signal on the calibration parts."""
    out = {}
    for k in SIGNALS:
        v = [s[k] for s in stats]
        out[k] = [float(np.mean(v)), float(max(np.std(v), LEAST_SPREAD.get(k, 1e-6)))]
    return out


def unusable(stats: dict[str, float], ref: dict[str, list[float]]) -> str | None:
    """Why this single picture is no basis for any verdict, or None.

    Drift monitoring needs a few parts and makes the station more careful. That is not enough when a
    picture is so bad that good parts look defective. The limits in config/usable_pictures.json were
    found by making pictures worse until the verdicts on known parts fell apart; they are tighter than that.
    """
    for k, (low, high, under, over) in USABLE.items():
        off = stats[k] - ref[k][0]
        if not low <= off <= high:
            return under if off < low else over
    return None


@dataclass
class Monitor:
    """Feed it every part in order. ``active`` says whether the station should be more careful."""

    ref: dict[str, list[float]]
    level: dict[str, float] = field(default_factory=lambda: dict.fromkeys(SIGNALS, 0.0))
    parts: int = 0
    active: bool = False
    calm: int = 0

    def add(self, stats: dict[str, float]) -> str | None:
        """Returns "alarm" or "clear" when the state changes on this part."""
        self.parts += 1
        for k in SIGNALS:
            mean, sd = self.ref[k]
            z = float(np.clip((stats[k] - mean) / sd, -6, 6))  # one wild value alone must not raise the alarm
            self.level[k] += WEIGHT * (z - self.level[k])
        worst = max(self.deviations().values())
        if not self.active:
            if worst > LIMIT and self.parts >= WARM_UP:
                self.active, self.calm = True, 0
                return "alarm"
            return None
        self.calm = self.calm + 1 if worst < RELEASE else 0
        if self.calm >= CALM_PARTS:
            self.active = False
            return "clear"
        return None

    def deviations(self) -> dict[str, float]:
        """Every running average in units of its own standard deviation."""
        # The variance of an EWMA grows from the first part on; early on the limit is tighter to match.
        seen = 1 - (1 - WEIGHT) ** (2 * max(self.parts, 1))
        sd = (WEIGHT / (2 - WEIGHT) * seen) ** 0.5
        return {k: abs(v) / sd for k, v in self.level.items()}

    def causes(self) -> list[str]:
        """The signals beyond the limit, worst first."""
        d = self.deviations()
        return [k for k in sorted(d, key=d.get, reverse=True) if d[k] > (RELEASE if self.active else LIMIT)]
