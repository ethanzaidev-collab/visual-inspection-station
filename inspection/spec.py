"""The drawing of the part and its acceptance limits, read from config/part.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Hole:
    x: float
    y: float
    diameter: float


@dataclass(frozen=True)
class Part:
    name: str
    px_per_mm: float
    frame_px: tuple[int, int]
    crop_px: tuple[int, int]
    width: float
    height: float
    corner_radius: float
    holes: dict[str, Hole]
    acceptance: dict[str, float]


def load_part(path: Path | None = None) -> Part:
    raw = json.loads((path or ROOT / "config" / "part.json").read_text())
    plate = raw["plate_mm"]
    return Part(
        name=raw["part"],
        px_per_mm=float(raw["px_per_mm"]),
        frame_px=tuple(raw["frame_px"]),
        crop_px=tuple(raw["crop_px"]),
        width=plate["width"],
        height=plate["height"],
        corner_radius=plate["corner_radius"],
        holes={k: Hole(**v) for k, v in raw["holes_mm"].items()},
        acceptance=raw["acceptance"],
    )


PART = load_part()
