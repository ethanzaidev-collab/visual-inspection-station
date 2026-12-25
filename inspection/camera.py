"""Stands in for the camera above the belt: draws a new part every few seconds and hands it to the station.

It only exists in the demo. It knows what it drew and tells nobody: the station sees pixels, like it
would from a real camera, through the same function that serves the HTTP interface.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import numpy as np

from inspection.spec import PART, ROOT
from inspection.station import Station
from synth.render import Camera, render

SETTINGS = json.loads((ROOT / "config" / "camera.json").read_text())
SEED = 7070
AT_LIMIT = "scratch_at_limit"
KINDS = ("good", AT_LIMIT, *SETTINGS["known_defects"], *SETTINGS["unknown_defects"])


class SimulatedCamera:
    def __init__(self, station: Station, takt: float | None = None):
        self.station = station
        self.takt = takt or SETTINGS["takt_seconds"]
        self.running = self.dim = self.moved = False
        self._asked: list[str] = []
        self._number = self._already_drawn()
        self._wake, self._stop = threading.Event(), False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _already_drawn(self) -> int:
        last = self.station.store.recent(limit=1)
        return last[0]["id"] if last else 0

    def state(self) -> dict:
        return {"running": self.running, "dim": self.dim, "moved": self.moved, "takt": self.takt, "kinds": KINDS}

    def set(self, *, running=None, dim=None, moved=None):
        for name, value in (("running", running), ("dim", dim), ("moved", moved)):
            if value is not None:
                setattr(self, name, value)
        self._wake.set()

    def ask_for(self, kind: str):
        """The next part shows this. For showing somebody what the station does with it."""
        if kind not in KINDS:
            raise ValueError("unknown kind of part")
        self._asked = [*self._asked, kind][-5:]

    def draw(self, n: int) -> np.ndarray:
        rng = np.random.default_rng([SEED, n])
        if self._asked:
            kind = self._asked.pop(0)
        elif rng.random() < SETTINGS["good_share"]:
            kind = "good"
        else:
            unknown = rng.random() < SETTINGS["unknown_share_of_defects"]
            kind = str(rng.choice(SETTINGS["unknown_defects" if unknown else "known_defects"]))
        cam = Camera(
            shift_px=tuple(SETTINGS["moved_px"]) if self.moved else (0, 0),
            rotation_deg=SETTINGS["moved_degrees"] if self.moved else 0.0,
            light=SETTINGS["dim_light"] if self.dim else 1.0,
        )
        if kind == AT_LIMIT:
            return render("scratch", [SEED, n, 1], cam, scratch_mm=PART.acceptance["scratch_length_mm"]).image
        return render(kind, [SEED, n, 1], cam).image

    def _run(self):
        while not self._stop:
            if not self.running:
                self._wake.wait()
                self._wake.clear()
                continue
            began = time.monotonic()
            self._number += 1
            try:
                self.station.receive_pixels(self.draw(self._number), "camera")
            except Exception as e:  # one bad frame must not stop the line
                print(f"camera: part {self._number} was not inspected: {e!r}", file=sys.stderr, flush=True)
            self._wake.wait(max(0.0, self.takt - (time.monotonic() - began)))
            self._wake.clear()

    def close(self):
        self._stop, self.running = True, False
        self._wake.set()
        self._thread.join(5)
