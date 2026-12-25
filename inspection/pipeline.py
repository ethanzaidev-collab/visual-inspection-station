"""One picture in, one verdict out."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from inspection import registry
from inspection.anomaly import TONE_REACH, AnomalyScores, Bank, marked_cells
from inspection.decision import Decision, OperatingPoint, Thresholds, cannot_inspect, decide, not_judged
from inspection.drift import picture_stats, unusable
from inspection.locate import Located, PartNotFound, locate
from inspection.regions import CLASSES, Region, find_regions

MARKS = [CLASSES.index("scratch"), CLASSES.index("stain")]
CALIBRATED = OperatingPoint()
STAIN = [CLASSES.index("stain")]


def session(path: Path, threads: int) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


@dataclass
class Evidence:
    """Everything measured on one part, before any threshold is applied."""

    located: Located
    regions: list[Region]
    anomaly: AnomalyScores
    stats: dict[str, float]


@dataclass
class Result:
    decision: Decision
    evidence: Evidence | None
    milliseconds: dict[str, float] = field(default_factory=dict)


class Inspector:
    def __init__(self, folder: Path, thresholds: Thresholds | None = None, threads: int | None = None, verify: bool = True):
        # Only the training code passes verify=False, for a model that has no card yet.
        self.card = registry.verified_card(folder) if verify else {}
        self.name = folder.name
        self.thresholds = thresholds or Thresholds.from_dict(json.loads((folder / "thresholds.json").read_text()))
        n = threads or int(os.environ.get("INSPECT_THREADS", "0")) or min(8, os.cpu_count() or 1)
        self.threads = n
        self.reference = json.loads((folder / "reference.json").read_text()) if (folder / "reference.json").exists() else None
        self._segmenter = session(folder / "segmenter.onnx", n)
        self._features = session(folder / "features.onnx", n)
        self._bank = Bank.load(folder / "bank.npz")

    @classmethod
    def active(cls, **kw) -> Inspector:
        return cls(registry.folder_of(registry.active_name()), **kw)

    def examine(self, image: np.ndarray) -> tuple[Evidence, dict[str, float]]:
        """Raises PartNotFound when there is no plate to examine."""
        t = [time.perf_counter()]
        found = locate(image, bias_mm=self.thresholds.hole_bias_mm)
        t.append(time.perf_counter())
        crop = found.crop[None]
        maps = self._segmenter.run(None, {"crop": crop})[0][0]
        regions = find_regions(maps)
        t.append(time.perf_counter())
        feats = self._features.run(None, {"crop": crop})[0][0]
        grid = feats.shape[:2]
        scores = self._bank.score(feats, marked_cells(maps[MARKS], grid), found.crop, marked_cells(maps[STAIN], grid, TONE_REACH))
        t.append(time.perf_counter())
        steps = dict(zip(("locate", "known_defects", "anomaly"), np.diff(t) * 1000, strict=True))
        return Evidence(found, regions, scores, picture_stats(image, found, scores.typical)), steps

    def judge(self, ev: Evidence, point: OperatingPoint = CALIBRATED) -> Decision:
        fault = self.fault(ev)
        return not_judged(fault) if fault else decide(ev.regions, ev.located.holes, ev.anomaly, self.thresholds.at(point))

    def fault(self, ev: Evidence) -> str | None:
        return unusable(ev.stats, self.reference) if self.reference else None

    def inspect(self, image: np.ndarray, point: OperatingPoint = CALIBRATED) -> Result:
        t0 = time.perf_counter()
        try:
            ev, steps = self.examine(image)
            decision = self.judge(ev, point)
        except PartNotFound as e:
            ev, steps, decision = None, {}, cannot_inspect(str(e))
        steps["total"] = (time.perf_counter() - t0) * 1000
        return Result(decision, ev, {k: round(float(v), 1) for k, v in steps.items()})
