"""The steps shared by a first training and a retraining: from a trained network to a registered model."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import save_file

from inspection import gate, registry
from inspection.decision import OperatingPoint
from inspection.drift import reference
from inspection.spec import PART
from synth.dataset import SPLIT_DIR
from training import calibrate, segmenter


def manifest_hash(split):
    return hashlib.sha256((SPLIT_DIR / f"{split}.csv").read_bytes()).hexdigest()


class Build:
    """A model in the making. It only gets its final name once every file is there."""

    def __init__(self, out: Path, name: str, cfg: dict):
        if not registry.NAME.fullmatch(name):
            raise SystemExit("the name may hold lower-case letters, digits, dots and dashes")
        self.folder, self.name, self.cfg, self.log = out / name, name, cfg, []
        if self.folder.exists():
            raise SystemExit(f"{self.folder} already exists: a registered model is never overwritten")
        self.work = out / f".{name}.partial"
        shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True)
        torch.set_num_threads(cfg.get("threads") or torch.get_num_threads())
        self.clock = time.perf_counter()

    def say(self, entry):
        self.log.append(entry)
        print(json.dumps(entry), flush=True)

    def step(self, name):
        now = time.perf_counter()
        self.say({"step": name, "seconds": round(now - self.clock)})
        self.clock = now

    def save_segmenter(self, net, crop_hw):
        segmenter.export(net, self.work / "segmenter.onnx", crop_hw)
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, self.work / "segmenter.safetensors")
        self.step("segmenter")

    def finish(self, **card):
        """Calibrates, measures the stored splits and registers the model."""
        work, splits = self.work, self.cfg["splits"]
        rows, seen = calibrate.collect(work, splits["val"], calibrate.OPEN)
        thresholds = calibrate.choose(rows, seen)
        # The holes were measured without the bias correction the thresholds now carry: apply it.
        for e in seen:
            for h in e.located.holes:
                if h.diameter_mm is not None:
                    h.diameter_mm -= thresholds.hole_bias_mm
        (work / "thresholds.json").write_text(json.dumps(thresholds.as_dict(), indent=2) + "\n")
        (work / "reference.json").write_text(json.dumps(reference([e.stats for e in seen]), indent=2) + "\n")
        calibrate.keep(work / "seen-val.json.gz", rows, seen)
        for name in ("proxy", "gate"):
            calibrate.keep(work / f"seen-{name}.json.gz", *calibrate.collect(work, splits[name], thresholds))
        self.step("calibration")
        registry.write_card(
            work,
            {
                "name": self.name,
                "part": PART.name,
                **card,
                "calibrated_on": {
                    "split": splits["val"], "manifest_sha256": manifest_hash(splits["val"]), "budget": calibrate.BUDGET,
                },
                "settings": self.cfg,
                "validation": gate.measure(work, "val", OperatingPoint())[0],
                "unknown_stand_ins": gate.measure(work, "proxy", OperatingPoint())[0]["unknown_passed"],
                "training_log": self.log,
                "built_with": {p: version(p) for p in ("torch", "numpy", "scipy", "onnxruntime", "pillow")}
                | {"python": platform.python_version()},
            },
        )  # fmt: skip
        self.work.rename(self.folder)
        return registry.card_of(self.folder)


def summary(card) -> str:
    v = card["validation"]
    lines = [
        f"{k}: {v[k]['count']} of {v[k]['of']}"
        for k in ("missed_defects", "false_rejects", "good_to_review", "defective_to_review")
    ]
    u = card["unknown_stand_ins"]
    return "\n".join([*lines, f"unknown stand-ins passed: {u['count']} of {u['of']}"])
