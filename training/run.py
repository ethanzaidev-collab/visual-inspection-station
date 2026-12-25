"""One command from the splits to a calibrated, exported model:

    python -m training.run --name v1

Settings come from config/training.json; --set changes one of its sections. The result is a folder
under models/ (see inspection/registry.py). The model is not put in use: that is a separate step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import torch

from inspection import registry
from inspection.pipeline import session
from inspection.spec import PART, ROOT
from synth.dataset import SPLIT_DIR
from training import bank, calibrate, features, segmenter
from training.cache import load_split


def manifest_hash(split):
    return hashlib.sha256((SPLIT_DIR / f"{split}.csv").read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--settings", default="full", help="a section of config/training.json")
    ap.add_argument("--out", type=Path, default=registry.MODELS)
    args = ap.parse_args()
    if not registry.NAME.fullmatch(args.name):
        ap.error("the name may hold lower-case letters, digits, dots and dashes")
    cfg = json.loads((ROOT / "config" / "training.json").read_text())[args.settings]
    folder = args.out / args.name
    if folder.exists():
        ap.error(f"{folder} already exists: a registered model is never overwritten")
    work = args.out / f".{args.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    torch.set_num_threads(cfg.get("threads") or torch.get_num_threads())
    t0, log = time.perf_counter(), []

    def say(entry):
        log.append(entry)
        print(json.dumps(entry), flush=True)

    crops, masks, rows = load_split(cfg["train_split"])
    net, history = segmenter.train(crops, masks, log=say, seed=cfg["seed"], **cfg["segmenter"])
    segmenter.export(net, work / "segmenter.onnx", crops.shape[1:3])
    say({"step": "segmenter", "seconds": round(time.perf_counter() - t0)})

    t1 = time.perf_counter()
    if cfg["features"]["reuse_active"]:
        # CI has no pretrained weights to download: it takes the extractor the active model carries.
        shutil.copy(registry.folder_of(registry.active_name()) / "features.onnx", work / "features.onnx")
    else:
        features.export(work / "features.onnx")
    net_f = session(work / "features.onnx", torch.get_num_threads())
    made = bank.build(
        lambda x: net_f.run(None, {"crop": x})[0], crops, masks, rows, size=cfg["features"]["bank_size"], seed=cfg["seed"]
    )
    made.save(work / "bank.npz")
    say({"step": "bank", "seconds": round(time.perf_counter() - t1)})

    t2 = time.perf_counter()
    registry.write_card(work, {})
    splits = cfg["calibration_splits"]
    val, seen = calibrate.collect(work, splits, calibrate.OPEN)
    thresholds = calibrate.choose(val, seen)
    # The holes were measured without the bias correction the thresholds now carry: apply it.
    for e in seen:
        for h in e.located.holes:
            if h.diameter_mm is not None:
                h.diameter_mm -= thresholds.hole_bias_mm
    result = calibrate.report(val, seen, work, thresholds)
    say({"step": "calibration", "seconds": round(time.perf_counter() - t2)})
    proxy = None
    if cfg.get("proxy_split"):
        # Three made-up kinds of "something new", to watch the anomaly check. Nothing is tuned on the sealed kinds.
        proxy = calibrate.report(*calibrate.collect(work, [cfg["proxy_split"]], thresholds), work, thresholds)["per_defect"]

    (work / "thresholds.json").write_text(json.dumps(thresholds.as_dict(), indent=2) + "\n")
    registry.write_card(
        work,
        {
            "name": args.name,
            "part": PART.name,
            "trained_on": {"split": cfg["train_split"], "manifest_sha256": manifest_hash(cfg["train_split"]), "parts": len(rows)},
            "calibrated_on": {
                "splits": splits,
                "manifest_sha256": [manifest_hash(s) for s in splits],
                "budget": calibrate.BUDGET,
            },
            "settings": cfg,
            "features": features.SOURCE,
            "validation": result,
            "unknown_stand_ins": proxy,
            "training_log": log,
            "built_with": {p: version(p) for p in ("torch", "numpy", "scipy", "onnxruntime", "pillow")}
            | {"python": platform.python_version()},
        },
    )
    work.rename(folder)
    print(json.dumps({"thresholds": thresholds.as_dict(), "validation": result, "unknown_stand_ins": proxy}, indent=2))


if __name__ == "__main__":
    main()
