"""One command from the splits to a calibrated, exported model:

    python -m training.run --name v2

Settings come from config/training.json. The result is a folder under models/ (see
inspection/registry.py). The model is not put in use: that is a separate step.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from inspection import registry
from inspection.pipeline import session
from inspection.spec import ROOT
from training import bank, features, segmenter
from training.build import Build, manifest_hash, summary
from training.cache import load_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--settings", default="full", help="a section of config/training.json")
    ap.add_argument("--out", type=Path, default=registry.MODELS)
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "training.json").read_text())[args.settings]
    build = Build(args.out, args.name, cfg)

    train_split = cfg["splits"]["train"]
    crops, masks, rows = load_split(train_split)
    net, _ = segmenter.train(crops, masks, log=build.say, seed=cfg["seed"], **cfg["segmenter"])
    build.save_segmenter(net, crops.shape[1:3])

    if cfg["reuse_active_features"]:
        # CI has no pretrained weights to download: it takes the extractor the active model carries.
        shutil.copy(registry.folder_of(registry.active_name()) / "features.onnx", build.work / "features.onnx")
    else:
        features.export(build.work / "features.onnx")
    net_f = session(build.work / "features.onnx", torch.get_num_threads())
    made = bank.build(lambda x: net_f.run(None, {"crop": x})[0], crops, masks, rows, size=cfg["bank_size"], seed=cfg["seed"])
    made.save(build.work / "bank.npz")
    build.step("bank")

    card = build.finish(
        trained_on={"split": train_split, "manifest_sha256": manifest_hash(train_split), "parts": len(rows)},
        features=features.SOURCE,
    )
    print(summary(card))


if __name__ == "__main__":
    main()
