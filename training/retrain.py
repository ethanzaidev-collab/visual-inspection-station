"""Makes a new model from the one in use and the parts people have reviewed since:

    python -m training.retrain --base models/v1 --name v2 --reviewed reviewed/ --out var/models

``reviewed/reviewed.json`` lists {"image", "good", "kind", "box"}; the pictures lie next to it.

What a reviewed part teaches:
* a released part: its look joins the bank of good parts, so the anomaly check stops asking about it
* a confirmed scratch, stain or chip: what the network faintly saw there becomes a training mask of
  the class the person named
* any other confirmed defect: nothing. It stays on record, but without a mask there is nothing to learn from

The result still has to get past inspection/gate.py before it can be used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from inspection import registry
from inspection.anomaly import Bank, marked_cells
from inspection.imaging import read_image
from inspection.locate import PartNotFound, locate
from inspection.pipeline import MARKS, session
from inspection.regions import CLASSES
from inspection.spec import ROOT
from training import bank, segmenter
from training.build import Build, manifest_hash, summary
from training.cache import load_split

FAINT = 0.3  # inside the marked box, what the old network saw this strongly counts as the defect


def mask_from_review(maps: np.ndarray, item: dict) -> np.ndarray | None:
    """Training planes for a reviewed part, or None if there is nothing to train on. ``maps``: C x H x W."""
    planes = maps > 0.5
    if item["good"]:
        return planes
    if item["kind"] not in CLASSES or not item.get("box"):
        return None
    x0, y0, x1, y1 = (v // 2 for v in item["box"])
    where = np.zeros(maps.shape[1:], bool)
    where[max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2] = True
    defect = where & (maps.max(0) > FAINT)
    if defect.sum() < 3:
        return None
    planes[:, where] = False
    planes[CLASSES.index(item["kind"])] |= defect
    return planes


def load_reviewed(folder: Path, seg) -> tuple[np.ndarray, list, list[dict]]:
    items = json.loads((folder / "reviewed.json").read_text())
    crops, masks, used = [], [], []
    for item in items:
        data = (folder / Path(item["image"]).name).read_bytes()
        try:
            crop = locate(read_image(data)[0]).crop
        except PartNotFound:
            continue
        maps = seg.run(None, {"crop": crop[None]})[0][0]
        crops.append(crop)
        masks.append((mask_from_review(maps, item), marked_cells(maps[MARKS], (42, 56))))
        used.append(item)
    return np.stack(crops) if crops else np.zeros((0, 336, 448, 3), np.uint8), masks, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reviewed", type=Path, required=True)
    ap.add_argument("--settings", default="retrain")
    ap.add_argument("--out", type=Path, default=registry.MODELS)
    args = ap.parse_args()
    base = registry.verified_card(args.base)
    cfg = json.loads((ROOT / "config" / "training.json").read_text())[args.settings]
    build = Build(args.out, args.name, cfg)

    seg = session(args.base / "segmenter.onnx", torch.get_num_threads())
    new, new_masks, items = load_reviewed(args.reviewed, seg)
    released = [i for i, it in enumerate(items) if it["good"]]
    lessons = [i for i, (m, _) in enumerate(new_masks) if m is not None]
    crops, masks, _ = load_split(cfg["splits"]["train"])
    rng = np.random.default_rng(cfg["seed"])
    some = np.sort(rng.choice(len(crops), min(cfg["parts_from_train"], len(crops)), replace=False))
    crops, masks = crops[some], masks[some]
    if lessons:
        again = np.repeat(lessons, cfg["repeat_reviewed"])
        crops = np.concatenate([crops, new[again]])
        masks = np.concatenate([masks, np.stack([new_masks[i][0] for i in again])])
    build.say({"step": "reviewed parts", "read": len(items), "released": len(released), "with a mask": len(lessons)})
    build.step("data")

    start = load_file(args.base / "segmenter.safetensors")
    options = {**cfg["segmenter"], "width": start["d1.0.weight"].shape[0]}
    net, _ = segmenter.train(crops, masks, log=build.say, seed=cfg["seed"], start=start, **options)
    build.save_segmenter(net, crops.shape[1:3])

    shutil.copy(args.base / "features.onnx", build.work / "features.onnx")
    made = Bank.load(args.base / "bank.npz")
    if released:
        net_f = session(build.work / "features.onnx", torch.get_num_threads())
        marked = [new_masks[i][1] for i in released]
        added = bank.extend(
            made, lambda x: net_f.run(None, {"crop": x})[0], new[released], marked, size=cfg["extra_bank_cells"], seed=cfg["seed"]
        )
        build.say({"step": "good looks added", "cells": added})
    made.save(build.work / "bank.npz")
    build.step("bank")

    card = build.finish(
        parent=args.base.name,
        trained_on={
            "split": cfg["splits"]["train"], "manifest_sha256": manifest_hash(cfg["splits"]["train"]), "parts": len(some),
            "reviewed": len(items), "reviewed_released": len(released), "reviewed_with_mask": len(lessons),
            "reviewed_sha256": hashlib.sha256((args.reviewed / "reviewed.json").read_bytes()).hexdigest(),
        },
        features=base["features"],
    )  # fmt: skip
    print(summary(card))


if __name__ == "__main__":
    main()
