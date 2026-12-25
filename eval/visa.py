"""The anomaly check on real photographs: circuit boards from Amazon's VisA dataset (CC BY 4.0).

    python -m eval.visa pcb2        used while adapting the method to boards that are not straightened
    python -m eval.visa pcb1        the one that is reported, run once with the settings found on pcb2

Only the comparison with good parts can be tried here. The network for known defects, the hole measurement
and the acceptance limits belong to the drawn plate. The question is a narrow one: does "far from every good
part" mean anything on real pictures?

Needs VisA_20220922.tar (1.9 GB) from https://github.com/amazon-science/spot-diff in data/external/visa/.
Follows the dataset's own split (split_csv/1cls.csv): training on normal boards only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tarfile

import numpy as np
from PIL import Image

from inspection import registry
from inspection.anomaly import nearest
from inspection.metrics import share
from inspection.pipeline import session
from inspection.registry import RESULTS
from inspection.spec import PART, ROOT
from training.bank import coreset

TAR = ROOT / "data" / "external" / "visa" / "VisA_20220922.tar"
SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
BANK, PER_PICTURE, FALSE_ALARMS = 6000, 200, 0.02
# Found on pcb2. At the plate's own picture size, defects on a board shrink away: 49 of 100 were noticed.
# Twice that size, in 2 x 2 tiles, and the mean of the 20 most unusual cells: 76 of 100.
TILES, CELLS = 2, 20


def pictures(board: str):
    """{(split, label): [H x W x 3 crops]} in the order of the dataset's list."""
    with tarfile.open(TAR) as tar:
        rows = [r for r in csv.DictReader(io.TextIOWrapper(tar.extractfile("split_csv/1cls.csv"))) if r["object"] == board]
        wanted = {r["image"]: (r["split"], r["label"]) for r in rows}
        out: dict = {}
        for member in tar:  # read straight from the archive: nothing from it is ever written to disk
            key = wanted.get(member.name)
            if key and member.isfile():
                with Image.open(tar.extractfile(member)) as img:
                    small = img.convert("RGB").resize(
                        (PART.crop_px[0] * TILES, PART.crop_px[1] * TILES), Image.Resampling.LANCZOS
                    )
                out.setdefault(key, {})[member.name] = np.asarray(small)
    return {k: np.stack([v[n] for n in sorted(v)]) for k, v in out.items()}


def auroc(good, bad) -> float:
    ranks = np.concatenate([good, bad]).argsort().argsort()
    return float((ranks[len(good) :].sum() - len(bad) * (len(bad) - 1) / 2) / (len(good) * len(bad)))


def main():
    board = sys.argv[1]
    digest = hashlib.sha256()
    with open(TAR, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{TAR.name} is not the expected file")
    data = pictures(board)
    print({"/".join(k): len(v) for k, v in data.items()}, flush=True)
    net = session(registry.folder_of(registry.active_name()) / "features.onnx", 16)

    def features(picture):
        """All cells of one picture, tile by tile."""
        w, h = PART.crop_px
        tiles = picture.reshape(TILES, h, TILES, w, 3).swapaxes(1, 2).reshape(-1, h, w, 3)
        out = net.run(None, {"crop": tiles})[0].astype(np.float32)
        return out.reshape(-1, out.shape[-1])

    rng = np.random.default_rng(0)
    train = data["train", "normal"]
    order = rng.permutation(len(train))
    held, used = order[: len(order) // 4], order[len(order) // 4 :]
    seen = (features(train[i]) for i in used)
    bank = coreset(np.concatenate([f[rng.choice(len(f), PER_PICTURE, replace=False)] for f in seen]), BANK)

    def score(crops):
        return np.array([np.sort(nearest(features(x), bank))[-CELLS:].mean() for x in crops])

    limit = float(np.quantile(score(train[held]), 1 - FALSE_ALARMS))
    good, bad = score(data["test", "normal"]), score(data["test", "anomaly"])
    result = {
        "dataset": f"VisA {board}", "license": "CC BY 4.0", "network": "resnet18 stages 1 to 3, unchanged", "trained_on_normal": len(used),
        "limit_chosen_on_held_back_normal": len(held), "aimed_at_false_alarms": FALSE_ALARMS, "auroc": round(auroc(good, bad), 4),
        "defective_boards_noticed": share(int((bad >= limit).sum()), len(bad)), "normal_boards_flagged": share(int((good >= limit).sum()), len(good)),
    }  # fmt: skip
    print(json.dumps(result, indent=1))
    if board == "pcb1":
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "visa-pcb1.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
