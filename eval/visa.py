"""The comparison with good parts, tried on real photographs: Amazon's VisA dataset (CC BY 4.0), twelve kinds of object.

    python -m eval.visa pcb1 pcb2     the two kinds the method was adapted on. Run them as often as you like
    python -m eval.visa candle        any other kind: once. A second run is refused, and so is uncommitted code
    python -m eval.visa               the table of everything measured so far

Only the comparison with good parts can be tried here. The network for known defects, the hole measurement and the
acceptance limits belong to the drawn plate. Two questions are asked of every kind of object: does "far from every
good part" mean anything on real pictures, and how many pictures of good parts does it take?

Needs VisA_20220922.tar (1.9 GB) from https://github.com/amazon-science/spot-diff in data/external/visa/.
Follows the dataset's own split (split_csv/1cls.csv): it learns from normal pictures only. Needs PyTorch.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import sys
import tarfile
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from eval.run_sealed import git
from inspection import registry
from inspection.anomaly import nearest
from inspection.metrics import share
from inspection.pipeline import session
from inspection.registry import RESULTS
from inspection.spec import PART, ROOT

TAR = ROOT / "data" / "external" / "visa" / "VisA_20220922.tar"
SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
OUT = RESULTS / "visa"
KINDS = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)
# Every choice below was made on these two. The other ten were not looked at before their one run.
ADAPTED_ON = ("pcb1", "pcb2")

# A picture is brought to twice the plate's size and read in 2 x 2 tiles: at the plate's own size, defects on a
# board shrink away. Its score is the mean distance of its 20 most unusual cells from every good cell.
TILES, CELLS = 2, 20
# The memory of good looks: cells drawn evenly from the good pictures, thinned to the most different ones.
POOL, BANK = 135_000, 6000
FALSE_ALARMS = 0.02
# How it does with only a few good pictures: so many, drawn at random, so many times.
FEW, REPEATS = (1, 5, 10, 20, 50, 100), 5


def check_archive():
    digest = hashlib.sha256()
    with open(TAR, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{TAR.name} is not the expected file")


def pictures(kind: str) -> dict:
    """{(split, label): pictures, all of one size} in the order of their names."""
    size = (PART.crop_px[0] * TILES, PART.crop_px[1] * TILES)
    with tarfile.open(TAR) as tar:
        rows = [r for r in csv.DictReader(io.TextIOWrapper(tar.extractfile("split_csv/1cls.csv"))) if r["object"] == kind]
        wanted = {r["image"]: (r["split"], r["label"]) for r in rows}
        out: dict = {}
        for member in tar:  # read straight from the archive: nothing from it is ever written to disk
            key = wanted.get(member.name)
            if key and member.isfile():
                with Image.open(tar.extractfile(member)) as img:
                    out.setdefault(key, {})[member.name] = np.asarray(img.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    return {k: np.stack([v[n] for n in sorted(v)]) for k, v in out.items()}


def reader(threads: int):
    """picture -> the features of all its cells, tile by tile, from the network the station uses."""
    net = session(registry.folder_of(registry.active_name()) / "features.onnx", threads)
    w, h = PART.crop_px

    def cells(picture: np.ndarray) -> np.ndarray:
        tiles = picture.reshape(TILES, h, TILES, w, 3).swapaxes(1, 2).reshape(-1, h, w, 3)
        out = net.run(None, {"crop": tiles})[0].astype(np.float32)
        return out.reshape(-1, out.shape[-1])

    return cells


def unusual(cells: np.ndarray, bank: np.ndarray, spots: int = CELLS) -> float:
    return float(np.sort(nearest(cells, bank))[-spots:].mean())


@dataclass
class Memory:
    bank: np.ndarray
    limit: float | None  # a picture that scores above it is flagged. None when one picture is all there is
    promise: float | None  # the share of good pictures to expect above the limit


def conformal(scores, aim: float) -> tuple[float, float]:
    """The limit that a new score of the same kind exceeds with probability ``aim`` at most, and the probability kept.

    With n scores, nothing better than 1 in n + 1 can be promised: then the limit is the highest score.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(scores) + 1) * (1 - aim))
    if rank > len(scores):
        return float(scores[-1]), 1 / (len(scores) + 1)
    return float(scores[rank - 1]), aim


def learn(cells, good: np.ndarray, seed: int) -> Memory:
    """Builds the memory from good pictures alone, and finds the limit without setting any of them aside.

    Each good picture is scored against the memory without its own cells, as a new picture would be. Holding a
    quarter back for the limit, as the first version did, wastes pictures and leaves the limit to 200 scores.
    """
    return remember([lambda p=p: cells(p) for p in good], np.arange(len(good)), seed)


def remember(readers, part: np.ndarray, seed: int = 0, spots: int = CELLS) -> Memory:
    """As ``learn``. ``readers`` give the cells of one picture each; pictures of the same ``part`` are left out together."""
    from training.bank import farthest  # needs PyTorch; the table and its tests do not

    rng = np.random.default_rng(seed)
    pool, owner = [], []
    for i, read in enumerate(readers):
        f = read()
        take = min(len(f), POOL // len(readers))
        pool.append(f[rng.choice(len(f), take, replace=False)])
        owner.append(np.full(take, part[i]))
    pool, owner = np.concatenate(pool), np.concatenate(owner)
    if len(pool) > BANK:
        keep = farthest(pool, BANK, seed)
        pool, owner = pool[keep], owner[keep]
    if len(readers) < 2:
        return Memory(pool, None, None)
    alone = [unusual(read(), pool[owner != part[i]], spots) for i, read in enumerate(readers)]
    return Memory(pool, *conformal(alone, FALSE_ALARMS))


def auroc(good, bad) -> float:
    """The chance that a bad one scores higher than a good one. A tie counts half, whatever order a sort leaves it in."""
    ranks = rankdata(np.concatenate([good, bad]))
    return float((ranks[len(good) :].sum() - len(bad) * (len(bad) + 1) / 2) / (len(good) * len(bad)))


def measure(kind: str, threads: int, say=print) -> dict:
    data = pictures(kind)
    say(kind, {"/".join(k): len(v) for k, v in data.items()})
    cells = reader(threads)
    normal = [cells(p) for p in data["test", "normal"]]
    anomalous = [cells(p) for p in data["test", "anomaly"]]

    def outcome(good: np.ndarray, seed: int) -> dict:
        memory = learn(cells, good, seed)
        fine = np.array([unusual(c, memory.bank) for c in normal])
        bad = np.array([unusual(c, memory.bank) for c in anomalous])
        out = {"good_pictures": len(good), "auroc": round(auroc(fine, bad), 4)}
        if memory.limit is not None:
            out["noticed"], out["flagged"] = int((bad > memory.limit).sum()), int((fine > memory.limit).sum())
            out["promise"] = round(memory.promise, 4)
        say(kind, out)
        return out

    train = data["train", "normal"]
    whole = outcome(train, 0)
    result = {
        "dataset": "VisA", "kind": kind, "license": "CC BY 4.0", "adapted_on_this_kind": kind in ADAPTED_ON,
        "method": {"picture_px": [PART.crop_px[0] * TILES, PART.crop_px[1] * TILES], "tiles": TILES * TILES, "cells_in_score": CELLS,
                   "memory": BANK, "network": "resnet18 stages 1 to 3, unchanged", "aimed_at_false_alarms": FALSE_ALARMS},
        "test_pictures": {"normal": len(normal), "anomalous": len(anomalous)},
        "all_good_pictures": {
            "good_pictures": len(train), "auroc": whole["auroc"], "promise": whole["promise"],
            "noticed": share(whole["noticed"], len(anomalous)), "flagged": share(whole["flagged"], len(normal)),
        },
        "few_good_pictures": [],
    }  # fmt: skip
    for k in FEW:
        runs = [outcome(train[np.random.default_rng([k, r]).choice(len(train), k, replace=False)], r) for r in range(REPEATS)]
        result["few_good_pictures"].append(
            {"good_pictures": k, "runs": [{a: b for a, b in r.items() if a != "good_pictures"} for r in runs]}
        )
    return result


def table() -> str:
    """What the result files hold, as the README shows it."""
    found = [json.loads((OUT / f"{k}.json").read_text()) for k in KINDS if (OUT / f"{k}.json").exists()]
    lines = ["| Object | Good pictures | AUROC | Defective noticed | Normal flagged |", "|---|---|---|---|---|"]
    for group in (False, True):
        rows = [r for r in found if r["adapted_on_this_kind"] == group]
        for r in rows:
            a = r["all_good_pictures"]
            lines.append(
                f"| {r['kind']} | {a['good_pictures']} | {a['auroc']:.3f} | {a['noticed']['count']} of {a['noticed']['of']} "
                f"| {a['flagged']['count']} of {a['flagged']['of']} |"
            )
        if rows:
            noticed = share(
                sum(r["all_good_pictures"]["noticed"]["count"] for r in rows), sum(r["test_pictures"]["anomalous"] for r in rows)
            )
            flagged = share(
                sum(r["all_good_pictures"]["flagged"]["count"] for r in rows), sum(r["test_pictures"]["normal"] for r in rows)
            )
            mean = np.mean([r["all_good_pictures"]["auroc"] for r in rows])
            name = "The two it was adapted on" if group else f"**The {len(rows)} it had not seen**"
            lines.append(
                f"| {name} | | {mean:.3f} | {noticed['count']} of {noticed['of']} ({noticed['share']:.1%}) "
                f"| {flagged['count']} of {flagged['of']} ({flagged['share']:.1%}) |"
            )
    lines += [
        "",
        "| Good pictures | AUROC | Defective noticed | Middle half of the runs | Normal flagged | Promised at most |",
        "|---|---|---|---|---|---|",
    ]
    rows = [r for r in found if not r["adapted_on_this_kind"]]
    for i, k in enumerate(FEW if rows else ()):
        runs = [run for r in rows for run in r["few_good_pictures"][i]["runs"]]
        line = f"| {k} | {np.mean([x['auroc'] for x in runs]):.3f} |"
        if "noticed" in runs[0]:
            bad = sum(r["test_pictures"]["anomalous"] for r in rows) * REPEATS
            fine = sum(r["test_pictures"]["normal"] for r in rows) * REPEATS
            low, high = np.percentile(
                [x["noticed"] / r["test_pictures"]["anomalous"] for r in rows for x in r["few_good_pictures"][i]["runs"]],
                [25, 75],
            )
            line += f" {sum(x['noticed'] for x in runs) / bad:.0%} | {low:.0%} to {high:.0%} | {sum(x['flagged'] for x in runs) / fine:.1%} | {runs[0]['promise']:.1%} |"
        else:
            line += " no limit can be set | | | |"
        lines.append(line)
    return "\n".join(lines)


def main():
    kinds = sys.argv[1:]
    if not kinds:
        print(table())
        return
    if unknown := [k for k in kinds if k not in KINDS]:
        raise SystemExit(f"No such kind in VisA: {', '.join(unknown)}")
    once = [k for k in kinds if k not in ADAPTED_ON]
    if done := [k for k in once if (OUT / f"{k}.json").exists()]:
        raise SystemExit(f"{', '.join(done)}: already measured. A kind the method was not adapted on is run once.")
    changed = [line for line in git("status", "--porcelain").splitlines() if "eval/results/visa/" not in line]
    if once and changed:
        raise SystemExit("There are uncommitted changes. Commit first, so that the result belongs to a known state.")
    check_archive()
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        result = measure(kind, int(os.environ.get("VISA_THREADS", "8")), say=lambda *a: print(*a, flush=True))
        result |= {"commit": git("rev-parse", "--short", "HEAD"), "run_at": datetime.now(UTC).isoformat(timespec="seconds")}
        (OUT / f"{kind}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
