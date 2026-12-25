"""The fixed splits. A split is a list of seeds plus the hash of the picture each seed must give.

The pictures themselves are never stored: they are drawn again from the seed when needed, and the
hash shows that they are the same ones. ``python -m synth.dataset`` writes the manifests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from inspection.spec import ROOT
from synth.render import KNOWN_DEFECTS, PROXY_DEFECTS, UNSEEN_DEFECTS, render

DATASET_SEED = 20261225
SPLIT_DIR = ROOT / "data" / "splits"
SPLIT_INDEX = {"train": 1, "val": 2, "test": 3, "tiny": 4, "val_proxy": 5, "gate": 6}
KINDS = ("good", *KNOWN_DEFECTS, *UNSEEN_DEFECTS, *PROXY_DEFECTS)
COUNTS = {
    "train": {"good": 2000, **dict.fromkeys(KNOWN_DEFECTS, 300)},
    "val": {"good": 1000, **dict.fromkeys(KNOWN_DEFECTS, 150)},
    "test": {"good": 3000, **dict.fromkeys(KNOWN_DEFECTS, 400), **dict.fromkeys(UNSEEN_DEFECTS, 150)},
    "val_proxy": dict.fromkeys(PROXY_DEFECTS, 100),
    # Old and new models are compared here before a new one may be used. It is a split of its own, so
    # that retraining can be repeated without ever opening the test split.
    "gate": {"good": 600, **dict.fromkeys(KNOWN_DEFECTS, 60), **dict.fromkeys(PROXY_DEFECTS, 40)},
    # A handful of parts for CI, which has to run the whole pipeline in a minute or two.
    "tiny": {"good": 24, **dict.fromkeys(KNOWN_DEFECTS, 6)},
}


def seed_of(split: str, kind: str, i: int) -> list[int]:
    return [DATASET_SEED, SPLIT_INDEX[split], KINDS.index(kind), i]


def pixel_hash(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _row(split, item):
    kind, i = item
    r = render(kind, seed_of(split, kind, i))
    return [f"{split}-{kind}-{i:04d}", kind, r.label, json.dumps(r.truth, separators=(",", ":")), pixel_hash(r.image)]


def pool(**options) -> ProcessPoolExecutor:
    """Half as many processes as the machine has threads, each doing its sums on one thread.

    Left alone, every process starts a full set of numerics threads and they all wait for each other.
    """
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    return ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2), **options)


def items(split: str):
    return [(kind, i) for kind, n in COUNTS[split].items() for i in range(n)]


def write_manifest(split: str):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with pool() as p:
        rows = list(p.map(partial(_row, split), items(split), chunksize=8))
    with open(SPLIT_DIR / f"{split}.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "kind", "label", "truth", "pixels_sha256"])
        out.writerows(rows)
    return len(rows)


def read_manifest(split: str) -> list[dict]:
    with open(SPLIT_DIR / f"{split}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["truth"] = json.loads(r["truth"])
        r["seed"] = seed_of(split, r["kind"], int(r["id"].rsplit("-", 1)[1]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("splits", nargs="*", default=list(COUNTS))
    for split in ap.parse_args().splits:
        print(split, write_manifest(split), flush=True)


if __name__ == "__main__":
    main()
