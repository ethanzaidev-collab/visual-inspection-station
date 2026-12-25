"""Model versions on disk. Each is a folder with its files, and a card saying what they are.

model.json              data version, settings, metrics, and the hash of every other file
segmenter.onnx          marks known defects; segmenter.safetensors holds the same weights for retraining
features.onnx, bank.npz the anomaly check
thresholds.json         calibrated rules
reference.json          what normal pictures look like, for drift monitoring
seen-*.json.gz          what the model measured on every part of a split

Versions that come with the repository are in models/. Those trained at a station are in its data folder.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

from inspection.spec import ROOT

MODELS = ROOT / "models"
RESULTS = ROOT / "eval" / "results"
SPLITS = ("val", "proxy", "gate")
FILES = (
    "segmenter.onnx", "segmenter.safetensors", "features.onnx", "bank.npz", "thresholds.json", "reference.json",
    *(f"seen-{s}.json.gz" for s in SPLITS),
)  # fmt: skip
NAME = re.compile(r"[a-z0-9][a-z0-9.-]{0,39}")


class ModelError(RuntimeError):
    pass


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_card(folder: Path, card: dict):
    card = {**card, "files": {f: {"sha256": file_hash(folder / f), "bytes": (folder / f).stat().st_size} for f in FILES}}
    (folder / "model.json").write_text(json.dumps(card, indent=2) + "\n")


def folder_of(name: str, *roots: Path) -> Path:
    if not NAME.fullmatch(name):
        raise ModelError("not a model name")
    for root in roots or (MODELS,):
        if (root / name / "model.json").is_file():
            return root / name
    raise ModelError(f"there is no model called {name}")


def names(*roots: Path) -> list[str]:
    found = {p.parent.name for root in roots or (MODELS,) for p in root.glob("*/model.json")}
    return sorted(
        (n for n in found if NAME.fullmatch(n)), key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)]
    )


def active_name(root: Path = MODELS) -> str:
    return json.loads((root / "active.json").read_text())["model"]


def card_of(folder: Path) -> dict:
    return json.loads((folder / "model.json").read_text())


def verified_card(folder: Path) -> dict:
    """The card, after checking that every file is the one the card describes."""
    card = card_of(folder)
    for f in FILES:
        if not (folder / f).is_file() or file_hash(folder / f) != card["files"][f]["sha256"]:
            raise ModelError(f"{f} of model {folder.name} is not the file that was registered")
    return card


def seen(folder: Path, split: str) -> list[dict]:
    """What the model measured on a split: a list of {id, kind, evidence}."""
    if split not in SPLITS:
        raise ModelError("not a stored split")
    return json.loads(gzip.decompress((folder / f"seen-{split}.json.gz").read_bytes()))


def model_hash(folder: Path) -> str:
    """One hash for all files of a model."""
    return hashlib.sha256("".join(file_hash(folder / f) for f in FILES).encode()).hexdigest()


def tested(folder: Path) -> list[dict] | None:
    """What this very model measured in its one run on the sealed test split, if it had one."""
    summary = RESULTS / f"test-{folder.name}.json"
    if not summary.is_file() or json.loads(summary.read_text())["model_sha256"] != model_hash(folder):
        return None
    return json.loads(gzip.decompress((RESULTS / f"test-{folder.name}.json.gz").read_bytes()))
