"""Model versions on disk. Each is a folder with its files, and a card saying what they are.

models/<name>/model.json     data version, settings, metrics, and the hash of every other file
models/<name>/thresholds.json
models/active.json           which version is in use
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from inspection.spec import ROOT

MODELS = ROOT / "models"
FILES = ("segmenter.onnx", "features.onnx", "bank.npz")
NAME = re.compile(r"[a-z0-9][a-z0-9.-]{0,39}")


class ModelError(RuntimeError):
    pass


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_card(folder: Path, card: dict):
    card = {**card, "files": {f: {"sha256": file_hash(folder / f), "bytes": (folder / f).stat().st_size} for f in FILES}}
    (folder / "model.json").write_text(json.dumps(card, indent=2) + "\n")


def folder_of(name: str, root: Path = MODELS) -> Path:
    if not NAME.fullmatch(name):
        raise ModelError("not a model name")
    folder = root / name
    if not (folder / "model.json").is_file():
        raise ModelError(f"there is no model called {name}")
    return folder


def active_name(root: Path = MODELS) -> str:
    return json.loads((root / "active.json").read_text())["model"]


def verified_card(folder: Path) -> dict:
    """The card, after checking that every file is the one the card describes."""
    card = json.loads((folder / "model.json").read_text())
    for f in FILES:
        if file_hash(folder / f) != card["files"][f]["sha256"]:
            raise ModelError(f"{f} of model {folder.name} is not the file that was registered")
    return card
