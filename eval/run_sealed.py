"""Runs the station on the sealed test split. Once.

    python -m eval.run_sealed

It refuses to run on uncommitted code, and it refuses to run again for a model that already has a result.
Everything measured is stored next to the summary, so that anyone can judge the parts again
(eval/replay_sealed.py) without the pictures.
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version

from inspection import registry
from inspection.decision import OperatingPoint
from inspection.evidence import pack
from inspection.gate import tally
from inspection.pipeline import Inspector
from inspection.registry import RESULTS
from inspection.spec import ROOT
from synth.dataset import SPLIT_DIR, pixel_hash, pool, read_manifest
from synth.render import render

_station: Inspector | None = None


def _load(folder):
    global _station
    _station = Inspector(folder, threads=1)


def _one(row):
    r = render(row["kind"], row["seed"])
    if pixel_hash(r.image) != row["pixels_sha256"]:
        raise RuntimeError(f"{row['id']} differs from its manifest")
    got = _station.inspect(r.image)
    fault = _station.fault(got.evidence) if got.evidence else None
    return {"id": row["id"], "kind": row["kind"], "verdict": got.decision.verdict, "evidence": pack(got.evidence, fault)}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    folder = registry.folder_of(registry.active_name())
    out = RESULTS / f"test-{folder.name}.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists. The test split is run once per model; replay it with eval.replay_sealed.")
    if git("status", "--porcelain"):
        raise SystemExit("There are uncommitted changes. Commit first, so that the result belongs to a known state.")
    registry.verified_card(folder)
    with pool(initializer=_load, initargs=(folder,)) as p:
        parts = list(p.map(_one, read_manifest("test"), chunksize=8))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"test-{folder.name}.json.gz").write_bytes(
        gzip.compress(json.dumps(parts, separators=(",", ":")).encode(), 9, mtime=0)
    )
    summary = {
        "model": folder.name,
        "model_sha256": registry.model_hash(folder),
        "commit": git("rev-parse", "HEAD"),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test_manifest_sha256": registry.file_hash(SPLIT_DIR / "test.csv"),
        "limits": {"care": OperatingPoint().care, "certainty": OperatingPoint().certainty},
        "with": {p: version(p) for p in ("numpy", "scipy", "onnxruntime", "pillow")} | {"python": platform.python_version(), "cpus": os.cpu_count()},
        "results": tally([(p["kind"], p["verdict"]) for p in parts]),
    }  # fmt: skip
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
