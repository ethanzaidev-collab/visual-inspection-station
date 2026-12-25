"""How long one part takes, from pixels to verdict, one after the other. Run it on an otherwise idle machine."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import numpy as np

from inspection import registry
from inspection.pipeline import Inspector
from inspection.registry import RESULTS
from synth.render import KNOWN_DEFECTS, render

PARTS = 300


def cpu_name() -> str:
    try:
        line = next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
        return line.split(":", 1)[1].strip()
    except (OSError, StopIteration):
        return platform.processor()


def main():
    folder = registry.folder_of(registry.active_name())
    kinds = ["good", "good", "good", *KNOWN_DEFECTS]
    images = [render(kinds[i % len(kinds)], [1717, i]).image for i in range(PARTS)]
    out = {
        "model": folder.name,
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "load_before": round(os.getloadavg()[0], 1),
        "parts": PARTS,
        "by_threads": {},
    }
    for threads in (1, 4, 8):
        station = Inspector(folder, threads=threads)
        for img in images[:10]:
            station.inspect(img)
        steps = [station.inspect(img).milliseconds for img in images]
        total = [s["total"] for s in steps]
        row = {"median_ms": round(float(np.median(total)), 1), "p95_ms": round(float(np.percentile(total, 95)), 1)}
        row["median_by_step_ms"] = {
            k: round(float(np.median([s[k] for s in steps])), 1) for k in ("locate", "known_defects", "anomaly")
        }
        out["by_threads"][threads] = row
        print(threads, row, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"timing-{folder.name}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
