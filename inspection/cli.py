"""Inspect pictures from the command line: python -m inspection.cli part.png [more.png ...]"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from inspection.imaging import BadImage, read_image
from inspection.pipeline import Inspector


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="print the full findings")
    args = ap.parse_args()
    station, bad = Inspector.active(), 0
    for path in args.files:
        try:
            image, _ = read_image(path.read_bytes())
        except (BadImage, OSError) as e:
            print(f"{path.name}: {e}", file=sys.stderr)
            bad += 1
            continue
        r = station.inspect(image)
        if args.json:
            out = {"file": path.name, "model": station.name, "verdict": r.decision.verdict, "milliseconds": r.milliseconds}
            print(json.dumps({**out, "findings": [asdict(f) for f in r.decision.findings]}))
        else:
            print(f"{path.name}: {r.decision.verdict.upper()}  {r.decision.headline}  ({r.milliseconds['total']:.0f} ms)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
