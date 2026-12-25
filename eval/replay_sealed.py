"""Judges the stored measurements of the sealed test run again and checks that the published numbers still hold.

If the rules or thresholds change, this fails. That is its purpose: the README must not show numbers that
belong to other code. It opens no picture of the test split.
"""

from __future__ import annotations

import gzip
import json
import sys

from inspection import registry
from inspection.decision import OperatingPoint, Thresholds
from inspection.gate import judge_all, tally
from inspection.registry import RESULTS


def main() -> int:
    folder = registry.folder_of(registry.active_name())
    summary = json.loads((RESULTS / f"test-{folder.name}.json").read_text())
    parts = json.loads(gzip.decompress((RESULTS / f"test-{folder.name}.json.gz").read_bytes()))
    if summary["model_sha256"] != registry.model_hash(folder):
        print("The model's files are not the ones that were tested.")
        return 1
    thresholds = Thresholds.from_dict(json.loads((folder / "thresholds.json").read_text()))
    _, now = judge_all(parts, thresholds, OperatingPoint())
    moved = [p["id"] for p in parts if now[p["id"]][1] != p["verdict"]]
    same = tally([(p["kind"], p["verdict"]) for p in parts]) == summary["results"]
    r = summary["results"]
    for key in ("missed_defects", "unknown_passed", "false_rejects", "good_to_review", "defective_to_review"):
        print(f"{key}: {r[key]['count']} of {r[key]['of']}")
    print(f"{len(parts)} parts judged again, {len(moved)} differently {moved[:5] if moved else ''}")
    return 0 if same and not moved else 1


if __name__ == "__main__":
    sys.exit(main())
