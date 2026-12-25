"""Decides whether a new model may replace the one in use. Both are judged on the same parts."""

from __future__ import annotations

import json
from pathlib import Path

from inspection import registry
from inspection.decision import OperatingPoint, Thresholds
from inspection.evidence import judge_again
from inspection.metrics import share, summarise
from inspection.spec import ROOT
from synth.render import PROXY_DEFECTS

MORE_REVIEW = json.loads((ROOT / "config" / "gate.json").read_text())["extra_good_parts_to_review_allowed"]


def measure(folder: Path, split: str, point: OperatingPoint) -> tuple[dict, dict[str, tuple[str, str]]]:
    """The metrics of a model on a stored split, and {part id: (kind, verdict)}."""
    t = Thresholds.from_dict(json.loads((folder / "thresholds.json").read_text()))
    parts = {p["id"]: (p["kind"], judge_again(p["evidence"], t, point).verdict) for p in registry.seen(folder, split)}
    known = [v for v in parts.values() if v[0] not in PROXY_DEFECTS]
    unknown = [v for v in parts.values() if v[0] in PROXY_DEFECTS]
    out = summarise([k for k, _ in known], [v for _, v in known])
    out["unknown_passed"] = share(sum(v == "pass" for _, v in unknown), len(unknown))
    return out, parts


def compare(old: Path, new: Path, point: OperatingPoint) -> dict:
    a, was = measure(old, "gate", point)
    b, now = measure(new, "gate", point)
    if was.keys() != now.keys():
        raise registry.ModelError("the two models were not measured on the same parts")
    reasons = []
    for key, text in (
        ("missed_defects", "misses more defects"),
        ("unknown_passed", "passes more unknown defects"),
        ("false_rejects", "rejects more good parts"),
    ):
        if b[key]["count"] > a[key]["count"]:
            reasons.append(f"It {text}: {b[key]['count']} instead of {a[key]['count']} of {b[key]['of']}.")
    extra = b["good_to_review"]["count"] - a["good_to_review"]["count"]
    if extra > MORE_REVIEW * b["good_to_review"]["of"]:
        reasons.append(
            f"It sends {b['good_to_review']['count']} good parts to review instead of {a['good_to_review']['count']}, "
            f"more than the {MORE_REVIEW:.0%} extra allowed."
        )
    changed = [{"id": i, "kind": was[i][0], "old": was[i][1], "new": now[i][1]} for i in was if was[i][1] != now[i][1]]
    return {"allowed": not reasons, "reasons": reasons, "old": a, "new": b, "changed": changed, "parts": len(was)}
