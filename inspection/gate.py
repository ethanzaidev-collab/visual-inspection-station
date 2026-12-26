"""Decides whether a new model may replace the one in use. Both are judged on the same parts."""

from __future__ import annotations

import json
from pathlib import Path

from inspection import registry
from inspection.decision import OperatingPoint, Thresholds
from inspection.evidence import judge_again
from inspection.metrics import share, summarise
from inspection.spec import ROOT
from synth.render import PROXY_DEFECTS, UNSEEN_DEFECTS

UNKNOWN = PROXY_DEFECTS + UNSEEN_DEFECTS
CALIBRATED = OperatingPoint()
MORE_REVIEW = json.loads((ROOT / "config" / "gate.json").read_text())["extra_good_parts_to_review_allowed"]


def measure(folder: Path, split: str, point: OperatingPoint) -> tuple[dict, dict[str, tuple[str, str]]]:
    """The metrics of a model on a stored split, and {part id: (kind, verdict)}."""
    t = Thresholds.from_dict(json.loads((folder / "thresholds.json").read_text()))
    return judge_all(registry.seen(folder, split), t, point)


def judge_all(stored: list[dict], t: Thresholds, point: OperatingPoint) -> tuple[dict, dict[str, tuple[str, str]]]:
    parts = {p["id"]: (p["kind"], judge_again(p["evidence"], t, point).verdict) for p in stored}
    return tally(list(parts.values())), parts


def tally(judged: list[tuple[str, str]]) -> dict:
    """Metrics from (kind, verdict) pairs, with the defects no model was trained on kept apart."""
    known = [v for v in judged if v[0] not in UNKNOWN]
    unknown = [v for v in judged if v[0] in UNKNOWN]
    out = summarise([k for k, _ in known], [v for _, v in known])
    out["unknown_passed"] = share(sum(v == "pass" for _, v in unknown), len(unknown))
    out["per_unknown"] = summarise([k for k, _ in unknown], [v for _, v in unknown])["per_defect"]
    return out


WORSE = {
    "missed_defects": "misses more defects",
    "unknown_passed": "passes more unknown defects",
    "false_rejects": "rejects more good parts",
}


def compare(old: Path, new: Path, point: OperatingPoint) -> dict:
    """The new model must be no worse at the limits in use, and none the worse at the calibrated ones either.

    Loose limits make models look alike. Without the second look, loosening them would open the gate.

    The validation parts are looked at as well. They hold more known defects than the gate's own parts, and a
    defect that is missed there is missed, even though the limits were calibrated on them.
    """
    result = _compare_at(old, new, point)
    result["reasons"] += _worse(old, new, "val", point, "On the validation parts it")
    if point != CALIBRATED:
        also = _compare_at(old, new, CALIBRATED)["reasons"]
        also += _worse(old, new, "val", CALIBRATED, "On the validation parts it")
        result["reasons"] += [f"At the calibrated limits: {r[0].lower()}{r[1:]}" for r in also if r not in result["reasons"]]
    result["allowed"] = not result["reasons"]
    return result


def _both(old: Path, new: Path, split: str, point: OperatingPoint):
    (a, was), (b, now) = measure(old, split, point), measure(new, split, point)
    if was.keys() != now.keys():
        raise registry.ModelError("the two models were not measured on the same parts")
    return a, was, b, now


def _worse(old: Path, new: Path, split: str, point: OperatingPoint, it: str) -> list[str]:
    a, _, b, _ = _both(old, new, split, point)
    return [
        f"{it} {text}: {b[key]['count']} instead of {a[key]['count']} of {b[key]['of']}."
        for key, text in WORSE.items()
        if b[key]["count"] > a[key]["count"]
    ]


def _compare_at(old: Path, new: Path, point: OperatingPoint) -> dict:
    a, was, b, now = _both(old, new, "gate", point)
    reasons = _worse(old, new, "gate", point, "It")
    extra = b["good_to_review"]["count"] - a["good_to_review"]["count"]
    if extra > MORE_REVIEW * b["good_to_review"]["of"]:
        reasons.append(
            f"It sends {b['good_to_review']['count']} good parts to review instead of {a['good_to_review']['count']}, "
            f"more than the {MORE_REVIEW:.0%} extra allowed."
        )
    changed = [{"id": i, "kind": was[i][0], "old": was[i][1], "new": now[i][1]} for i in was if was[i][1] != now[i][1]]
    return {"allowed": not reasons, "reasons": reasons, "old": a, "new": b, "changed": changed, "parts": len(was)}
