"""What is kept of an inspection: enough to judge the part again, at any operating point, without its picture."""

from __future__ import annotations

from dataclasses import asdict

from inspection.anomaly import AnomalySummary
from inspection.decision import Decision, OperatingPoint, Thresholds, cannot_inspect, decide, not_judged
from inspection.locate import HoleMeasurement
from inspection.regions import FLOOR, Region


def pack(ev, fault: str | None = None) -> dict | None:
    """``ev`` is a pipeline.Evidence, or None when no plate was found. ``fault``: why the picture was not judged."""
    if ev is None:
        return None
    a = ev.anomaly
    return {
        "regions": [{**asdict(r), "score": round(r.score, 4)} for r in ev.regions if r.score > FLOOR],
        "holes": [{k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(h).items()} for h in ev.located.holes],
        **({"fault": fault} if fault else {}),
        "anomaly": [round(a.plain_score, 4), round(a.marked_score, 5), round(a.tone_score, 4)],
    }


def judge_again(packed: dict | None, thresholds: Thresholds, point: OperatingPoint) -> Decision:
    if packed is None:
        return cannot_inspect("no plate was found when it was inspected")
    if packed.get("fault"):
        return not_judged(packed["fault"])
    regions = [Region(**{**r, "box": tuple(r["box"])}) for r in packed["regions"]]
    holes = [HoleMeasurement(**h) for h in packed["holes"]]
    return decide(regions, holes, AnomalySummary(*packed["anomaly"]), thresholds.at(point))
