"""The three numbers that describe a station, always together, always with their uncertainty.

missed defect:  a defective part that was passed without a person looking at it
false reject:   a good part that was rejected without a person looking at it
sent to review: any part a person has to look at
Reporting only the first two would make "send everything to review" look perfect.
"""

from __future__ import annotations

from math import sqrt


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share, usable at 0 and at n, where the textbook formula collapses."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def share(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"count": k, "of": n, "share": round(k / n, 5) if n else None, "ci95": [round(lo, 5), round(hi, 5)]}


def summarise(kinds: list[str], verdicts: list[str]) -> dict:
    """``kinds`` holds the truth ("good" or a defect), ``verdicts`` what the station said."""
    pairs = list(zip(kinds, verdicts, strict=True))
    good = [v for k, v in pairs if k == "good"]
    bad = [v for k, v in pairs if k != "good"]
    per = {}
    for kind in dict.fromkeys(k for k in kinds if k != "good"):
        v = [x for k, x in pairs if k == kind]
        per[kind] = {"passed": share(v.count("pass"), len(v)), "rejected": v.count("fail"), "to_review": v.count("review")}
    return {
        "missed_defects": share(bad.count("pass"), len(bad)),
        "false_rejects": share(good.count("fail"), len(good)),
        "good_to_review": share(good.count("review"), len(good)),
        "defective_to_review": share(bad.count("review"), len(bad)),
        "per_defect": per,
    }
