"""Chooses the thresholds on the validation splits. The test split plays no part in this."""

from __future__ import annotations

import gzip
import json

import numpy as np

from inspection.decision import LIMIT_KEY, AnomalyLimits, ClassRule, Thresholds
from inspection.evidence import pack
from inspection.pipeline import Inspector
from inspection.regions import CLASSES
from inspection.spec import PART
from synth.dataset import pixel_hash, pool, read_manifest
from synth.render import render

# How many good parts may be sent to review by each check, as a share of all good parts.
BUDGET = {"per_class": 0.003, "anomaly_per_scale": 0.004, "anomaly_strict_per_scale": 0.03}
MIN_GUARD = 0.10

_NEVER = AnomalyLimits(1e9, 1e9, 1e9)
OPEN = Thresholds(
    classes={c: ClassRule(0.1, 0.5, MIN_GUARD, MIN_GUARD) for c in CLASSES}, anomaly=_NEVER, anomaly_strict=_NEVER,
    hole_below_mm=0.06, hole_above_mm=0.06, hole_max_fit_error_mm=0.04, hole_max_offset_mm=0.15, hole_bias_mm=0.0,
)  # fmt: skip


_station: Inspector | None = None  # one per worker process


def _load(folder, thresholds):
    global _station
    _station = Inspector(folder, thresholds, threads=1, verify=False)


def _examine(row):
    r = render(row["kind"], row["seed"])
    if pixel_hash(r.image) != row["pixels_sha256"]:
        raise RuntimeError(f"{row['id']} differs from its manifest")
    ev = _station.examine(r.image)[0]
    ev.located.crop = None  # large, and not needed again
    return ev


def collect(folder, split: str, thresholds: Thresholds):
    """Everything the station measures on every part of a split, before thresholds are applied."""
    if split == "test":
        raise PermissionError("the test split is sealed: only eval/run_sealed.py may read it")
    rows = read_manifest(split)
    with pool(initializer=_load, initargs=(folder, thresholds)) as p:
        return rows, list(p.map(_examine, rows, chunksize=8))


def _threshold(worst_good: np.ndarray, budget: float, low: float, high: float) -> float:
    """The lowest threshold that keeps the share of good parts above it within the budget."""
    allowed = int(budget * len(worst_good))
    ranked = np.sort(worst_good)[::-1]
    just_above = float(ranked[allowed]) + 1e-3 if len(ranked) else low
    return round(float(np.clip(just_above, low, high)), 3)


def _known_sizes(rows, evidence, kind):
    """(measured region, true size) for every part that shows exactly one mark of this kind."""
    for r, e in zip(rows, evidence, strict=True):
        own = r["truth"].get(LIMIT_KEY[kind]) if r["kind"] == kind else None
        allowed = r["truth"].get("allowed_marks", {}).get(LIMIT_KEY[kind])
        regions = [x for x in e.regions if x.kind == kind and x.score >= 0.5]
        if (own is None) != (allowed is None) and len(regions) == 1:
            yield regions[0], own or allowed


def _size_rule(rows, evidence, kind) -> tuple[float, float]:
    """How much too large sizes of this class read, and how wide the band around the limit must be."""
    limit = PART.acceptance[LIMIT_KEY[kind]]
    near = [(m, t) for m, t in _known_sizes(rows, evidence, kind) if 0.4 * limit <= t <= 2.5 * limit]
    if len(near) < 20:
        return 0.0, 0.25
    offset = float(np.median([m.size**0.5 - t**0.5 if m.unit == "mm2" else m.size - t for m, t in near]))
    rule = ClassRule(0.1, 0.5, offset=offset)
    off = np.array([abs(rule.corrected(m) - t) / max(t, limit) for m, t in near])
    return round(offset, 3), round(float(np.clip(np.percentile(off, 99), MIN_GUARD, 0.5)), 3)


def choose(rows, evidence) -> Thresholds:
    good = [e for r, e in zip(rows, evidence, strict=True) if r["kind"] == "good"]
    errors = np.array([
        h.diameter_mm - r["truth"]["diameters_mm"][h.name]
        for r, e in zip(rows, evidence, strict=True) for h in e.located.holes
        if h.present and h.diameter_mm is not None and h.fit_error_mm < 0.04 and h.name in r["truth"]["diameters_mm"]
    ])  # fmt: skip
    bias = float(np.median(errors))
    guard = float(np.clip(1.2 * np.percentile(np.abs(errors - bias), 99.9), 0.03, 0.15))

    classes = {}
    for c in CLASSES:
        offset, band = _size_rule(rows, evidence, c)
        size_of, limit = ClassRule(0.1, 0.5, offset=offset).corrected, PART.acceptance[LIMIT_KEY[c]]

        def worst(share, c=c, size_of=size_of, limit=limit):
            """Per good part: the score of its most suspicious region of this class that is big enough to matter."""
            return np.array(
                [max((x.score for x in e.regions if x.kind == c and size_of(x) >= limit * share), default=0.0) for e in good]
            )

        review = _threshold(worst(1 - band), BUDGET["per_class"], 0.15, 0.5)
        classes[c] = ClassRule(review, max(review, _threshold(worst(1 + band), 0.0, 0.5, 0.9)), band, band, offset)

    plain = np.array([e.anomaly.plain_score for e in good])
    marked = np.array([e.anomaly.marked_score for e in good if e.anomaly.marked.any()])
    tone = np.array([e.anomaly.tone_score for e in good])

    def limits(budget):
        # Without a single allowed mark to learn from, any marked cell has to go to a person.
        of_marks = float(np.quantile(marked, 1 - budget)) if len(marked) else 0.01
        return AnomalyLimits(
            *(round(float(x), 4) for x in (np.quantile(plain, 1 - budget), of_marks, np.quantile(tone, 1 - budget)))
        )

    chosen = Thresholds(
        classes=classes, anomaly=limits(BUDGET["anomaly_per_scale"]), anomaly_strict=limits(BUDGET["anomaly_strict_per_scale"]),
        hole_below_mm=round(guard, 3), hole_above_mm=round(guard, 3), hole_max_fit_error_mm=0.04, hole_max_offset_mm=0.15, hole_bias_mm=round(bias, 4),
    )  # fmt: skip
    return Thresholds.from_dict(chosen.as_dict())


def keep(path, rows, evidence):
    """Stores what was measured on a split, so that any operating point can be tried on it later."""
    parts = [{"id": r["id"], "kind": r["kind"], "evidence": pack(e)} for r, e in zip(rows, evidence, strict=True)]
    data = json.dumps(parts, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, 9, mtime=0))
