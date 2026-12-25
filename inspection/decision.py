"""The rules that turn findings into a verdict. No model runs here.

A model says "something like a scratch, this sure, this long". Whether that rejects the part, is
allowed, or needs a person is decided below, from the acceptance limits and the thresholds file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from inspection.anomaly import AnomalyScores, hot_box
from inspection.locate import HoleMeasurement
from inspection.regions import CLASSES, Region
from inspection.spec import PART, Part

PASS, FAIL, REVIEW = "pass", "fail", "review"
EDGE_REACH_MM = 1.5  # a chip starts at the edge; one that starts further in is something else
LIMIT_KEY = {"scratch": "scratch_length_mm", "stain": "stain_area_mm2", "edge_chip": "edge_chip_depth_mm"}


@dataclass(frozen=True)
class ClassRule:
    review: float  # a score below this is ignored
    reject: float  # a score at or above this is certain enough to reject without a person
    guard: float = 0.0  # share of the size limit, either side, inside which a person decides
    offset: float = 0.0  # mm by which lengths of this class read too long on parts of known size

    def corrected(self, r: Region) -> float:
        if r.unit == "mm2":  # an outline drawn too wide adds to the area in proportion to its length
            return max(0.0, r.size**0.5 - self.offset) ** 2
        return max(0.0, r.size - self.offset)


@dataclass(frozen=True)
class AnomalyLimits:
    plain: float  # cells that should show clean metal, an edge or a hole
    marked: float  # cells that should show an allowed scratch or stain


@dataclass(frozen=True)
class Thresholds:
    classes: dict[str, ClassRule]
    anomaly: AnomalyLimits
    anomaly_strict: AnomalyLimits
    hole_guard_mm: float
    hole_max_fit_error_mm: float
    hole_max_offset_mm: float
    hole_bias_mm: float
    strict_score_factor: float = 0.5  # while drift is reported, faint findings count from this share of "review"

    @classmethod
    def from_dict(cls, raw: dict) -> Thresholds:
        nested = {k: AnomalyLimits(**raw[k]) for k in ("anomaly", "anomaly_strict")}
        t = cls(**{**raw, **nested, "classes": {k: ClassRule(**v) for k, v in raw["classes"].items()}})
        if set(t.classes) != set(CLASSES):
            raise ValueError(f"thresholds are needed for exactly {', '.join(CLASSES)}")
        for name, r in t.classes.items():
            if not 0 < r.review <= r.reject <= 1 or not 0 <= r.guard < 1:
                raise ValueError(f"thresholds for {name} are out of order")
        for strict, normal in ((t.anomaly_strict.plain, t.anomaly.plain), (t.anomaly_strict.marked, t.anomaly.marked)):
            if not 0 < strict <= normal:
                raise ValueError("the strict anomaly limits must not be looser than the normal ones")
        if t.hole_guard_mm < 0 or t.hole_guard_mm >= PART.acceptance["hole_diameter_tolerance_mm"]:
            raise ValueError("the hole guard band must be smaller than the tolerance")
        return t

    def as_dict(self):
        return asdict(self)


@dataclass
class Finding:
    kind: str
    by: str  # "model", "measurement" or "anomaly check"
    outcome: str  # "reject", "review" or "allowed"
    reason: str
    score: float | None = None
    size: float | None = None
    unit: str | None = None
    limit: float | None = None
    box: tuple[int, int, int, int] | None = None


@dataclass
class Decision:
    verdict: str
    findings: list[Finding] = field(default_factory=list)
    strict: bool = False

    @property
    def headline(self) -> str:
        for outcome in ("reject", "review"):
            for f in self.findings:
                if f.outcome == outcome:
                    return f.reason
        return "Nothing found beyond the acceptance limits."


def _judge_region(r: Region, rule: ClassRule, limit: float, floor: float) -> Finding | None:
    if r.score < floor:
        return None
    if r.kind == "edge_chip" and r.from_edge > EDGE_REACH_MM:
        text = f"Unknown anomaly: resembles an edge chip, but lies {r.from_edge:.0f} mm in from the edge."
        return Finding("unknown", "model", "review", text, round(r.score, 3), box=r.box)
    size = rule.corrected(r)
    name = r.kind.replace("_", " ").capitalize()
    f = Finding(r.kind, "model", "review", "", round(r.score, 3), round(size, 2), r.unit, limit, r.box)
    sure = r.score >= rule.reject
    unit = r.unit.replace("mm2", "mm²")
    if size < limit * (1 - rule.guard):
        f.outcome, f.reason = "allowed", f"{name} of {size:.1f} {unit}, within the {limit:g} {unit} limit."
    elif size > limit * (1 + rule.guard) and sure:
        f.outcome, f.reason = "reject", f"{name} of {size:.1f} {unit}, over the {limit:g} {unit} limit."
    elif sure:
        f.reason = f"{name} of {size:.1f} {unit}, too close to the {limit:g} {unit} limit to call."
    else:
        f.reason = f"Possible {name.lower()} of {size:.1f} {unit}, score {r.score:.2f}: not certain enough to reject."
    return f


def _judge_hole(h: HoleMeasurement, t: Thresholds, tolerance: float, part: Part) -> Finding | None:
    where = "Centre bore" if h.name == "bore" else f"Hole {h.name}"
    spot, r = part.holes[h.name], part.holes[h.name].diameter / 2 + 1.5
    x, y = (spot.x * part.px_per_mm + part.crop_px[0] / 2, spot.y * part.px_per_mm + part.crop_px[1] / 2)
    r *= part.px_per_mm
    box = (int(x - r), int(y - r), int(x + r), int(y + r))
    if not h.present:
        return Finding("missing_hole", "measurement", "reject", f"{where} is missing.", box=box)
    shaky = (
        h.diameter_mm is None or h.fit_error_mm > t.hole_max_fit_error_mm or h.offset_mm > t.hole_max_offset_mm
    )  # fmt: skip
    if shaky:
        return Finding("hole_size", "measurement", "review", f"{where} could not be measured reliably.", box=box)
    off = h.deviation_mm
    if abs(off) <= tolerance - t.hole_guard_mm:
        return None
    text = f"{where} is {h.diameter_mm:.2f} mm, {abs(off):.2f} mm {'over' if off > 0 else 'under'} size (tolerance ±{tolerance:g} mm)"
    sure = abs(off) > tolerance + t.hole_guard_mm
    return Finding(
        "hole_size", "measurement", "reject" if sure else "review", text + ("." if sure else ", too close to call."),
        size=round(h.diameter_mm, 3), unit="mm", limit=tolerance, box=box,
    )  # fmt: skip


def decide(regions, holes, anomaly: AnomalyScores, t: Thresholds, *, strict=False, part: Part = PART) -> Decision:
    found: list[Finding] = []
    for r in regions:
        rule = t.classes[r.kind]
        limit = part.acceptance[LIMIT_KEY[r.kind]]
        f = _judge_region(r, rule, limit, rule.review * (t.strict_score_factor if strict else 1))
        if f:
            found.append(f)
    for h in holes:
        f = _judge_hole(h, t, part.acceptance["hole_diameter_tolerance_mm"], part)
        if f:
            found.append(f)
    if not any(f.outcome == "reject" for f in found):
        limits = t.anomaly_strict if strict else t.anomaly
        # 1 is the limit, on either scale.
        score = max(anomaly.plain_score / limits.plain, anomaly.marked_score / limits.marked)
        if score >= 1:
            box = hot_box(anomaly.ratio_map(limits.plain, limits.marked), part.crop_px)
            text = "Unknown anomaly: unlike any good part, and no known defect explains it."
            found.append(Finding("unknown", "anomaly check", "review", text, round(score, 2), limit=1.0, box=box))
    outcomes = {f.outcome for f in found}
    verdict = FAIL if "reject" in outcomes else REVIEW if "review" in outcomes else PASS
    order = {"reject": 0, "review": 1, "allowed": 2}
    return Decision(verdict, sorted(found, key=lambda f: order[f.outcome]), strict)


def cannot_inspect(reason: str) -> Decision:
    """A picture that cannot be checked is never passed."""
    return Decision(REVIEW, [Finding("no_part", "measurement", "review", f"The plate could not be located: {reason}.")])
