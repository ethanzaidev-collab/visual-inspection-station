"""The rules that turn findings into a verdict. No model runs here.

A model says "something like a scratch, this sure, this long". Whether that rejects the part, is
allowed, or needs a person is decided below, from the acceptance limits and the thresholds file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from inspection.anomaly import AnomalyScores, AnomalySummary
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
    below: float = 0.0  # share of the size limit under it that is too close to pass
    above: float = 0.0  # share of the size limit over it that is too close to reject
    offset: float = 0.0  # mm by which lengths of this class read too long on parts of known size

    def corrected(self, r: Region) -> float:
        if r.unit == "mm2":  # an outline drawn too wide adds to the area in proportion to its length
            return max(0.0, r.size**0.5 - self.offset) ** 2
        return max(0.0, r.size - self.offset)


@dataclass(frozen=True)
class AnomalyLimits:
    plain: float  # cells that should show clean metal, an edge or a hole
    marked: float  # cells that should show an allowed scratch or stain
    tone: float  # brightness or colour of any cell outside a stain


CARE = (-2.0, 3.0)
CARE_TO_CHOOSE = (-2.0, 2.0)  # leaves one step for drift monitoring to add
CERTAINTY = (-1.0, 2.0)


@dataclass(frozen=True)
class OperatingPoint:
    """The two choices a person makes about the calibrated rules. 0 and 1 are the calibrated values.

    care:      how clean a part must look to pass without a person. Higher sends more to review and
               misses fewer defects. One step up is what drift monitoring adds by itself.
    certainty: how sure the station must be to reject without a person. Higher sends more to review
               and rejects fewer good parts.
    """

    care: float = 0.0
    certainty: float = 1.0

    def __post_init__(self):
        for value, (low, high), name in ((self.care, CARE, "care"), (self.certainty, CERTAINTY, "certainty")):
            if not (isinstance(value, int | float) and low <= value <= high):  # also refuses nan
                raise ValueError(f"{name} must be between {low:g} and {high:g}")

    def tightened(self) -> OperatingPoint:
        return OperatingPoint(min(self.care + 1, CARE[1]), self.certainty)


@dataclass(frozen=True)
class Thresholds:
    classes: dict[str, ClassRule]
    anomaly: AnomalyLimits  # few good parts are above these
    anomaly_strict: AnomalyLimits  # more good parts are above these: one step of care
    hole_below_mm: float
    hole_above_mm: float
    hole_max_fit_error_mm: float
    hole_max_offset_mm: float
    hole_bias_mm: float

    @classmethod
    def from_dict(cls, raw: dict) -> Thresholds:
        nested = {k: AnomalyLimits(**raw[k]) for k in ("anomaly", "anomaly_strict")}
        t = cls(**{**raw, **nested, "classes": {k: ClassRule(**v) for k, v in raw["classes"].items()}})
        if set(t.classes) != set(CLASSES):
            raise ValueError(f"thresholds are needed for exactly {', '.join(CLASSES)}")
        for name, r in t.classes.items():
            if not 0 < r.review <= r.reject <= 1 or not 0 <= r.below < 1 or not 0 <= r.above < 1:
                raise ValueError(f"thresholds for {name} are out of order")
        for scale in ("plain", "marked", "tone"):
            if not 0 < getattr(t.anomaly_strict, scale) <= getattr(t.anomaly, scale):
                raise ValueError("the strict anomaly limits must not be looser than the normal ones")
        if not all(0 <= g < PART.acceptance["hole_diameter_tolerance_mm"] for g in (t.hole_below_mm, t.hole_above_mm)):
            raise ValueError("the hole guard band must be smaller than the tolerance")
        return t

    def as_dict(self):
        return asdict(self)

    def at(self, point: OperatingPoint) -> Thresholds:
        """The thresholds a chosen operating point stands for."""
        care, sure = point.care, point.certainty

        def limit(scale):
            normal, strict = getattr(self.anomaly, scale), getattr(self.anomaly_strict, scale)
            return normal * (strict / normal) ** care

        def rule(r: ClassRule):
            if sure <= 1:
                reject = r.review + (r.reject - r.review) * max(sure, 0)
            else:
                reject = r.reject + (0.99 - r.reject) * (sure - 1)
            # However little care is asked for, what is certain enough to reject is never ignored.
            review = min(r.review * 0.5**care, reject)
            return replace(r, review=review, reject=reject, below=min(r.below * 1.5**care, 0.9), above=r.above * sure)

        limits = AnomalyLimits(*(limit(s) for s in ("plain", "marked", "tone")))
        return replace(
            self, classes={k: rule(r) for k, r in self.classes.items()}, anomaly=limits,
            hole_below_mm=min(self.hole_below_mm * 1.5**care, 0.9 * PART.acceptance["hole_diameter_tolerance_mm"]),
            hole_above_mm=self.hole_above_mm * sure,
        )  # fmt: skip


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

    @property
    def headline(self) -> str:
        for outcome in ("reject", "review"):
            for f in self.findings:
                if f.outcome == outcome:
                    return f.reason
        return "Nothing found beyond the acceptance limits."


def _judge_region(r: Region, rule: ClassRule, limit: float) -> Finding | None:
    if r.score < rule.review:
        return None
    if r.kind == "edge_chip" and r.from_edge > EDGE_REACH_MM:
        text = f"Unknown anomaly: resembles an edge chip, but lies {r.from_edge:.0f} mm in from the edge."
        return Finding("unknown", "model", "review", text, round(r.score, 3), box=r.box)
    size = rule.corrected(r)
    name = r.kind.replace("_", " ").capitalize()
    f = Finding(r.kind, "model", "review", "", round(r.score, 3), round(size, 2), r.unit, limit, r.box)
    sure = r.score >= rule.reject
    unit = r.unit.replace("mm2", "mm²")
    if size > limit * (1 + rule.above) and sure:
        f.outcome, f.reason = (
            "reject",
            f"{name} of {size:.1f} {unit}, {'over' if size > limit else 'at'} the {limit:g} {unit} limit.",
        )
    elif size < limit * (1 - rule.below):
        f.outcome, f.reason = "allowed", f"{name} of {size:.1f} {unit}, within the {limit:g} {unit} limit."
    elif sure:
        f.reason = f"{name} of {size:.1f} {unit}, too close to the {limit:g} {unit} limit to call."
    else:
        f.reason = f"Possible {name.lower()} of {size:.1f} {unit}, score {r.score:.2f}: not certain enough to reject."
    return f


def _judge_together(found: list[Finding], rule: ClassRule, limit: float) -> Finding | None:
    """The scratch limit holds for the whole part. Short pieces may also be the two ends of one long scratch."""
    pieces = [f for f in found if f.kind == "scratch" and f.outcome == "allowed"]
    total = sum(f.size for f in pieces)
    if len(pieces) < 2 or total < limit * (1 - rule.below):
        return None
    boxes = list(zip(*(f.box for f in pieces), strict=True))
    around = (min(boxes[0]), min(boxes[1]), max(boxes[2]), max(boxes[3]))
    text = f"{len(pieces)} scratches add up to {total:.1f} mm; the limit is {limit:g} mm for the whole part."
    return Finding("scratch", "model", "review", text, size=round(total, 2), unit="mm", limit=limit, box=around)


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
    sure = abs(off) > tolerance + t.hole_above_mm
    if not sure and abs(off) <= tolerance - t.hole_below_mm:
        return None
    text = f"{where} is {h.diameter_mm:.2f} mm, {abs(off):.2f} mm {'over' if off > 0 else 'under'} size (tolerance ±{tolerance:g} mm)"
    return Finding(
        "hole_size", "measurement", "reject" if sure else "review", text + ("." if sure else ", too close to call."),
        size=round(h.diameter_mm, 3), unit="mm", limit=tolerance, box=box,
    )  # fmt: skip


def decide(regions, holes, anomaly: AnomalyScores | AnomalySummary, t: Thresholds, *, part: Part = PART) -> Decision:
    found: list[Finding] = []
    for r in regions:
        rule = t.classes[r.kind]
        limit = part.acceptance[LIMIT_KEY[r.kind]]
        f = _judge_region(r, rule, limit)
        if f:
            found.append(f)
    together = _judge_together(found, t.classes["scratch"], part.acceptance[LIMIT_KEY["scratch"]])
    if together:
        found.append(together)
    for h in holes:
        f = _judge_hole(h, t, part.acceptance["hole_diameter_tolerance_mm"], part)
        if f:
            found.append(f)
    if not any(f.outcome == "reject" for f in found):
        limits = t.anomaly
        # 1 is the limit, on each of the three scales.
        score = max(anomaly.plain_score / limits.plain, anomaly.marked_score / limits.marked, anomaly.tone_score / limits.tone)
        if score >= 1:
            box = anomaly.box(limits, part.crop_px)
            text = "Unknown anomaly: unlike any good part, and no known defect explains it."
            found.append(Finding("unknown", "anomaly check", "review", text, round(score, 2), limit=1.0, box=box))
    outcomes = {f.outcome for f in found}
    verdict = FAIL if "reject" in outcomes else REVIEW if "review" in outcomes else PASS
    order = {"reject": 0, "review": 1, "allowed": 2}
    return Decision(verdict, sorted(found, key=lambda f: order[f.outcome]))


def spot_check(d: Decision, every: int) -> Decision:
    """While the pictures look different, some passes are looked at by a person: is the station still right?"""
    text = f"Spot check: the pictures have changed, so a person looks at 1 in {every} parts that would pass."
    return Decision(REVIEW, [Finding("spot_check", "drift monitoring", "review", text), *d.findings])


def not_judged(fault: str) -> Decision:
    """A picture too poor to judge neither passes nor rejects its part."""
    return Decision(REVIEW, [Finding("picture", "measurement", "review", f"Not judged: the picture is {fault}.")])


def cannot_inspect(reason: str) -> Decision:
    """A picture that cannot be checked is never passed."""
    return Decision(REVIEW, [Finding("no_part", "measurement", "review", f"The plate could not be located: {reason}.")])
