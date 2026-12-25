"""What happened in one shift. Shifts follow the clock of the computer the station runs on."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, date, datetime, time, timedelta

import numpy as np

from inspection.spec import ROOT
from inspection.store import Store

SHIFTS = {
    k: tuple(time.fromisoformat(t) for t in v) for k, v in json.loads((ROOT / "config" / "shifts.json").read_text()).items()
}


def shift_at(moment: datetime) -> tuple[date, str]:
    """The shift a moment belongs to. The hours after midnight belong to the night shift that began the day before."""
    local = moment.astimezone()
    for name, (start, end) in SHIFTS.items():
        if start < end and start <= local.time() < end:
            return local.date(), name
        if start > end and local.time() >= start:
            return local.date(), name
        if start > end and local.time() < end:
            return local.date() - timedelta(days=1), name
    raise ValueError("config/shifts.json leaves a gap in the day")


def limits(day: date, shift: str) -> tuple[datetime, datetime]:
    start, end = SHIFTS[shift]
    a = datetime.combine(day, start).astimezone()
    b = datetime.combine(day + timedelta(days=int(end <= start)), end).astimezone()
    return a, b


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds")


def outcome(row: dict) -> str:
    """What became of a part in the end: a person's word counts over the station's."""
    if row["review_id"] is not None:
        return "good" if row["good"] else "defective"
    return {"pass": "good", "fail": "defective", "review": "waiting"}[row["verdict"]]


def defect_kind(row: dict) -> str:
    if row["review_id"] is not None:
        return row["kind"]
    return next(f["kind"] for f in row["findings"] if f["outcome"] == "reject")


def build(store: Store, day: date, shift: str) -> dict:
    start, end = limits(day, shift)
    rows = store.between(_utc(start), _utc(end))
    ends = [outcome(r) for r in rows]
    good, bad = ends.count("good"), ends.count("defective")
    kinds: dict[str, int] = {}
    for r, e in zip(rows, ends, strict=True):
        if e == "defective":
            kinds[defect_kind(r)] = kinds.get(defect_kind(r), 0) + 1
    reviewed = [r for r in rows if r["review_id"] is not None]
    waits = [
        (datetime.fromisoformat(r["reviewed_at"]) - datetime.fromisoformat(r["received_at"])).total_seconds() for r in reviewed
    ]
    ms = [r["milliseconds"]["total"] for r in rows]
    people: dict[str, int] = {}
    for r in reviewed:
        people[r["reviewer"]] = people.get(r["reviewer"], 0) + 1
    return {
        "day": day.isoformat(), "shift": shift, "from": _utc(start), "to": _utc(end),
        "inspected": len(rows),
        "station": {v: sum(r["verdict"] == v for r in rows) for v in ("pass", "fail", "review")},
        "good": good, "defective": bad, "waiting": ends.count("waiting"),
        "yield": round(good / (good + bad), 5) if good + bad else None,
        "defects": dict(sorted(kinds.items(), key=lambda x: -x[1])),
        "reviewed": len(reviewed), "reviewed_by": people,
        "review_wait_seconds": round(float(np.median(waits)), 1) if waits else None,
        "released_by_a_person": sum(r["verdict"] == "review" and r["good"] == 1 for r in reviewed),
        "overruled": sum((r["verdict"] == "pass" and r["good"] == 0) or (r["verdict"] == "fail" and r["good"] == 1) for r in reviewed),
        "tightened": sum(r["tightened"] for r in rows),
        "drift": [{"from": d["began_at"], "to": d["ended_at"], "causes": d["causes"]} for d in store.drift_between(_utc(start), _utc(end))],
        "models": sorted({r["model"] for r in rows}),
        "milliseconds": {"median": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1)} if ms else None,
    }  # fmt: skip


def so_far(store: Store, day: date, shift: str) -> dict:
    """The few numbers a screen beside the line shows, counted by the database.

    Screens ask twice a second. Building the full report each time took a quarter of a second late in a shift.
    """
    start, end = (_utc(t) for t in limits(day, shift))
    rows, times = store.counts(start, end), store.last_times(start, end)
    station = {v: sum(r["n"] for r in rows if r["verdict"] == v) for v in ("pass", "fail", "review")}
    ends = {"good": 0, "defective": 0, "waiting": 0}
    for r in rows:
        ends[outcome({**r, "review_id": None if r["good"] is None else 0})] += r["n"]
    done = ends["good"] + ends["defective"]
    return {
        "shift": shift, "inspected": sum(station.values()), "station": station, **ends,
        "yield": round(ends["good"] / done, 5) if done else None,
        "milliseconds": {"median": round(float(np.median(times)), 1), "p95": round(float(np.percentile(times, 95)), 1)} if times else None,
    }  # fmt: skip


def _cell(value) -> str:
    """A spreadsheet runs a cell that starts like a formula. A quote in front stops that."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def as_csv(store: Store, day: date, shift: str) -> str:
    start, end = limits(day, shift)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(
        [
            "part",
            "received_at",
            "station_verdict",
            "reason",
            "outcome",
            "defect",
            "reviewer",
            "reviewed_at",
            "note",
            "model",
            "milliseconds",
        ]
    )
    for r in store.between(_utc(start), _utc(end)):
        end_ = outcome(r)
        w.writerow([_cell(x) for x in (
            r["id"], r["received_at"], r["verdict"], r["headline"], end_, defect_kind(r) if end_ == "defective" else "",
            r["reviewer"], r["reviewed_at"], r["note"], r["model"], r["milliseconds"]["total"],
        )])  # fmt: skip
    return out.getvalue()
