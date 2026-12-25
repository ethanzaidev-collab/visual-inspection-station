"""The shift report, checked against counts made by hand."""

import csv
import io
from datetime import UTC, date, datetime, timedelta

import pytest

from inspection import report
from inspection.store import Store

DAY = date(2026, 3, 4)
FIND = {"scratch": [{"kind": "scratch", "outcome": "reject", "box": None}], None: []}


@pytest.fixture()
def store():
    return Store(":memory:")


def add(store, n, verdict, minutes, kind=None, headline="h", shift="early"):
    start, _ = report.limits(DAY, shift)
    at = (start + timedelta(minutes=minutes)).astimezone(UTC).isoformat(timespec="milliseconds")
    return store.add_inspection(
        image_sha256=str(n), received_at=at, received_by="t", model="v1", care=0, certainty=1, tightened=int(verdict == "review"),
        verdict=verdict, headline=headline, findings=FIND[kind], evidence=None, stats={}, milliseconds={"total": float(n)},
    )[0]["id"]  # fmt: skip


def test_the_numbers_add_up(store):
    for n in range(1, 7):
        add(store, n, "pass", n)
    add(store, 7, "fail", 10, "scratch")
    wrong = add(store, 8, "fail", 11, "scratch")
    released, scrapped, _ = (add(store, n, "review", 20 + n) for n in (9, 10, 11))
    add(store, 12, "pass", -1)  # the shift before
    add(store, 13, "pass", 8 * 60)  # the first moment of the next one
    review = lambda n, good, kind=None: store.add_review(n, "ann", good=good, kind=kind, box=None, note="", replaces=None)  # noqa: E731
    review(released, True)
    review(scrapped, False, "stain")
    review(wrong, True)
    r = report.build(store, DAY, "early")
    assert (r["inspected"], r["good"], r["defective"], r["waiting"]) == (11, 8, 2, 1)
    assert r["station"] == {"pass": 6, "fail": 2, "review": 3} and r["yield"] == 0.8
    assert r["defects"] == {"scratch": 1, "stain": 1}
    assert (r["reviewed"], r["released_by_a_person"], r["overruled"], r["tightened"]) == (3, 1, 1, 3)
    assert r["reviewed_by"] == {"ann": 3} and r["milliseconds"]["median"] == 6.0
    quick = report.so_far(store, DAY, "early")
    assert {k: r[k] for k in quick} == quick
    assert len(list(csv.reader(io.StringIO(report.as_csv(store, DAY, "early"))))) == 12


def test_an_empty_shift(store):
    r = report.build(store, DAY, "night")
    assert report.so_far(store, DAY, "night")["yield"] is None
    assert r["inspected"] == 0 and r["yield"] is None and r["milliseconds"] is None


def test_every_minute_belongs_to_exactly_one_shift():
    at = datetime(2026, 3, 27).astimezone()  # runs over the last Sunday of March, when clocks change in Europe
    for _ in range(3 * 24 * 12):
        day, shift = report.shift_at(at)
        inside = [
            s
            for s in report.SHIFTS
            for d in (day - timedelta(1), day, day + timedelta(1))
            if report.limits(d, s)[0] <= at < report.limits(d, s)[1]
        ]
        assert inside == [shift], at
        at += timedelta(minutes=5)


def test_after_midnight_still_belongs_to_the_night_before():
    assert report.shift_at(datetime(2026, 3, 5, 2, 30).astimezone()) == (date(2026, 3, 4), "night")


@pytest.mark.parametrize("text", ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1", '=HYPERLINK("http://x.example","y")'])
def test_a_spreadsheet_does_not_run_what_people_typed(store, text):
    n = add(store, 1, "review", 1)
    store.add_review(n, text, good=False, kind="other", box=None, note=text, replaces=None)
    row = list(csv.DictReader(io.StringIO(report.as_csv(store, DAY, "early"))))[0]
    assert row["note"] == "'" + text and row["reviewer"] == "'" + text
