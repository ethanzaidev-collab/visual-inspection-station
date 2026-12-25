"""Every route, every field, every kind of nonsense. Nothing may answer with a server error, and nothing
that was refused may leave a trace."""

import itertools
import json
import random

import numpy as np
import pytest

from tests.conftest import png
from tests.test_api import MATRIX

NUMBERS = [0, -1, 1, 2**31, 2**63 - 1, 2**63, -(2**63) - 1, 10**30, 1.5, 1e308, -0.0]
TEXTS = [
    "",
    " ",
    "a",
    "é",
    "\u202e",
    "\x00",
    "'; DROP TABLE log; --",
    "<img src=x onerror=alert(1)>",
    "../../etc/passwd",
    "x" * 70_000,
    "\ud83d\ude00" * 50,
]
OTHERS = [None, True, False, [], {}, [[]], {"a": 1}, [1, 2, 3, 4], ["stain"]]
VALUES = [*NUMBERS, *TEXTS, *OTHERS]
FIELDS = {
    ("POST", "/api/session"): {"name": "Olga", "password": "wrong password"},
    ("POST", "/api/inspections/{number}/review"): {
        "good": False,
        "kind": "stain",
        "box": [1, 2, 30, 40],
        "note": "n",
        "replaces": 999,
    },
    ("PUT", "/api/operating-point"): {"care": 99, "certainty": 1},
    ("POST", "/api/camera"): {"running": False},
    ("POST", "/api/camera/next"): {"kind": "good"},
}
QUERIES = {
    "/api/line": ["after", "limit"],
    "/api/operating-point/preview": ["care", "certainty"],
    "/api/report": ["day", "shift"],
    "/api/report.csv": ["day", "shift"],
    "/api/log": ["before"],
    "/api/inspections/{number}/picture": ["view"],
}
PATHS = [
    "0",
    "-1",
    "1e3",
    "1.0",
    "9223372036854775807",
    "9223372036854775808",
    "1" * 400,
    "%00",
    "..",
    "%2e%2e%2f",
    "NaN",
    "١",
    "null",
]


@pytest.fixture()
def one_part(machine):
    r = machine.post("/api/inspections", content=png(np.full((512, 512, 3), 40, np.uint8)))
    return r.json()["id"]


def snapshot(station):
    db = station.store._db
    return {
        t: [tuple(r) for r in db.execute(f"SELECT * FROM {t}")]
        for t in ("reviews", "operating_points", "activations", "jobs", "inspections", "log")
    }


def test_no_field_of_any_body_breaks_the_station(supervisor, station, one_part, monkeypatch):
    monkeypatch.setattr("inspection.accounts.Throttle.wait", lambda *a: 0.0)
    before, tried = snapshot(station), 0
    for (method, path), good in FIELDS.items():
        url = path.replace("{number}", str(one_part))
        bodies = [{**good, field: v} for field in good for v in VALUES]
        bodies += [{**good, "extra": 1}, *[{k: v for k, v in good.items() if k != gone} for gone in good], *VALUES]
        for body in bodies:
            r = supervisor.request(method, url, content=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            tried += 1
            assert r.status_code < 500, (method, path, str(body)[:200], r.text[:200])
            if r.status_code < 400:  # accepted because it was valid after all: only the review and the limits can be
                assert path in ("/api/inspections/{number}/review", "/api/operating-point"), (path, str(body)[:200])
                before = snapshot(station)
            assert snapshot(station) == before, (method, path, str(body)[:200])
    assert tried > 250


def test_no_path_or_query_breaks_the_station(supervisor, station, one_part):
    before, tried = snapshot(station), 0
    for (method, path), text in itertools.product(MATRIX, PATHS):
        if "{" in path:
            r = supervisor.request(
                method, path.replace("{number}", text).replace("{name}", text), json={"good": True} if method == "POST" else None
            )
            tried += 1
            assert r.status_code < 500, (method, path, text[:40], r.text[:200])
            assert r.status_code >= 400 or method == "GET"
    texts = [*PATHS, "2026-13-01", "0001-01-01", "9999-12-31", "early", "Early", "inf", "-inf", "", "a" * 5000]
    for path, names in QUERIES.items():
        for name, text in itertools.product(names, texts):
            r = supervisor.get(f"{path.replace('{number}', str(one_part))}?{name}={text}")
            tried += 1
            assert r.status_code < 500, (path, name, text[:40], r.text[:200])
    assert snapshot(station) == before and tried > 200


def test_random_headers_and_methods(app, station, one_part):
    from fastapi.testclient import TestClient

    rng, c = random.Random(4), TestClient(app, raise_server_exceptions=False)
    for _ in range(300):
        path = rng.choice([p for _, p in MATRIX]).replace("{number}", "1").replace("{name}", "v1")
        method = rng.choice(["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "TRACE"])
        headers = {
            h: rng.choice(["", "1", "0", "x" * 3000, "a=b; c=d", "station_session=", "\xff\xfe", "-1", "99999999999999999999"])
            for h in rng.sample(
                ["X-API-Key", "Cookie", "X-Station", "Content-Type", "Accept", "Range", "Origin", "If-None-Match"], 3
            )
        }
        r = c.request(method, path, headers={k: v.encode("latin-1") for k, v in headers.items()})
        assert r.status_code < 500, (method, path, headers)
        assert r.status_code != 200 or path in ("/api/health", "/api/session"), (method, path, headers)


def test_what_people_type_comes_back_as_data(reviewer, one_part):
    note = "<script>alert(1)</script> =1+1 \u202e"
    r = reviewer.post(f"/api/inspections/{one_part}/review", json={"good": True, "note": note})
    assert r.json()["review"]["note"] == note.strip() and r.headers["content-type"] == "application/json"


def test_the_pages_never_insert_raw_markup():
    from inspection.spec import ROOT

    for f in (ROOT / "web" / "src").rglob("*.svelte"):
        text = f.read_text()
        assert "{@html" not in text and "innerHTML" not in text and "eval(" not in text, f.name
