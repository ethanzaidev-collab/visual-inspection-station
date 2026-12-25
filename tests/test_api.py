import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from inspection.api import api_keys, create_app
from inspection.imaging import MAX_BYTES
from synth.render import render
from tests.conftest import KEY, PASSWORD, PEOPLE, png, signed_in

# Written down here a second time, on purpose, instead of read from inspection.accounts: a slip there
# would otherwise move the test along with it. Order: machine, operator, reviewer, supervisor.
WHO = ("machine", "operator", "reviewer", "supervisor")
EVERYONE = "public"
MATRIX = {
    ("GET", "/api/health"): EVERYONE,
    ("GET", "/api/session"): EVERYONE,
    ("POST", "/api/session"): EVERYONE,
    ("DELETE", "/api/session"): EVERYONE,
    ("POST", "/api/inspections"): (1, 1, 0, 1),
    ("GET", "/api/inspections/{number}"): (0, 1, 1, 1),
    ("GET", "/api/inspections/{number}/picture"): (0, 1, 1, 1),
    ("GET", "/api/line"): (0, 1, 1, 1),
    ("POST", "/api/camera"): (0, 1, 0, 1),
    ("POST", "/api/camera/next"): (0, 1, 0, 1),
    ("GET", "/api/reviews/waiting"): (0, 0, 1, 1),
    ("POST", "/api/inspections/{number}/review"): (0, 0, 1, 1),
    ("GET", "/api/operating-point"): (0, 1, 1, 1),
    ("GET", "/api/operating-point/preview"): (0, 1, 1, 1),
    ("PUT", "/api/operating-point"): (0, 0, 0, 1),
    ("GET", "/api/models"): (0, 1, 1, 1),
    ("POST", "/api/models"): (0, 0, 0, 1),
    ("GET", "/api/models/{name}/comparison"): (0, 1, 1, 1),
    ("POST", "/api/models/{name}/use"): (0, 0, 0, 1),
    ("GET", "/api/report"): (0, 1, 1, 1),
    ("GET", "/api/report.csv"): (0, 1, 1, 1),
    ("GET", "/api/log"): (0, 0, 1, 1),
}


def routes(app):
    for r in app.routes:
        path = getattr(r, "path", "")
        if path.startswith("/api/") and "{rest" not in path:
            for m in r.methods - {"HEAD"}:
                yield m, path


def hit(client, method, path):
    path = path.replace("{number}", "1").replace("{name}", "v1")
    if path.endswith("preview"):
        path += "?care=0&certainty=1"
    return client.request(method, path, json={} if method in ("POST", "PUT") else None)


def test_the_matrix_covers_every_route(app):
    assert set(routes(app)) == set(MATRIX)


def test_nobody_gets_in_without_signing_in(app):
    c = TestClient(app, headers={"X-Station": "1"})
    for method, path in routes(app):
        if MATRIX[method, path] is not EVERYONE:
            for extra in (
                {},
                {"X-API-Key": ""},
                {"X-API-Key": "wrong"},
                {"X-API-Key": KEY[:-1]},
                {"Cookie": "station_session=x"},
            ):
                r = c.request(method, path.replace("{number}", "1").replace("{name}", "v1"), headers=extra)
                assert r.status_code == 401, (method, path, extra)
    assert app.state.station.store.recent() == []


@pytest.mark.parametrize("role", WHO)
def test_every_role_on_every_route(app, role):
    c = TestClient(app, headers={"X-API-Key": KEY}) if role == "machine" else signed_in(app, role)
    for method, path in routes(app):
        expected = MATRIX[method, path]
        if expected is EVERYONE:
            continue
        code = hit(c, method, path).status_code
        if expected[WHO.index(role)]:
            assert code not in (401, 403, 500), (method, path, code)
        else:
            assert code == 403, (method, path, code)


def test_a_closed_account_and_a_signed_out_session_stop_working(app, station, reviewer, operator):
    assert reviewer.get("/api/line").status_code == 200
    station.store.close_account(PEOPLE["reviewer"], by="test")
    assert reviewer.get("/api/line").status_code == 401
    kept = operator.cookies.get("station_session")
    operator.delete("/api/session")
    assert TestClient(app, cookies={"station_session": kept}).get("/api/line").status_code == 401


def test_the_session_cookie_is_out_of_reach_of_scripts_and_other_sites(app):
    r = TestClient(app, headers={"X-Station": "1"}).post("/api/session", json={"name": PEOPLE["operator"], "password": PASSWORD})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    stored = [dict(x) for x in app.state.station.store._db.execute("SELECT * FROM sessions")]
    assert all(r.cookies["station_session"] not in json.dumps(s) for s in stored), "only a hash of the token may be stored"


def test_guessing_passwords_gets_slow(app):
    c = TestClient(app, headers={"X-Station": "1"})
    codes = [c.post("/api/session", json={"name": "Olga", "password": f"guess {i}"}).status_code for i in range(8)]
    assert codes == [401] * 5 + [429] * 3
    assert c.post("/api/session", json={"name": "Olga", "password": PASSWORD}).status_code == 429
    assert c.post("/api/session", json={"name": "Rene", "password": PASSWORD}).status_code == 200, "others are not locked out"


def test_unknown_names_and_wrong_passwords_look_the_same(app):
    c = TestClient(app, headers={"X-Station": "1"})
    a, b = (c.post("/api/session", json={"name": n, "password": "x"}) for n in ("Olga", "Nobody"))
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_changes_need_the_header_that_other_sites_cannot_send(app, station, supervisor):
    for method, path in routes(app):
        if method != "GET":
            r = supervisor.request(
                method, path.replace("{number}", "1").replace("{name}", "v1"), headers={"X-Station": ""}, json={}
            )
            assert r.status_code == 403 and "X-Station" in r.json()["detail"], (method, path)


def test_other_host_names_are_refused(app):
    assert TestClient(app, base_url="http://evil.example").get("/api/health").status_code == 400


def test_the_demo_door_exists_only_in_a_demo(app, station):
    c = TestClient(app, headers={"X-Station": "1"})
    assert c.post("/api/session/demo", json={"role": "supervisor"}).status_code == 404
    assert c.get("/api/session").json()["demo_people"] == []
    demo = create_app(station, demo=True, hosts=["testserver"])
    with TestClient(demo, headers={"X-Station": "1"}) as d:
        assert d.post("/api/session/demo", json={"role": "supervisor"}).status_code == 200
        assert d.get("/api/session").json()["role"] == "supervisor"


# --- pictures


def send(client, data):
    return client.post("/api/inspections", content=data)


def test_a_part_is_inspected_and_recorded(machine):
    r = send(machine, png(render("missing_hole", [41, 0]).image))
    body = r.json()
    assert r.status_code == 200 and body["verdict"] == "fail" and body["duplicate"] is False
    assert body["findings"][0]["kind"] == "missing_hole" and body["received_by"] == "line-1" and body["model"] == "v1"
    assert body["milliseconds"]["total"] > 0


def test_the_same_picture_is_recorded_once(machine, station):
    image = render("good", [41, 1]).image
    first = send(machine, png(image)).json()
    real, station.inspector = station.inspector, None  # the second time, nothing may be left to inspect with
    try:
        again = send(machine, png(image, compress_level=1)).json()  # other bytes, same picture
    finally:
        station.inspector = real
    assert again["duplicate"] is True and again["id"] == first["id"] and again["received_at"] == first["received_at"]
    assert station.monitor.parts == 1


def test_a_frame_without_a_part_goes_to_review(machine, reviewer):
    body = send(machine, png(np.full((512, 512, 3), 40, np.uint8))).json()
    assert body["verdict"] == "review" and body["findings"][0]["kind"] == "no_part"
    assert reviewer.get(f"/api/inspections/{body['id']}/picture").status_code == 200


def test_bad_uploads_get_a_plain_message(machine, station):
    r = send(machine, b"hello")
    assert r.status_code == 422 and r.json() == {"detail": "The file is not a readable PNG or JPEG picture."}
    assert send(machine, b"x" * (MAX_BYTES + 1)).status_code == 413
    assert send(machine, iter([b"x" * 2**20] * 9)).status_code == 413, "also when no length is announced"
    assert list(station.images.iterdir()) == []


def test_pictures_come_back_straight_and_as_taken(machine, operator):
    image = render("good", [41, 3]).image
    n = send(machine, png(image)).json()["id"]
    from inspection.imaging import read_image

    assert (read_image(operator.get(f"/api/inspections/{n}/picture?view=frame").content)[0] == image).all()
    r = operator.get(f"/api/inspections/{n}/picture")
    assert r.headers["content-type"] == "image/png" and len(r.content) > 10_000


# --- reviews


@pytest.fixture()
def doubtful(machine):
    return send(machine, png(np.full((512, 512, 3), 40, np.uint8))).json()["id"]


def test_a_review_carries_the_name_of_who_made_it(doubtful, reviewer, station):
    assert reviewer.get("/api/reviews/waiting").json()["count"] == 1
    r = reviewer.post(f"/api/inspections/{doubtful}/review", json={"good": False, "kind": "other", "note": "empty belt"})
    assert r.json()["review"] | {"at": 0, "id": 0} == {
        "by": "Rene",
        "good": False,
        "kind": "other",
        "note": "empty belt",
        "at": 0,
        "id": 0,
    }
    assert reviewer.get("/api/reviews/waiting").json()["count"] == 0
    last = station.store.log(limit=1)[0]
    assert (last["who"], last["action"], last["detail"]["part"]) == ("Rene", "part reviewed", doubtful)


def test_sending_a_review_twice_counts_once(doubtful, reviewer, supervisor):
    body = {"good": True}
    assert reviewer.post(f"/api/inspections/{doubtful}/review", json=body).status_code == 200
    assert reviewer.post(f"/api/inspections/{doubtful}/review", json=body).status_code == 409
    assert supervisor.post(f"/api/inspections/{doubtful}/review", json=body).status_code == 409
    assert len(reviewer.get(f"/api/inspections/{doubtful}").json()["reviews"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {}, {"good": "yes"}, {"good": 1}, {"good": None}, {"good": False}, {"good": False, "kind": "face"}, {"good": False, "kind": ["stain"]},
        {"good": True, "by": "Sven"}, {"good": True, "reviewer": "Sven"}, {"good": True, "note": "x" * 301}, {"good": True, "note": 5},
        {"good": False, "kind": "stain", "box": [1, 2, 3]}, {"good": False, "kind": "stain", "box": [-1, 0, 5, 5]},
        {"good": False, "kind": "stain", "box": [0, 0, 1e9, 5]}, {"good": True, "replaces": "1"}, {"good": True, "replaces": 77}, [], "good", None, 7,
    ],
)  # fmt: skip
def test_malformed_reviews_change_nothing(doubtful, reviewer, station, body):
    r = reviewer.post(f"/api/inspections/{doubtful}/review", json=body)
    assert r.status_code in (409, 422) and isinstance(r.json()["detail"], str)
    assert station.store.reviews_of(doubtful) == []


@pytest.mark.parametrize("raw", [b"", b"{", b"\xff\xfe", b'{"good": NaN}', b'{"good": true' + b" " * 70_000 + b"}", b"[" * 5000])
def test_broken_json_is_refused(doubtful, reviewer, station, raw):
    r = reviewer.post(f"/api/inspections/{doubtful}/review", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 413, 422) and station.store.reviews_of(doubtful) == []


# --- settings


@pytest.mark.parametrize(
    "body",
    [{"care": 9, "certainty": 1}, {"care": 0}, {"care": "0", "certainty": 1}, {"care": None, "certainty": 1}, {"care": True, "certainty": 1},
     {"care": 0, "certainty": 1, "who": "x"}, {"care": -2.01, "certainty": 0}],
)  # fmt: skip
def test_nonsense_operating_points_change_nothing(supervisor, station, body):
    assert supervisor.put("/api/operating-point", json=body).status_code == 422
    assert station.store.operating_point() is None


@pytest.mark.parametrize(
    "raw", [b'{"care": NaN, "certainty": 1}', b'{"care": Infinity, "certainty": 1}', b'{"care": 1e999, "certainty": 1}']
)
def test_numbers_that_are_no_numbers(supervisor, station, raw):
    assert supervisor.put("/api/operating-point", content=raw, headers={"Content-Type": "application/json"}).status_code == 422
    assert supervisor.get("/api/operating-point/preview?care=nan&certainty=1").status_code == 422
    assert station.store.operating_point() is None


def test_a_new_operating_point_is_recorded_and_used(supervisor, machine, station):
    before = supervisor.get("/api/operating-point").json()
    assert (before["care"], before["certainty"]) == (0, 1)
    assert supervisor.put("/api/operating-point", json={"care": 1.5, "certainty": 2.0}).status_code == 200
    after = supervisor.get("/api/operating-point").json()
    assert after["history"][0]["who"] == "Sven" and after["care"] == 1.5
    assert after["measured"]["good_to_review"]["count"] > before["measured"]["good_to_review"]["count"]
    detail = station.store.log(limit=1)[0]["detail"]
    assert (
        detail["old"] == {"care": 0.0, "certainty": 1.0}
        and detail["new"] == {"care": 1.5, "certainty": 2.0}
        and "missed_defects" in detail["expected"]
    )
    assert send(machine, png(render("good", [41, 9]).image)).json()["care"] == 1.5


@pytest.mark.parametrize("name", ["..", "%2e%2e", "../v1", "..%2f..%2fetc", "v1%00", "V1", "x" * 200, "nope", ".v2.partial"])
def test_model_names_from_outside_stay_names(supervisor, name):
    for method, path in (("GET", "comparison"), ("POST", "use")):
        assert supervisor.request(method, f"/api/models/{name}/{path}").status_code in (404, 405)


# --- the rest


def test_every_answer_carries_the_protective_headers(app, operator):
    for path in ("/api/health", "/api/line", "/api/nothing", "/"):
        h = operator.get(path).headers
        assert "default-src 'self'" in h["content-security-policy"] and h["x-content-type-options"] == "nosniff", path
    assert operator.get("/api/line").headers["cache-control"] == "no-store"


def test_the_pages_load_nothing_from_elsewhere():
    from inspection.api import PAGES

    text = "".join(p.read_text(errors="replace") for p in PAGES.rglob("*") if p.suffix in (".html", ".js", ".css"))
    import re

    outside = {u for u in re.findall(r"https?://[\w.-]+", text) if u not in ("http://www.w3.org", "https://svelte.dev")}
    assert not outside


def test_keys_must_be_long_enough(monkeypatch):
    monkeypatch.setenv("INSPECT_API_KEYS", "line:short")
    with pytest.raises(SystemExit):
        api_keys()
    monkeypatch.setenv("INSPECT_API_KEYS", "line:0123456789abcdef, desk:fedcba9876543210")
    assert set(api_keys()) == {"line", "desk"}
    monkeypatch.setenv("INSPECT_API_KEYS", "")
    assert api_keys() == {}


def test_the_demo_refuses_to_be_reachable_from_outside(monkeypatch):
    from inspection import api

    # If the check under test is ever broken, nothing may really be opened to the network.
    def served(*_, **__):
        raise AssertionError("a server would have been started")

    monkeypatch.setattr("uvicorn.run", served)
    monkeypatch.setattr(api, "Station", served)
    monkeypatch.setenv("INSPECT_HOST", "0.0.0.0")
    monkeypatch.setattr("sys.argv", ["api", "--demo"])
    with pytest.raises(SystemExit, match="only listens on this computer"):
        api.main()


def test_the_simulated_camera_feeds_the_line(station):
    demo = create_app(station, demo=True, hosts=["testserver"], takt=0.05)
    with TestClient(demo, headers={"X-Station": "1"}) as c:
        c.post("/api/session/demo", json={"role": "operator"})
        assert c.post("/api/camera/next", json={"kind": "missing_hole"}).status_code == 200
        assert c.post("/api/camera/next", json={"kind": "person"}).status_code == 422
        c.post("/api/camera", json={"running": True})
        for _ in range(100):
            time.sleep(0.1)
            line = c.get("/api/line").json()
            if len(line["parts"]) >= 3:
                break
        c.post("/api/camera", json={"running": False})
        first = line["parts"][-1]
        assert first["received_by"] == "camera" and first["findings"][0]["kind"] == "missing_hole"
        assert "truth" not in json.dumps(line)


def test_a_name_nobody_has_never_fits_a_password(monkeypatch):
    from inspection import accounts

    monkeypatch.setattr(accounts, "_NOBODY", accounts.hash_password("anything"))
    assert not accounts.password_fits("anything", None)
    assert accounts.password_fits("anything", accounts.hash_password("anything"))
