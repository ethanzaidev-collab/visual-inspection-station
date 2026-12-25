import numpy as np
import pytest
from fastapi.testclient import TestClient

from inspection.api import _keys, create_app
from inspection.imaging import MAX_BYTES
from inspection.store import Store
from synth.render import render
from tests.conftest import png

KEY = {"X-API-Key": "a-test-key-of-some-length"}


@pytest.fixture()
def client(station):
    with TestClient(create_app(inspector=station, store=Store(":memory:"), keys={"line-1": KEY["X-API-Key"]})) as c:
        yield c


def send(client, data, headers=KEY):
    return client.post("/api/inspections", content=data, headers=headers)


def test_a_part_is_inspected_and_recorded(client):
    r = send(client, png(render("missing_hole", [41, 0]).image))
    body = r.json()
    assert r.status_code == 200 and body["verdict"] == "fail" and body["duplicate"] is False
    assert body["findings"][0]["kind"] == "missing_hole" and body["received_by"] == "line-1"
    assert body["milliseconds"]["total"] > 0


def test_the_same_picture_is_recorded_once(client):
    image = render("good", [41, 1]).image
    first = send(client, png(image)).json()
    client.app.state.inspector = None  # the second time, nothing may be left to inspect with
    # Saved again with other settings: different bytes, same picture.
    again = send(client, png(image, compress_level=1)).json()
    assert again["duplicate"] is True and again["id"] == first["id"] and again["received_at"] == first["received_at"]


def test_a_frame_without_a_part_goes_to_review(client):
    body = send(client, png(np.full((512, 512, 3), 40, np.uint8))).json()
    assert body["verdict"] == "review" and body["findings"][0]["kind"] == "no_part"


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY["X-API-Key"][:-1]}, {"Authorization": "Bearer x"}],
)
def test_every_route_but_health_needs_a_key(client, headers):
    image = png(render("good", [41, 2]).image)
    checked = 0
    for route in client.app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path == "/api/health":
            continue
        for method in route.methods - {"HEAD", "OPTIONS"}:
            assert client.request(method, path, headers=headers, content=image).status_code == 401, (method, path)
            checked += 1
    assert checked >= 2
    assert client.app.state.store.by_image("x") is None
    assert client.get("/api/health").status_code == 200


def test_bad_uploads_get_a_plain_message(client):
    r = send(client, b"hello")
    assert r.status_code == 422 and r.json() == {"detail": "The file is not a readable PNG or JPEG picture."}
    assert send(client, b"x" * (MAX_BYTES + 1)).status_code == 413


def test_keys_must_be_long_enough(monkeypatch):
    monkeypatch.setenv("INSPECT_API_KEYS", "line:short")
    with pytest.raises(SystemExit):
        _keys()
    monkeypatch.setenv("INSPECT_API_KEYS", "line:0123456789abcdef, desk:fedcba9876543210")
    assert set(_keys()) == {"line", "desk"}


def test_without_configured_keys_the_door_is_still_locked(monkeypatch, capsys):
    monkeypatch.delenv("INSPECT_API_KEYS", raising=False)
    a, b = _keys(), _keys()
    assert a["local"] != b["local"] and len(a["local"]) >= 24 and a["local"] in capsys.readouterr().err
