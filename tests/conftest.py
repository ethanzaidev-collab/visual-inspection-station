import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from inspection import accounts
from inspection.api import create_app
from inspection.pipeline import Inspector
from inspection.station import Station

KEY = "a-test-key-of-some-length"
PEOPLE = {"operator": "Olga", "reviewer": "Rene", "supervisor": "Sven"}
PASSWORD = "correct horse battery"
HASH = accounts.hash_password(PASSWORD)


@pytest.fixture(scope="session")
def inspector():
    return Inspector.active(threads=2)


@pytest.fixture()
def station(tmp_path, inspector):
    s = Station(tmp_path / "data", inspector=inspector)
    for role, name in PEOPLE.items():
        s.store.add_user(name, role, HASH, by="test")
    yield s
    s.close()
    s.store.close()


@pytest.fixture()
def app(station):
    return create_app(station, keys={"line-1": KEY}, hosts=["testserver"])


@pytest.fixture()
def machine(app):
    with TestClient(app, headers={"X-API-Key": KEY}) as c:
        yield c


def signed_in(app, role):
    c = TestClient(app, headers={"X-Station": "1"})
    r = c.post("/api/session", json={"name": PEOPLE[role], "password": PASSWORD})
    assert r.status_code == 200, r.text
    return c


@pytest.fixture()
def operator(app):
    return signed_in(app, "operator")


@pytest.fixture()
def reviewer(app):
    return signed_in(app, "reviewer")


@pytest.fixture()
def supervisor(app):
    return signed_in(app, "supervisor")


def png(image, fmt="PNG", **kw):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, fmt, **kw)
    return buf.getvalue()
