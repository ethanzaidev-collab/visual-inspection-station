import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from inspection.store import Conflict, Store

RECORD = dict(
    received_by="a", model="v1", care=0, certainty=1, tightened=0, verdict="review", headline="h", findings=[], evidence=None, stats={},
    milliseconds={"total": 1.0},
)  # fmt: skip


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "s.sqlite3")


def part(store, sha="x"):
    return store.add_inspection(image_sha256=sha, **RECORD)[0]["id"]


def test_only_the_first_of_many_simultaneous_senders_makes_a_record(store):
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: store.add_inspection(image_sha256="same", **RECORD), range(40)))
    assert sum(new for _, new in got) == 1 and len({r["id"] for r, _ in got}) == 1


def test_records_survive_a_restart(tmp_path):
    a = Store(tmp_path / "s.sqlite3")
    part(a)
    first = a.by_image("x")
    a.close()
    assert Store(tmp_path / "s.sqlite3").by_image("x") == first


def test_two_people_cannot_both_be_the_first_to_review(store):
    n = part(store)

    def go(who):
        try:
            store.add_review(n, who, good=True, kind=None, box=None, note="", replaces=None)
            return True
        except Conflict:
            return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(go, "abcdefghij")) == 1
    assert len(store.reviews_of(n)) == 1 and store.waiting_count() == 0


def test_a_changed_review_keeps_the_old_one(store):
    n = part(store)
    first = store.add_review(n, "ann", good=True, kind=None, box=None, note="", replaces=None)
    second = store.add_review(n, "bob", good=False, kind="stain", box=[1, 2, 3, 4], note="oily", replaces=first["review_id"])
    assert (second["reviewer"], second["good"], second["kind"]) == ("bob", 0, "stain")
    assert [r["reviewer"] for r in store.reviews_of(n)] == ["ann", "bob"]
    with pytest.raises(Conflict):
        store.add_review(n, "cat", good=True, kind=None, box=None, note="", replaces=first["review_id"])


@pytest.mark.parametrize("table", ["reviews", "operating_points", "activations", "log", "inspections"])
def test_history_cannot_be_rewritten(store, table):
    n = part(store)
    store.add_review(n, "ann", good=True, kind=None, box=None, note="", replaces=None)
    store.set_operating_point("sue", 1.0, 1.0, {}, {})
    store.activate("sue", "v2", "v1", {}, "model put in use")
    for sql in (f"DELETE FROM {table}", f"UPDATE {table} SET id = id + 100"):
        with pytest.raises(sqlite3.IntegrityError, match="only be added to"):
            store._db.execute(sql)


def test_an_edited_log_is_noticed(store):
    for i in range(6):
        store.note("ann", "did something", n=i)
    assert store.log_is_intact() == (True, 6)
    for damage, at in (
        ("UPDATE log SET who = 'eve' WHERE id = 4", 4),
        ("DELETE FROM log WHERE id = 3", 3),
        ("UPDATE log SET previous = 'x' WHERE id = 5", 5),
    ):
        store._db.execute("DROP TRIGGER IF EXISTS log_no_update")
        store._db.execute("DROP TRIGGER IF EXISTS log_no_delete")
        store._db.execute("BEGIN")
        store._db.execute(damage)
        assert store.log_is_intact() == (False, at)
        store._db.execute("ROLLBACK")


def test_a_change_and_its_log_entry_stand_or_fall_together(store, monkeypatch):
    n = part(store)
    monkeypatch.setattr(Store, "_write", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        store.add_review(n, "ann", good=True, kind=None, box=None, note="", replaces=None)
    assert store.reviews_of(n) == []


def test_only_one_training_at_a_time(store):
    store.start_job("sue", "v2", "v1", 10)
    with pytest.raises(Conflict):
        store.start_job("sue", "v3", "v1", 10)


def test_a_session_ends_with_its_account_even_if_the_session_was_left_behind(store):
    store.add_user("ann", "reviewer", "x", by="t")
    store.open_session("token", store.user("ann"), "2999-01-01")
    assert store.session_user("token")["name"] == "ann"
    store._db.execute("UPDATE users SET active = 0")
    assert store.session_user("token") is None


def test_a_session_runs_out(store):
    store.add_user("ann", "reviewer", "x", by="t")
    store.open_session("token", store.user("ann"), "2020-01-01")
    assert store.session_user("token") is None
