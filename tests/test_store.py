from concurrent.futures import ThreadPoolExecutor

from inspection.store import Store

RECORD = {"received_by": "a", "model": "v1", "verdict": "pass", "headline": "", "findings": [], "milliseconds": {}}


def test_only_the_first_of_many_simultaneous_senders_makes_a_record(tmp_path):
    store = Store(tmp_path / "s.sqlite3")
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: store.add(image_sha256="same", **RECORD), range(40)))
    assert sum(new for _, new in got) == 1 and len({r["id"] for r, _ in got}) == 1


def test_records_survive_a_restart(tmp_path):
    store = Store(tmp_path / "s.sqlite3")
    first, _ = store.add(image_sha256="x", **RECORD)
    store.close()
    assert Store(tmp_path / "s.sqlite3").by_image("x") == first
