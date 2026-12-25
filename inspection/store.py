"""Everything the station remembers, in one SQLite file.

Reviews, settings, model changes and the log are only ever added to. Each change and its log entry are
written in one transaction, and every log entry carries the hash of the one before it, so that an edit
made behind the station's back shows.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROLES = ("operator", "reviewer", "supervisor")
JSON_COLUMNS = {"findings", "evidence", "stats", "milliseconds", "box", "detail", "causes", "comparison"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, password TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
    role TEXT NOT NULL CHECK (role IN ('operator', 'reviewer', 'supervisor'))
);
CREATE TABLE IF NOT EXISTS sessions (
    token_sha256 TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users, expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY, image_sha256 TEXT NOT NULL UNIQUE, received_at TEXT NOT NULL, received_by TEXT NOT NULL,
    model TEXT NOT NULL, care REAL NOT NULL, certainty REAL NOT NULL, tightened INTEGER NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'fail', 'review')), headline TEXT NOT NULL, findings TEXT NOT NULL,
    evidence TEXT NOT NULL, stats TEXT NOT NULL, milliseconds TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS inspections_time ON inspections (received_at);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspections, at TEXT NOT NULL, reviewer TEXT NOT NULL,
    good INTEGER NOT NULL, kind TEXT, box TEXT NOT NULL, note TEXT NOT NULL, replaces INTEGER UNIQUE REFERENCES reviews
);
CREATE UNIQUE INDEX IF NOT EXISTS one_first_review ON reviews (inspection_id) WHERE replaces IS NULL;
CREATE TABLE IF NOT EXISTS operating_points (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, who TEXT NOT NULL, care REAL NOT NULL, certainty REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS activations (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, who TEXT NOT NULL, model TEXT NOT NULL, comparison TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drift (
    id INTEGER PRIMARY KEY, began_at TEXT NOT NULL, ended_at TEXT, causes TEXT NOT NULL, first_part INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL UNIQUE, base TEXT NOT NULL, who TEXT NOT NULL, started_at TEXT NOT NULL,
    ended_at TEXT, state TEXT NOT NULL CHECK (state IN ('running', 'done', 'failed')), message TEXT NOT NULL, reviewed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL,
    previous TEXT NOT NULL, hash TEXT NOT NULL
);
""" + "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} BEGIN SELECT RAISE(ABORT, '{t} can only be added to'); END;"
    for t in ("reviews", "operating_points", "activations", "log", "inspections")
    for op in ("UPDATE", "DELETE")
)
LATEST = "(SELECT * FROM reviews r WHERE NOT EXISTS (SELECT 1 FROM reviews n WHERE n.replaces = r.id))"


class Conflict(Exception):
    """Someone else changed the same thing first."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _entry_hash(previous, at, who, action, detail) -> str:
    return hashlib.sha256(json.dumps([previous, at, who, action, detail]).encode()).hexdigest()


def _out(row) -> dict | None:
    if row is None:
        return None
    return {k: json.loads(row[k]) if k in JSON_COLUMNS and row[k] is not None else row[k] for k in row.keys()}  # noqa: SIM118


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(SCHEMA)

    def close(self):
        self._db.close()

    @contextmanager
    def _change(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _all(self, sql, *args) -> list[dict]:
        with self._lock:
            return [_out(r) for r in self._db.execute(sql, args)]

    def _one(self, sql, *args) -> dict | None:
        with self._lock:
            return _out(self._db.execute(sql, args).fetchone())

    # --- the log

    def _write(self, db, who, action, **detail):
        at, text = now(), json.dumps(detail, sort_keys=True)
        last = db.execute("SELECT hash FROM log ORDER BY id DESC LIMIT 1").fetchone()
        previous = last["hash"] if last else ""
        db.execute(
            "INSERT INTO log (at, who, action, detail, previous, hash) VALUES (?,?,?,?,?,?)",
            (at, who, action, text, previous, _entry_hash(previous, at, who, action, text)),
        )

    def note(self, who, action, **detail):
        with self._change() as db:
            self._write(db, who, action, **detail)

    def log(self, before: int | None = None, limit: int = 100) -> list[dict]:
        return self._all(
            "SELECT id, at, who, action, detail FROM log WHERE id < ? ORDER BY id DESC LIMIT ?",
            before or 1 << 60,
            min(limit, 500),
        )

    def log_is_intact(self) -> tuple[bool, int]:
        """Whether every entry still follows from the one before, and how many there are (or where it breaks)."""
        previous, expected = "", 1
        with self._lock:
            rows = self._db.execute("SELECT * FROM log ORDER BY id").fetchall()
        for r in rows:
            if (
                r["id"] != expected
                or r["previous"] != previous
                or r["hash"] != _entry_hash(previous, r["at"], r["who"], r["action"], r["detail"])
            ):
                return False, expected
            previous, expected = r["hash"], expected + 1
        return True, len(rows)

    # --- people

    def add_user(self, name, role, password_hash, by):
        with self._change() as db:
            db.execute("INSERT INTO users (name, role, password) VALUES (?,?,?)", (name, role, password_hash))
            self._write(db, by, "account added", name=name, role=role)

    def user(self, name) -> dict | None:
        return self._one("SELECT * FROM users WHERE name = ? AND active = 1", name)

    def close_account(self, name, by):
        with self._change() as db:
            if db.execute("UPDATE users SET active = 0 WHERE name = ? AND active = 1", (name,)).rowcount != 1:
                raise KeyError(name)
            db.execute("DELETE FROM sessions WHERE user_id = (SELECT id FROM users WHERE name = ?)", (name,))
            self._write(db, by, "account closed", name=name)

    def open_session(self, token_sha256, user, expires_at):
        with self._change() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (now(),))
            db.execute("INSERT INTO sessions VALUES (?,?,?)", (token_sha256, user["id"], expires_at))
            self._write(db, user["name"], "signed in")

    def session_user(self, token_sha256) -> dict | None:
        return self._one(
            "SELECT u.id, u.name, u.role FROM sessions s JOIN users u ON u.id = s.user_id"
            " WHERE s.token_sha256 = ? AND s.expires_at > ? AND u.active = 1",
            token_sha256, now(),
        )  # fmt: skip

    def end_session(self, token_sha256):
        with self._change() as db:
            db.execute("DELETE FROM sessions WHERE token_sha256 = ?", (token_sha256,))

    # --- inspections

    _WITH_REVIEW = (
        "SELECT i.*, r.id AS review_id, r.reviewer, r.at AS reviewed_at, r.good, r.kind, r.note"
        f" FROM inspections i LEFT JOIN {LATEST} r ON r.inspection_id = i.id"
    )

    def by_image(self, sha256: str) -> dict | None:
        return self._one(self._WITH_REVIEW + " WHERE i.image_sha256 = ?", sha256)

    def inspection(self, number: int) -> dict | None:
        return self._one(self._WITH_REVIEW + " WHERE i.id = ?", number)

    def add_inspection(self, **record) -> tuple[dict, bool]:
        """Returns the record and whether it is new. Two senders racing with one picture get one record."""
        record = {"received_at": now(), **record}
        values = [json.dumps(v) if k in JSON_COLUMNS else v for k, v in record.items()]
        with self._change() as db:
            cur = db.execute(
                f"INSERT INTO inspections ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})"
                " ON CONFLICT (image_sha256) DO NOTHING",
                values,
            )
            new = cur.rowcount == 1
        return self.by_image(record["image_sha256"]), new

    def recent(self, after: int = 0, limit: int = 30) -> list[dict]:
        return self._all(self._WITH_REVIEW + " WHERE i.id > ? ORDER BY i.id DESC LIMIT ?", after, min(limit, 200))

    def between(self, start: str, end: str) -> list[dict]:
        return self._all(self._WITH_REVIEW + " WHERE i.received_at >= ? AND i.received_at < ? ORDER BY i.id", start, end)

    def counts(self, start: str, end: str) -> list[dict]:
        """How many parts had which verdict and which review (good is null without one)."""
        return self._all(
            f"SELECT i.verdict, r.good, count(*) AS n FROM inspections i LEFT JOIN {LATEST} r ON r.inspection_id = i.id"
            " WHERE i.received_at >= ? AND i.received_at < ? GROUP BY i.verdict, r.good",
            start, end,
        )  # fmt: skip

    def last_times(self, start: str, end: str, limit: int = 200) -> list[float]:
        rows = self._all(
            "SELECT milliseconds FROM inspections WHERE received_at >= ? AND received_at < ? ORDER BY received_at DESC LIMIT ?",
            start, end, limit,
        )  # fmt: skip
        return [r["milliseconds"]["total"] for r in rows]

    def waiting(self, limit: int = 200) -> list[dict]:
        return self._all(self._WITH_REVIEW + " WHERE i.verdict = 'review' AND r.id IS NULL ORDER BY i.id LIMIT ?", limit)

    def waiting_count(self) -> int:
        return self._one(
            "SELECT count(*) AS n FROM inspections i WHERE verdict = 'review'"
            " AND NOT EXISTS (SELECT 1 FROM reviews r WHERE r.inspection_id = i.id)"
        )["n"]

    def last_stats(self, limit: int = 60) -> list[dict]:
        rows = self._all("SELECT stats, model FROM inspections ORDER BY id DESC LIMIT ?", limit)
        return rows[::-1]

    # --- reviews

    def add_review(self, inspection_id: int, reviewer: str, *, good: bool, kind, box, note: str, replaces: int | None) -> dict:
        """``replaces`` is the review the person was looking at, or None. Raises Conflict if that is out of date."""
        with self._change() as db:
            current = db.execute(f"SELECT id FROM {LATEST} WHERE inspection_id = ?", (inspection_id,)).fetchone()
            if (current["id"] if current else None) != replaces:
                raise Conflict("Someone else has reviewed this part in the meantime.")
            db.execute(
                "INSERT INTO reviews (inspection_id, at, reviewer, good, kind, box, note, replaces) VALUES (?,?,?,?,?,?,?,?)",
                (inspection_id, now(), reviewer, int(good), kind, json.dumps(box), note, replaces),
            )
            action = "review changed" if replaces else "part reviewed"
            self._write(db, reviewer, action, part=inspection_id, result="good" if good else "defective", kind=kind, note=note)
        return self.inspection(inspection_id)

    def reviews_of(self, inspection_id: int) -> list[dict]:
        return self._all("SELECT * FROM reviews WHERE inspection_id = ? ORDER BY id", inspection_id)

    def reviewed(self) -> list[dict]:
        return self._all(
            f"SELECT i.id, i.image_sha256, r.good, r.kind, r.box FROM inspections i JOIN {LATEST} r ON r.inspection_id = i.id ORDER BY i.id"
        )

    # --- settings and models

    def operating_point(self) -> dict | None:
        return self._one("SELECT * FROM operating_points ORDER BY id DESC LIMIT 1")

    def operating_points(self, limit=50) -> list[dict]:
        return self._all("SELECT * FROM operating_points ORDER BY id DESC LIMIT ?", limit)

    def set_operating_point(self, who, care, certainty, old: dict, expected: dict):
        with self._change() as db:
            db.execute("INSERT INTO operating_points (at, who, care, certainty) VALUES (?,?,?,?)", (now(), who, care, certainty))
            self._write(
                db, who, "operating point changed", old=old, new={"care": care, "certainty": certainty}, expected=expected
            )

    def activations(self) -> list[dict]:
        return self._all("SELECT * FROM activations ORDER BY id DESC")

    def activate(self, who, model, previous, comparison, action):
        with self._change() as db:
            db.execute(
                "INSERT INTO activations (at, who, model, comparison) VALUES (?,?,?,?)",
                (now(), who, model, json.dumps(comparison)),
            )
            self._write(db, who, action, old=previous, new=model)

    # --- drift

    def drift_began(self, causes, part):
        with self._change() as db:
            db.execute("INSERT INTO drift (began_at, causes, first_part) VALUES (?,?,?)", (now(), json.dumps(causes), part))
            self._write(db, "station", "drift noticed", causes=causes, part=part)

    def drift_ended(self, part):
        with self._change() as db:
            db.execute("UPDATE drift SET ended_at = ? WHERE ended_at IS NULL", (now(),))
            self._write(db, "station", "drift over", part=part)

    def open_drift(self) -> dict | None:
        return self._one("SELECT * FROM drift WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1")

    def drift_between(self, start, end) -> list[dict]:
        return self._all("SELECT * FROM drift WHERE began_at < ? AND (ended_at IS NULL OR ended_at >= ?) ORDER BY id", end, start)

    # --- training jobs

    def start_job(self, who, model, base, reviewed) -> int:
        with self._change() as db:
            if db.execute("SELECT 1 FROM jobs WHERE state = 'running'").fetchone():
                raise Conflict("A model is already being trained.")
            cur = db.execute(
                "INSERT INTO jobs (model, base, who, started_at, state, message, reviewed) VALUES (?,?,?,?,'running','',?)",
                (model, base, who, now(), reviewed),
            )
            self._write(db, who, "training started", model=model, base=base, reviewed_parts=reviewed)
            return cur.lastrowid

    def end_job(self, number, state, message):
        with self._change() as db:
            db.execute("UPDATE jobs SET state = ?, message = ?, ended_at = ? WHERE id = ?", (state, message, now(), number))
            model = db.execute("SELECT model FROM jobs WHERE id = ?", (number,)).fetchone()["model"]
            self._write(db, "station", f"training {state}", model=model, message=message)

    def jobs(self) -> list[dict]:
        return self._all("SELECT * FROM jobs ORDER BY id DESC LIMIT 20")
