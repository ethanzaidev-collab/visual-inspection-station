"""Inspection records, in one SQLite file. The same picture is recorded once, however often it is sent."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY,
    image_sha256 TEXT NOT NULL UNIQUE,
    received_at TEXT NOT NULL,
    received_by TEXT NOT NULL,
    model TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'fail', 'review')),
    headline TEXT NOT NULL,
    findings TEXT NOT NULL,
    milliseconds TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)

    @staticmethod
    def _out(row) -> dict:
        d = dict(row)
        d["findings"], d["milliseconds"] = json.loads(d["findings"]), json.loads(d["milliseconds"])
        return d

    def by_image(self, sha256: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM inspections WHERE image_sha256 = ?", (sha256,)).fetchone()
        return self._out(row) if row else None

    def add(self, *, image_sha256, received_by, model, verdict, headline, findings, milliseconds) -> tuple[dict, bool]:
        """Returns the record and whether it is new. Two senders racing with one picture get one record."""
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO inspections (image_sha256, received_at, received_by, model, verdict, headline, findings, milliseconds)"
                " VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (image_sha256) DO NOTHING",
                (
                    image_sha256, datetime.now(UTC).isoformat(timespec="milliseconds"), received_by, model, verdict, headline,
                    json.dumps(findings), json.dumps(milliseconds),
                ),
            )  # fmt: skip
            row = self._db.execute("SELECT * FROM inspections WHERE image_sha256 = ?", (image_sha256,)).fetchone()
        return self._out(row), cur.rowcount == 1

    def close(self):
        self._db.close()
