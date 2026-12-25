"""People, passwords and what each role may do.

python -m inspection.accounts add "Name" --role reviewer
python -m inspection.accounts close "Name"
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import os
import secrets
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from inspection.spec import ROOT
from inspection.store import ROLES, Store

SESSION_HOURS = 12
MIN_PASSWORD = 10
_N, _R, _P = 2**14, 8, 1

# The one place that says who may do what. "machine" is a caller with an API key and no session.
MAY = {
    "send pictures": {"machine", "operator", "supervisor"},
    "see parts": {"operator", "reviewer", "supervisor"},
    "run the line": {"operator", "supervisor"},
    "review": {"reviewer", "supervisor"},
    "see settings": {"operator", "reviewer", "supervisor"},
    "change settings": {"supervisor"},
    "train": {"supervisor"},
    "read the log": {"reviewer", "supervisor"},
}


def data_folder() -> Path:
    return Path(os.environ.get("INSPECT_DATA") or ROOT / "var")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P).hex()}"


_NOBODY = hash_password(secrets.token_hex(8))


def password_fits(password: str, stored: str | None) -> bool:
    """Takes as long for an unknown name as for a known one."""
    salt, _, digest = (stored or _NOBODY).partition("$")
    got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=_N, r=_R, p=_P).hex()
    return hmac.compare_digest(got, digest) and stored is not None


class Throttle:
    """After five wrong passwords for a name, that name has to wait. Doubles with every further failure."""

    def __init__(self, free=5, base=15.0, longest=900.0):
        self.free, self.base, self.longest = free, base, longest
        self._wrong: dict[str, tuple[int, float]] = {}

    def wait(self, name) -> float:
        count, last = self._wrong.get(name, (0, 0.0))
        if count < self.free:
            return 0.0
        return max(0.0, last + min(self.base * 2 ** (count - self.free), self.longest) - time.monotonic())

    def failed(self, name):
        if len(self._wrong) > 10_000:
            self._wrong.clear()
        self._wrong[name] = (self._wrong.get(name, (0, 0.0))[0] + 1, time.monotonic())

    def worked(self, name):
        self._wrong.pop(name, None)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def open_session(store: Store, user: dict) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(UTC) + timedelta(hours=SESSION_HOURS)
    store.open_session(token_hash(token), user, expires.isoformat(timespec="milliseconds"))
    return token


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["add", "close"])
    ap.add_argument("name")
    ap.add_argument("--role", choices=ROLES)
    args = ap.parse_args()
    store = Store(data_folder() / "station.sqlite3")
    if args.what == "close":
        store.close_account(args.name, by="command line")
        return print(f"{args.name} can no longer sign in.")
    if not args.role:
        ap.error("--role is needed")
    if not (1 <= len(args.name) <= 60 and args.name.isprintable()) or args.name in ("station", "command line"):
        ap.error("that name cannot be used")
    password = getpass.getpass("Password: ")
    if len(password) < MIN_PASSWORD:
        ap.error(f"at least {MIN_PASSWORD} characters")
    if password != getpass.getpass("Again: "):
        ap.error("the two passwords differ")
    store.add_user(args.name, args.role, hash_password(password), by="command line")
    print(f"{args.name} can sign in as {args.role}.")


if __name__ == "__main__":
    main()
