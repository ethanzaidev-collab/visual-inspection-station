"""Fails if an installed package is under a copyleft or non-commercial license, or names none."""

from __future__ import annotations

import re
import sys
from importlib.metadata import distributions

# Strong copyleft and non-commercial terms cannot be combined with this repository's MIT license.
BAD = re.compile(r"\b(A?GPL|LGPL|SSPL|MPL|EUPL|CC[- ]BY[- ]NC|non-?commercial)|GNU (Affero|Lesser|General)|Mozilla Public", re.I)
# Checked by hand; the package metadata alone does not settle these.
REVIEWED = {
    "certifi": "MPL-2.0 covers the list of certificates it carries; a development tool (httpx) pulls it in",
}


def license_of(meta) -> str:
    named = meta.get("License-Expression") or " / ".join(
        c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
    )
    # Some packages paste the whole license text here: its first line names it.
    return named or (meta.get("License") or "").strip().split("\n")[0]


def main() -> int:
    failed = 0
    for d in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
        name, text = d.metadata["Name"], license_of(d.metadata)
        note = REVIEWED.get(name.lower())
        bad = not note and (not text or BAD.search(text))
        failed += bool(bad)
        print(f"{'FAIL' if bad else 'note' if note else 'ok':5}{name:24}{(note or text or 'no license named')[:110]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
