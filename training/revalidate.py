"""Measures a registered model again on the validation splits and writes the numbers into its card.

For use after a change to the rules, so that a card never shows numbers from older code:

    python -m training.revalidate v1
"""

from __future__ import annotations

import argparse
import json

from inspection import registry
from inspection.decision import Thresholds
from training.calibrate import collect, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    folder = registry.folder_of(ap.parse_args().name)
    card = registry.verified_card(folder)
    t = Thresholds.from_dict(json.loads((folder / "thresholds.json").read_text()))
    card["validation"] = report(*collect(folder, card["calibrated_on"]["splits"], t), folder, t)
    if proxy := card["settings"].get("proxy_split"):
        card["unknown_stand_ins"] = report(*collect(folder, [proxy], t), folder, t)["per_defect"]
    registry.write_card(folder, card)
    v = card["validation"]
    print({k: f"{x['count']}/{x['of']}" for k, x in v.items() if "count" in x})
    for part in (v["per_defect"], card["unknown_stand_ins"] or {}):
        print(
            {k: (x["passed"]["count"], x["rejected"], x["to_review"]) for k, x in part.items()}, "(passed, rejected, to review)"
        )


if __name__ == "__main__":
    main()
