"""Judges a registered model's stored parts again and writes the numbers into its card.

For use after a change to the rules, so that a card never shows numbers from older code:

    python -m training.remeasure models/v1
"""

import sys
from pathlib import Path

from inspection import gate, registry
from inspection.decision import OperatingPoint

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    card = registry.verified_card(folder)
    card["validation"] = gate.measure(folder, "val", OperatingPoint())[0]
    card["unknown_stand_ins"] = gate.measure(folder, "proxy", OperatingPoint())[0]["unknown_passed"]
    registry.write_card(folder, card)
    for k, v in card["validation"].items():
        if "count" in v:
            print(f"{k}: {v['count']} of {v['of']}")
    print(f"unknown stand-ins passed: {card['unknown_stand_ins']['count']} of {card['unknown_stand_ins']['of']}")
