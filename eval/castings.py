"""Real defects on real parts: aluminium castings from the Metal Surface Defect Dataset (Wu et al., 2025, CC BY 4.0).

    python -m eval.castings split      writes data/splits/castings.csv. Done once, before anything was trained

https://doi.org/10.57760/sciencedb.10794 holds one archive, MSDD.rar (9.1 GB). Only its folders Annotations and
JPEGImages are used; they go to data/external/msdd/MSDD/. Each picture is a 640 x 640 cut-out of a casting, coloured by mixing
shots under several lamps. Three things about it matter here:

* The file name starts with the time a part was photographed. The published split puts pictures of 327 parts on both
  sides, so it is not used. Here every part is on one side only, and the parts photographed in March are kept apart:
  they answer "does it still work a month later?".
* In every published box the lower edge repeats the right edge, so the height of a defect is lost. Training uses only
  whether a picture has a defect. The three good edges serve to check that the station points at the right place.
* One of the 9,239 pictures arrived damaged and is left out.
"""

from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from inspection.spec import ROOT

FOLDER = ROOT / "data" / "external" / "msdd" / "MSDD"
MANIFEST = ROOT / "data" / "splits" / "castings.csv"
DAMAGED = "20240205_164855_Gige[2]a"
SEALED = ("test", "later")
# Pictures of these parts were looked at while working out what is wrong with the boxes.
SEEN_BY_A_PERSON = "20240204"
KINDS = ("inclusion", "dent", "parting_line_crack", "mould_scuffing", "pockmarks", "stamp_collapse", "cut_marks", "misrun")


@dataclass(frozen=True)
class Defect:
    kind: str
    left: float  # as shares of the picture
    top: float
    right: float


@dataclass(frozen=True)
class Picture:
    name: str
    part: str
    split: str
    kinds: tuple[str, ...]  # empty: no defect was marked

    @property
    def path(self):
        return FOLDER / "JPEGImages" / f"{self.name}.jpg"

    def defects(self) -> list[Defect]:
        root = ET.parse(FOLDER / "Annotations" / f"{self.name}.xml").getroot()
        w, h = (float(root.findtext(f"size/{k}")) for k in ("width", "height"))
        out = []
        for o in root.findall("object"):
            x0, y0, x1 = (float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax"))
            out.append(Defect(o.findtext("name"), x0 / w, y0 / h, x1 / w))
        return out


def part_of(name: str) -> str:
    return re.match(r"\d{8}_\d{6}", name)[0]


def split_parts(parts: list[str], seed: int = 20261226) -> dict[str, str]:
    """A quarter of the February parts is sealed, a sixth serves to choose limits, all March parts are sealed as well."""
    out = {p: "later" for p in parts if p.startswith("202403")}
    february = sorted(p for p in parts if p not in out)
    free = [p for p in february if not p.startswith(SEEN_BY_A_PERSON)]
    order = np.random.default_rng(seed).permutation(len(free))
    test, val = round(len(february) / 4), round(len(february) / 6)
    for place, i in enumerate(order):
        out[free[i]] = "test" if place < test else "val" if place < test + val else "train"
    return out | {p: "train" for p in february if p.startswith(SEEN_BY_A_PERSON)}


def write_split():
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST.name} exists. The split is fixed once.")
    rows = []
    for f in sorted((FOLDER / "Annotations").glob("*.xml")):
        if f.stem != DAMAGED:
            rows.append((f.stem, sorted({o.findtext("name") for o in ET.parse(f).getroot().findall("object")})))
    side = split_parts(sorted({part_of(n) for n, _ in rows}))
    with open(MANIFEST, "w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["picture", "split", "defects"])
        w.writerows([n, side[part_of(n)], " ".join(kinds)] for n, kinds in rows)


def pictures(*splits: str, unseal: bool = False) -> list[Picture]:
    if not unseal and set(splits) & set(SEALED):
        raise PermissionError("the sealed pictures are opened once, by the final run")
    with open(MANIFEST, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in splits]
    return [Picture(r["picture"], part_of(r["picture"]), r["split"], tuple(r["defects"].split())) for r in rows]


if __name__ == "__main__":
    if sys.argv[1:] != ["split"]:
        raise SystemExit(__doc__)
    write_split()
