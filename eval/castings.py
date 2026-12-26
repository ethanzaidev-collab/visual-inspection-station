"""Real defects on real parts: aluminium castings from the Metal Surface Defect Dataset (Wu et al., 2025, CC BY 4.0).

    python -m eval.castings split      writes data/splits/castings.csv. Done once, before anything was trained
    python -m eval.castings run        the one run on the sealed parts, after training/castings.py
    python -m eval.castings            counts the stored scores of that run again. Needs neither pictures nor models

https://doi.org/10.57760/sciencedb.10794 holds one archive, MSDD.rar (9.1 GB). Only its folders Annotations and
JPEGImages are used; they go to data/external/msdd/MSDD/. Each picture is a 640 x 640 cut-out of a casting, coloured by mixing
shots under several lamps. Three things about it matter here:

* The file name starts with the time a part was photographed. The published split puts pictures of 327 parts on both
  sides, so it is not used. Here every part is on one side only, and the parts photographed in March are kept apart:
  they answer "does it still work a month later?".
* In every published box the lower edge repeats the right edge, so the height of a defect is lost. Training uses
  the three good edges (training/castings.py), and they serve to check that the right place is pointed at.
* One of the 9,239 pictures arrived damaged and is left out.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from inspection.metrics import share
from inspection.registry import RESULTS
from inspection.spec import ROOT

FOLDER = ROOT / "data" / "external" / "msdd" / "MSDD"
MANIFEST = ROOT / "data" / "splits" / "castings.csv"
LIMITS, SCORES, SUMMARY = (RESULTS / f"castings{x}" for x in ("-limits.json", ".csv.gz", ".json"))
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


def combine(heads: np.ndarray, net: np.ndarray) -> np.ndarray:
    """One score per picture from scores per kind of defect (pictures x kinds, as log odds).

    Both finders are heard equally, and suspicions add up: the score rises with the chance that any kind is there.
    """
    return np.logaddexp(0, 0.5 * heads + 0.5 * net).sum(-1)


GOOD_PICTURES = 1000  # for the comparison with good parts alone


def run():
    """Opens the sealed parts, once, and stores what every method said about every picture."""
    if SUMMARY.exists():
        raise SystemExit(f"{SUMMARY.name} exists. The sealed parts are opened once.")
    from eval.run_sealed import git

    if git("status", "--porcelain"):
        raise SystemExit("There are uncommitted changes. Commit first, so that the result belongs to a known state.")
    import torch

    from eval import visa
    from training import castings as t

    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    finder, cells = t.Finder(), visa.reader(int(os.environ.get("THREADS", "8")))

    def small(p: Picture) -> np.ndarray:
        """The picture at the size the comparison on VisA was made with."""
        from PIL import Image

        with Image.open(p.path) as img:
            return np.asarray(img.convert("RGB").resize((896, 672), Image.Resampling.LANCZOS))

    known = pictures("train", "val")
    good = [i for i, p in enumerate(known) if p.split == "train" and not p.kinds]
    good = np.sort(np.random.default_rng(0).choice(good, GOOD_PICTURES, replace=False))
    owner = np.unique([known[i].part for i in good], return_inverse=True)[1]
    stored = np.load(t.OUT / f"L{t.LAYERS[1]}.npy", mmap_mode="r")
    memory = {
        "dinov2": visa.remember([lambda i=i: stored[i].astype(np.float32) for i in good], owner, spots=10),
        "resnet18": visa.remember([lambda i=i: cells(small(known[i])) for i in good], owner, spots=20),
    }
    print({k: (round(m.limit, 4), m.promise) for k, m in memory.items()}, flush=True)

    sealed = pictures(*SEALED, unseal=True)
    head = ["picture", *(f"heads {k}" for k in KINDS), *(f"net {k}" for k in KINDS), "x", "y", "dinov2", "resnet18"]
    rows = []
    for n, p in enumerate(sealed):
        tokens = finder.read(p)
        heads, net = finder.look(p, tokens)
        a, b = t.pool(heads).mean(0).numpy(), t.pool(net[None])[0].numpy()
        kind = int((0.5 * a + 0.5 * b).argmax())
        side = net.shape[-1]
        wide = torch.nn.functional.interpolate(heads.mean(0)[None, kind][None], size=(side, side), mode="bilinear")[0, 0]
        y, x = divmod(int((0.5 * wide + 0.5 * net[kind]).argmax()), side)
        odd = visa.unusual(tokens[1], memory["dinov2"].bank, 10), visa.unusual(cells(small(p)), memory["resnet18"].bank, 20)
        rows.append([p.name, *a, *b, (x + 0.5) / side, (y + 0.5) / side, *odd])
        if n % 200 == 0:
            print(n, "of", len(sealed), flush=True)
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(head)
    w.writerows([r[0], *(f"{v:.4f}" for v in r[1:])] for r in rows)
    SCORES.write_bytes(gzip.compress(text.getvalue().encode(), 9, mtime=0))
    facts = {
        "dataset": "Metal Surface Defect Dataset (Wu et al., 2025)",
        "license": "CC BY 4.0",
        "commit": git("rev-parse", "--short", "HEAD"),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "good_part_limits": {k: {"limit": round(m.limit, 4), "promise": m.promise} for k, m in memory.items()},
        "where": where_from([p.defects() for p in sealed], rows),
    }
    SUMMARY.write_text(json.dumps(facts | {"results": count(facts)}, indent=1) + "\n")
    print(table())


def where_from(defects, rows) -> dict:
    """picture: did the strongest spot lie in the columns of a marked defect, below its upper edge?"""
    out = {}
    for marked, r in zip(defects, rows, strict=True):
        x, y = r[1 + 2 * len(KINDS)], r[2 + 2 * len(KINDS)]
        if marked:
            out[r[0]] = any(d.left - 0.02 <= x <= d.right + 0.02 and y >= d.top - 0.02 for d in marked)
    return out


def count(facts: dict) -> dict:
    """Everything that is published, from the stored scores."""
    from eval.visa import auroc

    limits = json.loads(LIMITS.read_text())
    truth = {p.name: p for p in pictures(*SEALED, unseal=True)}
    with gzip.open(SCORES, "rt", newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    out = {}
    for split in SEALED:
        mine = [r for r in rows if truth[r["picture"]].split == split]
        heads, net = (np.array([[float(r[f"{m} {k}"]) for k in KINDS] for r in mine]) for m in ("heads", "net"))
        both = combine(heads, net)
        kinds = [truth[r["picture"]].kinds for r in mine]
        bad = np.array([bool(k) for k in kinds])
        part = np.array([truth[r["picture"]].part for r in mine])
        right = np.array([facts["where"].get(r["picture"], False) for r in mine])

        def judged(score, limit, bad=bad):
            return {
                "found": share(int((score[bad] > limit).sum()), int(bad.sum())),
                "false_alarms": share(int((score[~bad] > limit).sum()), int((~bad).sum())),
            }

        mid = limits["5%"]["limit"]
        caught = [bool((both[(part == q) & bad] > mid).any()) for q in np.unique(part[bad])]
        out[split] = {
            "parts": len(np.unique(part)),
            "auroc": {
                "both": round(auroc(both[~bad], both[bad]), 4),
                "heads": round(auroc(heads.max(1)[~bad], heads.max(1)[bad]), 4),
                "net": round(auroc(net.max(1)[~bad], net.max(1)[bad]), 4),
            },
            "at": {name: judged(both, v["limit"]) for name, v in limits.items()},
            "per_kind": {
                k: share(
                    int(sum(v > mid for v, has in zip(both, kinds, strict=True) if k in has)), sum(k in has for has in kinds)
                )
                for k in KINDS
            },
            "defective_parts_caught": share(sum(caught), len(caught)),
            "right_place": share(int((right & (both > mid) & bad).sum()), int(((both > mid) & bad).sum())),
        }
        for name, v in facts["good_part_limits"].items():
            score = np.array([float(r[name]) for r in mine])
            out[split][f"good_parts_only_{name}"] = {"auroc": round(auroc(score[~bad], score[bad]), 4)} | judged(
                score, v["limit"]
            )
    return out


def _of(s: dict) -> str:
    return f"{s['count']} of {s['of']} ({s['share']:.0%})"


def table() -> str:
    r = json.loads(SUMMARY.read_text())["results"]
    a, b = (r[s] for s in SEALED)
    lines = [f"| | {a['parts']} parts from the same weeks | {b['parts']} parts a month later |", "|---|---|---|"]
    lines.append(f"| Area under the ROC curve | {a['auroc']['both']:.3f} | {b['auroc']['both']:.3f} |")
    for name in a["at"]:
        x, y = a["at"][name], b["at"][name]
        lines.append(f"| Limit for {name} false alarms: defective pictures found | {_of(x['found'])} | {_of(y['found'])} |")
        lines.append(f"| ... good pictures flagged | {_of(x['false_alarms'])} | {_of(y['false_alarms'])} |")
    lines.append(
        f"| Defective parts with at least one defect found, at 5% | {_of(a['defective_parts_caught'])} | {_of(b['defective_parts_caught'])} |"
    )
    lines.append(f"| Found ones pointed at in the right place, at 5% | {_of(a['right_place'])} | {_of(b['right_place'])} |")
    for name, what in (("dinov2", "DINOv2-S"), ("resnet18", "ResNet-18")):
        x, y = (s[f"good_parts_only_{name}"] for s in (a, b))
        lines.append(f"| Learning from good pictures only, {what}: found | {_of(x['found'])} | {_of(y['found'])} |")
        lines.append(f"| ... good pictures flagged | {_of(x['false_alarms'])} | {_of(y['false_alarms'])} |")
    return "\n".join(lines)


def main():
    if sys.argv[1:] == ["split"]:
        write_split()
    elif sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:]:
        raise SystemExit(__doc__)
    else:
        facts = json.loads(SUMMARY.read_text())
        if count(facts) != facts["results"]:
            raise SystemExit("The stored scores do not give the published numbers.")
        print(table())


if __name__ == "__main__":
    main()
