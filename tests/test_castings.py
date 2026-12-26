"""The real castings: whole parts on one side of the split, sealed parts that stay shut, and published counts that add up."""

import csv
import gzip
import json

import pytest

from eval import castings


def rows():
    with open(castings.MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def test_no_part_is_on_two_sides():
    sides = {}
    for r in rows():
        sides.setdefault(castings.part_of(r["picture"]), set()).add(r["split"])
    assert len(rows()) == 9238 and all(len(s) == 1 for s in sides.values())
    assert {p[:6] for p, s in sides.items() if s == {"later"}} == {"202403"}


def test_the_split_follows_from_its_seed_and_keeps_pictures_that_were_looked_at_out_of_the_test():
    sides = {castings.part_of(r["picture"]): r["split"] for r in rows()}
    assert castings.split_parts(sorted(sides)) == sides
    assert {s for p, s in sides.items() if p.startswith(castings.SEEN_BY_A_PERSON)} == {"train"}


@pytest.mark.parametrize("split", castings.SEALED)
def test_the_sealed_parts_stay_shut(split):
    with pytest.raises(PermissionError):
        castings.pictures("train", split)


def test_the_sealed_parts_are_opened_once(monkeypatch, tmp_path):
    monkeypatch.setattr(castings, "SUMMARY", tmp_path / "castings.json")
    monkeypatch.setattr("eval.run_sealed.git", lambda *a: " M eval/castings.py")
    with pytest.raises(SystemExit, match="uncommitted"):
        castings.run()
    (tmp_path / "castings.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        castings.run()


def test_the_published_numbers_follow_from_the_stored_scores():
    facts = json.loads(castings.SUMMARY.read_text())
    assert castings.count(facts) == facts["results"]
    assert castings.table() in (castings.ROOT / "README.md").read_text()
    with gzip.open(castings.SCORES, "rt", newline="") as f:
        scored = [r["picture"] for r in csv.DictReader(f)]
    assert sorted(scored) == sorted(p.name for p in castings.pictures(*castings.SEALED, unseal=True)), "none left out, none twice"
