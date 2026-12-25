"""The data: same seed, same picture; splits that do not overlap; a sealed test split."""

import numpy as np
import pytest

from synth.dataset import COUNTS, read_manifest, seed_of
from synth.render import KNOWN_DEFECTS, MASK_CLASSES, PROXY_DEFECTS, UNSEEN_DEFECTS, render

SPLITS = ("train", "val", "val_proxy", "test", "tiny")


def test_same_seed_same_picture():
    for kind in ("good", "scratch", "rust"):
        a, b = render(kind, [1, 2, 3]), render(kind, [1, 2, 3])
        assert (a.image == b.image).all() and (a.masks == b.masks).all() and a.truth == b.truth
    assert (render("good", [1]).image != render("good", [2]).image).any()


@pytest.mark.parametrize("split", SPLITS)
def test_manifest_matches_the_recipe(split):
    rows = read_manifest(split)
    assert {k: sum(r["kind"] == k for r in rows) for k in COUNTS[split]} == COUNTS[split]
    assert len({r["id"] for r in rows}) == len(rows)
    assert all((r["label"] == "good") == (r["kind"] == "good") for r in rows)


def test_no_picture_is_in_two_splits():
    hashes = [r["pixels_sha256"] for s in SPLITS for r in read_manifest(s)]
    assert len(set(hashes)) == len(hashes)
    seeds = [tuple(r["seed"]) for s in SPLITS for r in read_manifest(s)]
    assert len(set(seeds)) == len(seeds)


def test_unseen_defects_appear_only_in_the_test_split():
    for split in ("train", "val", "val_proxy", "tiny"):
        assert not {r["kind"] for r in read_manifest(split)} & set(UNSEEN_DEFECTS)
    assert set(UNSEEN_DEFECTS) <= {r["kind"] for r in read_manifest("test")}
    assert not set(PROXY_DEFECTS) & set(UNSEEN_DEFECTS)


def test_training_code_cannot_open_the_test_split(monkeypatch):
    """Reading the manifest is made to fail too, so that a broken lock is noticed without opening anything."""
    pytest.importorskip("torch")
    from training import cache, calibrate

    def opened(split):
        raise AssertionError(f"the {split} split was opened")

    monkeypatch.setattr(cache, "read_manifest", opened)
    monkeypatch.setattr(calibrate, "read_manifest", opened)
    with pytest.raises(PermissionError):
        cache.load_split("test")
    with pytest.raises(PermissionError):
        calibrate.collect(None, "test", None)


def test_labels_follow_the_acceptance_limits():
    from inspection.spec import PART

    limits = PART.acceptance
    for split in ("train", "val", "test"):
        for r in read_manifest(split):
            t, marks = r["truth"], r["truth"].get("allowed_marks", {})
            assert marks.get("scratch_length_mm", 0) < limits["scratch_length_mm"]
            assert marks.get("stain_area_mm2", 0) < limits["stain_area_mm2"]
            if r["kind"] == "scratch":
                assert t["scratch_length_mm"] > limits["scratch_length_mm"]
            if r["kind"] == "stain":
                assert t["stain_area_mm2"] > limits["stain_area_mm2"]
            if r["kind"] == "edge_chip":
                assert t["edge_chip_depth_mm"] > limits["edge_chip_depth_mm"]
            wrong = [
                n for n, d in t["diameters_mm"].items() if abs(d - PART.holes[n].diameter) > limits["hole_diameter_tolerance_mm"]
            ]
            assert len(wrong) == (r["kind"] == "hole_size")


@pytest.mark.parametrize("kind,plane", [("scratch", 0), ("edge_chip", 1), ("stain", 2), ("missing_hole", 3)])
def test_every_known_defect_is_drawn_and_marked(kind, plane):
    assert MASK_CLASSES[plane] == kind and kind in KNOWN_DEFECTS
    for i in range(5):
        assert render(kind, [11, i]).masks[plane].sum() > 20


@pytest.mark.parametrize("kind", UNSEEN_DEFECTS + PROXY_DEFECTS)
def test_unknown_defects_are_visible_but_never_labelled_for_training(kind):
    for i in range(5):
        r = render(kind, [12, i])
        assert r.unseen_mask.sum() / 16 > 2, "at least 2 mm2 of the plate must look different"
        assert r.label == "defective"


def test_sample_pictures_match_a_fresh_render():
    """Other library versions may round a pixel differently. They must not draw another picture."""
    from PIL import Image

    from inspection.spec import ROOT

    files = sorted((ROOT / "data" / "samples").glob("*.png"))
    assert len(files) >= 10
    for f in files:
        kind, i = f.stem.rsplit("-", 1)
        diff = np.abs(np.asarray(Image.open(f)).astype(int) - render(kind, [303, int(i)]).image)
        assert diff.max() <= 2 and diff.mean() < 0.01, f.name


def test_seeds_are_what_the_ids_say():
    row = read_manifest("val")[1001]
    assert row["seed"] == seed_of("val", row["kind"], 1)
