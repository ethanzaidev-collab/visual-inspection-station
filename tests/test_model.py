"""The committed model, on parts drawn for these tests alone."""

import json
import shutil

import pytest

from inspection import registry
from inspection.pipeline import Inspector
from synth.render import render

EXPECT = {
    "missing_hole": "missing_hole",
    "hole_size": "hole_size",
    "scratch": "scratch",
    "stain": "stain",
    "edge_chip": "edge_chip",
}


@pytest.mark.parametrize("kind", EXPECT)
def test_known_defects_do_not_pass(inspector, kind):
    results = [inspector.inspect(render(kind, [51, i]).image).decision for i in range(12)]
    assert all(d.verdict != "pass" for d in results)
    named = sum(any(f.kind == EXPECT[kind] and f.outcome != "allowed" for f in d.findings) for d in results)
    assert named >= 11


def test_most_good_parts_pass(inspector):
    verdicts = [inspector.inspect(render("good", [52, i]).image).decision.verdict for i in range(40)]
    assert verdicts.count("pass") >= 34 and verdicts.count("fail") <= 1


def test_the_answer_does_not_depend_on_what_came_before(inspector):
    a, b = render("scratch", [53, 0]).image, render("good", [53, 1]).image
    first = inspector.inspect(a).decision
    inspector.inspect(b)
    assert inspector.inspect(a).decision == first


def test_a_swapped_model_file_is_refused(tmp_path):
    name = registry.active_name()
    folder = tmp_path / name
    shutil.copytree(registry.MODELS / name, folder)
    data = bytearray((folder / "segmenter.onnx").read_bytes())
    data[len(data) // 2] ^= 1
    (folder / "segmenter.onnx").write_bytes(data)
    with pytest.raises(registry.ModelError):
        Inspector(folder)


@pytest.mark.parametrize("name", ["../v1", "/etc", "", "v1/..", "V1", ".", "..", "a" * 60, "no-such-model"])
def test_model_names_cannot_leave_the_folder(name):
    with pytest.raises(registry.ModelError):
        registry.folder_of(name)


def test_a_model_outside_the_folder_is_not_opened_even_if_it_exists(tmp_path):
    root = tmp_path / "models"
    for folder in (root, tmp_path / "elsewhere"):
        folder.mkdir()
    (tmp_path / "elsewhere" / "model.json").write_text("{}")
    with pytest.raises(registry.ModelError, match="not a model name"):
        registry.folder_of("../elsewhere", root)


def test_the_card_says_where_the_model_comes_from():
    card = json.loads((registry.folder_of(registry.active_name()) / "model.json").read_text())
    for key in ("trained_on", "settings", "features", "calibrated_on", "validation"):
        assert card[key], key
    assert "test" not in card["trained_on"]["split"] and "test" not in card["calibrated_on"]["split"]


def test_no_model_file_says_who_built_it_or_where():
    """The exporter writes the builder's file paths into every node unless they are taken out."""
    for f in registry.MODELS.rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            for trace in (b"/home/", b"/Users/", b"site-packages", b'File "'):
                assert trace not in data, (f.name, trace)
