"""Removes what PyTorch's exporter writes into a model about the machine it ran on.

Every node carries the Python stack that created it, with full file paths and so the user's name.
"""

from __future__ import annotations

from pathlib import Path

import onnx


def _strip(graph):
    for item in (graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer):
        item.ClearField("doc_string")
        item.ClearField("metadata_props")
    for node in graph.node:
        for a in node.attribute:
            for sub in (a.g, *a.graphs):
                if sub.node:
                    _strip(sub)


def strip_metadata(path: Path):
    model = onnx.load(path)
    model.ClearField("doc_string")
    model.ClearField("metadata_props")
    _strip(model.graph)
    for f in model.functions:
        f.ClearField("doc_string")
        f.ClearField("metadata_props")
        for node in f.node:
            node.ClearField("doc_string")
            node.ClearField("metadata_props")
    onnx.checker.check_model(model)
    onnx.save(model, path)
