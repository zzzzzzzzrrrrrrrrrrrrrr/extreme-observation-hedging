"""Notebook selection and saved output must not invalidate scientific provenance."""

import copy
import json
from runpy import run_path

import pytest

from hedging.paths import project_root


HELPER = project_root() / "notebooks" / "notebook_provenance.py"
source_hash = run_path(str(HELPER))["notebook_code_sha256"]


def notebook():
    return {
        "cells": [
            {"cell_type": "code", "source": "STAGE = None\n"},
            {"cell_type": "code", "source": "if STAGE == 'fit':\n    seed = 42\n"},
            {"cell_type": "code", "source": "result = seed + 1\n"},
        ]
    }


def digest(tmp_path, document):
    path = tmp_path / "example.ipynb"
    path.write_text(json.dumps(document))
    return source_hash(path, selector="STAGE")


def test_selection_outputs_and_presentation_preserve_identity(tmp_path):
    original = notebook()
    expected = digest(tmp_path, original)
    for selected in ("fit", "replay", None):
        variant = copy.deepcopy(original)
        variant["cells"][0]["source"] = f"STAGE = {selected!r}\n"
        variant["cells"][1].update(
            id="different-cell-id",
            execution_count=8,
            metadata={"collapsed": True},
            outputs=[{"output_type": "stream", "name": "stdout", "text": "example"}],
        )
        variant["cells"].append({"cell_type": "markdown", "source": "New explanation"})
        assert digest(tmp_path, variant) == expected
    variant = copy.deepcopy(original)
    variant["cells"][1]["source"] = ['if STAGE == "fit":\n', "    seed=42  # comment\n"]
    assert digest(tmp_path, variant) == expected


def test_computational_changes_and_order_invalidate_identity(tmp_path):
    original = notebook()
    expected = digest(tmp_path, original)
    for source in (
        "if STAGE == 'fit':\n    seed = 43\n",
        "if STAGE == 'replay':\n    seed = 42\n",
        "if STAGE == 'fit':\n    seed = choose(42)\n",
    ):
        variant = copy.deepcopy(original)
        variant["cells"][1]["source"] = source
        assert digest(tmp_path, variant) != expected
    variant = copy.deepcopy(original)
    variant["cells"][1:] = reversed(variant["cells"][1:])
    assert digest(tmp_path, variant) != expected


@pytest.mark.parametrize(
    "selection",
    [
        "other = None",
        "STAGE = None\nSTAGE = 'fit'",
        "STAGE = choose()",
        "STAGE = 1",
        "STAGE = other = None",
        "STAGE, other = (None, None)",
        "STAGE = None\nSTAGE = other = 'fit'",
    ],
)
def test_ambiguous_or_executable_selectors_are_rejected(tmp_path, selection):
    document = notebook()
    document["cells"][0]["source"] = selection
    with pytest.raises(ValueError):
        digest(tmp_path, document)


def test_provenance_helper_implementation_is_fingerprinted(tmp_path):
    document = notebook()
    expected = digest(tmp_path, document)
    helper_copy = tmp_path / "notebook_provenance.py"
    helper_copy.write_bytes(HELPER.read_bytes())
    copied_hash = run_path(str(helper_copy))["notebook_code_sha256"]
    path = tmp_path / "example.ipynb"
    assert copied_hash(path, selector="STAGE") == expected
    helper_copy.write_bytes(
        HELPER.read_bytes() + b"\n# Changed helper implementation.\n"
    )
    assert copied_hash(path, selector="STAGE") != expected


@pytest.mark.parametrize(
    ("name", "selector", "first", "second"),
    [
        ("empirical-baseline", "BASELINE_STAGE", "calibration", "simulation"),
        ("research-robustness", "ROBUSTNESS_EXPERIMENT", "support", "simulation"),
    ],
)
def test_rejected_section_switch_disables_subsequent_execution(
    name, selector, first, second
):
    import ast

    document = json.loads((project_root() / "notebooks" / f"{name}.ipynb").read_text())
    selection_cell = next(
        cell for cell in document["cells"] if cell["id"] == name + "-selection"
    )
    tree = ast.parse("".join(selection_cell["source"]))
    namespace = {}
    tree.body[0].value = ast.Constant(value=first)
    exec(
        compile(ast.fix_missing_locations(tree), "<select section>", "exec"), namespace
    )
    assert namespace[selector] == first
    tree.body[0].value = ast.Constant(value=second)
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        exec(
            compile(ast.fix_missing_locations(tree), "<switch section>", "exec"),
            namespace,
        )
    assert namespace[selector] is None
