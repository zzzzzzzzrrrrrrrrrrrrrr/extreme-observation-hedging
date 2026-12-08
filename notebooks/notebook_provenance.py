"""Fingerprint notebook computations independently of output and stage selection."""

import ast
import hashlib
import json
import os
from pathlib import Path


def configured_path(name):
    """Resolve one explicitly named absolute experiment path without accessing it."""
    path = Path(os.environ[name]).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} must be absolute")
    return path


def notebook_code_sha256(path: str | Path, *, selector: str) -> str:
    """Hash all executable code, normalizing one literal stage selector only.

    Existing byte-based notebook fingerprints intentionally do not match this
    version. Reproduce archived artifacts with their recorded source revision.
    """
    notebook = json.loads(Path(path).read_text())
    code_cells = []
    selector_count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for statement in tree.body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    statement.targets
                    if isinstance(statement, ast.Assign)
                    else [statement.target]
                )
                if not any(
                    isinstance(node, ast.Name) and node.id == selector
                    for target in targets
                    for node in ast.walk(target)
                ):
                    continue
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                ):
                    raise ValueError("The stage selector needs one simple assignment")
                if not isinstance(statement.value, ast.Constant) or (
                    statement.value.value is not None
                    and not isinstance(statement.value.value, str)
                ):
                    raise ValueError("The stage selector must be a string or None")
                statement.value = ast.Constant(value=None)
                selector_count += 1
        code_cells.append(ast.dump(tree, include_attributes=False))
    if selector_count != 1:
        raise ValueError("Expected exactly one top-level stage selector assignment")
    payload = {
        "schema": "notebook-code-sha256-v1",
        "selector": selector,
        "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "code_cells": code_cells,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
