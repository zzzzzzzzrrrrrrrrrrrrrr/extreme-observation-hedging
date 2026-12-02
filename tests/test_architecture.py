"""Public symbols, dynamic imports and runtime guarantees beyond Import Linter."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import grimp
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
REAL_DATA = "hedging.real_data"
SIM = "hedging.simulation"
DOMAIN = "hedging.domain"
OBS = f"{DOMAIN}.observations"
STATES = f"{DOMAIN}.mechanisms"
PANEL = f"{REAL_DATA}.panel"
ACQUISITION = f"{REAL_DATA}.wrds_cohort"
CONTRACTS = f"{SIM}.contracts"
MODELS = "hedging.models"
PREDICTIONS = f"{MODELS}.contracts"
STRATEGY = "hedging.strategy"
DECISION = f"{STRATEGY}.decision"
REPLAY = f"{STRATEGY}.replay"
EVALUATION = "hedging.evaluation"
COVERAGE = f"{EVALUATION}.coverage"
INFERENCE = f"{EVALUATION}.inference"

# Facades publish the owner's original objects without wrapping calculations.
OBSERVATION_API = [
    "ObservationHistory",
    "PairSelection",
    "TradingCalendar",
    "prepare_observations",
]
FACADE_OWNERS = {
    DOMAIN: {STATES: ["MECHANISMS"], OBS: OBSERVATION_API},
    MODELS: {
        PREDICTIONS: [
            "Experiment",
            "Signals",
            "ReferenceInputs",
            "Probabilities",
            "ExpertLevels",
            "Forecasts",
        ]
    },
    STRATEGY: {
        DECISION: ["hedge_instructions", "revision_targets"],
        REPLAY: ["replay_shares", "replay_returns"],
    },
    EVALUATION: {
        COVERAGE: ["expected_sessions", "reconcile"],
        f"{EVALUATION}.revisions": [
            "expected_event_keys",
            "paired_event_losses",
            "score_revisions",
            "select_events",
        ],
        f"{EVALUATION}.forecasts": ["evaluate_beta_forecasts"],
        f"{EVALUATION}.replays": ["evaluate_replays"],
        INFERENCE: ["calendar_block_interval", "family_interval"],
    },
    REAL_DATA: {
        PANEL: ["CizPreparation", "prepare_ciz_observations", "load_study_observations"]
    },
    SIM: {
        CONTRACTS: ["SimulationOutput"],
        f"{SIM}.monte_carlo": ["FamilyRequest", "FamilyGenerator", "run_monte_carlo"],
    },
    "finance_data_access": {
        "finance_data_access.clients": ["DataAccess"],
        "finance_data_access.config": [
            "Settings",
            "WRDSConfig",
            "LSEGConfig",
            "DatabentoConfig",
        ],
        "finance_data_access.databento": ["DatabentoAdapter"],
        "finance_data_access.lseg": ["LSEGAdapter"],
        "finance_data_access.wrds": ["WRDSAdapter"],
        "finance_data_access.errors": [
            "ConfigurationError",
            "DataAccessError",
            "UnsupportedOperationError",
        ],
    },
}


def _sources():
    return {
        ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(
            ".__init__"
        ): path
        for path in SRC.rglob("*.py")
    }


def _subsystem(name):
    if name.startswith("finance_data_access"):
        return "finance_data_access"
    if name.startswith((f"{MODELS}.classifiers.", f"{MODELS}.regressors.")):
        return ".".join(name.split(".")[:4])
    # Simulation components and strategy owners retain their private helpers.
    if name.startswith((f"{SIM}.", f"{STRATEGY}.")):
        return ".".join(name.split(".")[:3])
    return ".".join(name.split(".")[:2])


def _exports(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return None


def _public_access(module, path, trees):
    """Check symbol privacy and statically visible dependencies, not import graphs."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    aliases = {}
    guarded = {
        child
        for block in ast.walk(trees[module])
        if isinstance(block, ast.If)
        and ast.unparse(block.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}
        for statement in block.body
        for child in ast.walk(statement)
    }

    def annotation_only(target, names, node):
        # These are the only type-only edges omitted by the declarations.
        expected = {
            "hedging.models.training": ("hedging.models.", "TrainingPopulation"),
            "hedging.simulation.calibration": (
                "hedging.simulation.",
                "CalibrationResult",
            ),
        }
        if (
            target in expected
            and module.startswith(expected[target][0])
            and module != target
            and not module.startswith(target + ".")
        ):
            assert node in guarded and names == [expected[target][1]], (
                module,
                "annotation-only dependency",
                target,
                node.lineno,
            )

    def public_symbol(owner, symbol, node):
        # This is the deliberately shared internal fitting implementation.
        if owner == f"{MODELS}._fitting" and module.startswith(f"{MODELS}."):
            return
        if owner not in trees or _subsystem(module) == _subsystem(owner):
            return
        exports = _exports(trees[owner])
        assert exports is not None and symbol in exports, (
            module,
            owner,
            symbol,
            node.lineno,
        )

    for node in ast.walk(trees[module]):
        if isinstance(node, ast.Import):
            for name in node.names:
                annotation_only(name.name, [], node)
                root = name.name.split(".")[0]
                aliases[name.asname or root] = name.name if name.asname else root
        elif isinstance(node, ast.ImportFrom):
            owner = resolve_name("." * node.level + (node.module or ""), package)
            annotation_only(owner, [name.name for name in node.names], node)
            for name in node.names:
                symbol = f"{owner}.{name.name}"
                aliases[name.asname or name.name] = symbol
                if symbol in trees:
                    annotation_only(symbol, [], node)
                else:
                    public_symbol(owner, name.name, node)

    for node in ast.walk(trees[module]):
        if isinstance(node, ast.Attribute):
            prefix = ast.unparse(node.value).split(".")
            owner = ".".join([aliases.get(prefix[0], ""), *prefix[1:]])
            if f"{owner}.{node.attr}" not in trees:
                public_symbol(owner, node.attr, node)
            if node.attr.startswith("_"):
                while owner not in trees and "." in owner:
                    owner = owner.rpartition(".")[0]
                if owner in trees:
                    assert _subsystem(owner) == _subsystem(module), (
                        module,
                        owner,
                        node.attr,
                        node.lineno,
                    )
        elif isinstance(node, ast.Call):
            root, dot, suffix = ast.unparse(node.func).partition(".")
            name = aliases.get(root, root) + dot + suffix
            if name in {"importlib.import_module", "__import__", "builtins.__import__"}:
                # Grimp cannot see computed project imports. Keep those ordinary
                # imports (inside functions when lazy); adapters may load SDKs.
                target = ast.literal_eval(node.args[0])
                assert (
                    module.startswith("finance_data_access.")
                    and isinstance(target, str)
                    and not target.startswith(".")
                    and target.split(".")[0] not in {"hedging", "finance_data_access"}
                ), (module, "dynamic project dependency", node.lineno)


def test_public_symbols_and_dynamic_dependencies():
    sources = _sources()
    trees = {
        name: ast.parse(path.read_text(encoding="utf-8"))
        for name, path in sources.items()
    }
    for module, path in sources.items():
        _public_access(module, path, trees)


@pytest.mark.parametrize(
    ("caller", "code", "allowed"),
    [
        pytest.param(
            "hedging.models.alternative",
            "from hedging.reference import _private",
            False,
            id="private-symbol",
        ),
        pytest.param(
            "hedging.models.alternative",
            'import importlib\nimportlib.import_module("hedging.reference")',
            False,
            id="dynamic-import",
        ),
        pytest.param(
            f"{STRATEGY}.replay",
            "from .ledger import _value",
            False,
            id="strategy-private-symbol",
        ),
        pytest.param(
            f"{STRATEGY}.replay",
            "from . import ledger\nledger._value(2, 3)",
            False,
            id="strategy-private-attribute",
        ),
        pytest.param(
            f"{STRATEGY}.replay",
            "from .ledger import Ledger",
            True,
            id="strategy-public-symbol",
        ),
        pytest.param(
            f"{STRATEGY}.ledger._helpers.nested",
            "from .. import _value",
            True,
            id="strategy-same-owner-nested-helper",
        ),
    ]
    + [
        pytest.param(caller, code, allowed, id=f"{owner}-{case}")
        for package, owner, record, operation in (
            (MODELS, "training", "TrainingPopulation", "prepare_population"),
            (SIM, "calibration", "CalibrationResult", "calibrate"),
        )
        for caller, code, allowed, case in (
            (
                f"{package}.alternative",
                f"from {package}.{owner} import {record}",
                False,
                "runtime-record",
            ),
            (
                f"{package}.alternative",
                f"def infer():\n    from {package} import {owner}\n"
                f"    return {owner}.{operation}\n",
                False,
                "runtime-package-import",
            ),
            (
                f"{package}.alternative",
                f"def infer():\n    from . import {owner}\n"
                f"    return {owner}.{operation}\n",
                False,
                "runtime-relative-package-import",
            ),
            (
                f"{package}.alternative",
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                f"    from {package}.{owner} import {record}\n",
                True,
                "annotation-record",
            ),
            (
                f"{package}.alternative",
                "import typing\nif typing.TYPE_CHECKING:\n"
                f"    from .{owner} import {record}\n",
                True,
                "annotation-relative-record",
            ),
            (
                f"{package}.alternative",
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                f"    from {package} import {owner}\n",
                False,
                "annotation-module",
            ),
            (
                f"{package}.{owner}._helpers",
                f"from {package}.{owner} import {record}\n",
                True,
                "same-owner-record",
            ),
            (
                f"{package}.{owner}._helpers",
                f"from . import {record}\n",
                True,
                "same-owner-relative-record",
            ),
        )
    ],
)
def test_private_symbol_and_dynamic_import_cannot_bypass_boundaries(
    caller, code, allowed
):
    trees = {
        "hedging.reference": ast.parse('__all__ = ["ReferenceResult"]'),
        f"{MODELS}.training": ast.parse(
            '__all__ = ["TrainingPopulation", "prepare_population"]'
        ),
        f"{SIM}.calibration": ast.parse('__all__ = ["CalibrationResult", "calibrate"]'),
        f"{STRATEGY}.ledger": ast.parse('__all__ = ["Ledger"]'),
        caller: ast.parse(code),
    }
    path = Path(caller.rsplit(".", 1)[-1] + ".py")
    if allowed:
        _public_access(caller, path, trees)
    else:
        with pytest.raises(AssertionError):
            _public_access(caller, path, trees)


def test_exact_module_graph_is_acyclic():
    # Acyclic-siblings contracts omit parent/child cycles and squash packages.
    # Use Grimp's parser and the standard-library algorithm for the exact DAG.
    graph = grimp.build_graph("finance_data_access", "hedging", cache_dir=None)
    list(
        TopologicalSorter(
            {
                module: graph.find_modules_directly_imported_by(module)
                for module in graph.modules
            }
        ).static_order()
    )


def test_declarative_contracts_allow_new_owners_and_reject_contamination(tmp_path):
    # Exercise this project's declarations, including root-facade re-exports,
    # rather than reproducing Import Linter's implementation in our own tests.
    checkout = tmp_path / "src"
    shutil.copytree(SRC, checkout, ignore=shutil.ignore_patterns("__pycache__"))
    for package, symbol, facade in (
        ("models", "Signals", "models"),
        ("models/classifiers", "ClassifierAlgorithm", "models.contracts"),
        ("models/regressors", "RegressorAlgorithm", "models.contracts"),
        ("simulation", "SimulationOutput", "simulation"),
    ):
        candidate = checkout / "hedging" / package / "alternative"
        candidate.mkdir()
        (candidate / "__init__.py").write_text("", encoding="utf-8")
        (candidate / "_helper.py").write_text("def compute(): pass\n", encoding="utf-8")
        (candidate / "compute.py").write_text(
            f"from ._helper import compute\nfrom hedging.{facade} import {symbol}\n",
            encoding="utf-8",
        )
    command = [
        sys.executable,
        "-B",
        "-c",
        "from importlinter.cli import lint_imports_command; lint_imports_command()",
        str(SRC.parent / "pyproject.toml"),
        "--no-cache",
        "--no-logo",
    ]
    env = {**os.environ, "PYTHONPATH": str(checkout)}
    baseline = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    for relative, addition, contract in (
        (
            "models/classifiers/alternative/compute.py",
            "from hedging.models.classifiers.logistic import LogisticClassifier\n",
            "Classifier algorithms",
        ),
        (
            "models/classifier.py",
            "from hedging.models.classifiers import LogisticClassifier\n",
            "Model lifecycles",
        ),
        (
            "simulation/monte_carlo.py",
            "from hedging.simulation.gaussian import simulate_family\n",
            "Monte Carlo",
        ),
        (
            "models/alternative/compute.py",
            "from hedging.models.direct import fit_direct\n",
            "Model owners",
        ),
        (
            "models/_fitting.py",
            "from hedging.models.direct import fit_direct\n",
            "Model owners",
        ),
        (
            "models/alternative/compute.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from hedging.models.classifier import FittedClassifier\n",
            "Model owners",
        ),
        (
            "samples.py",
            "from hedging.simulation.gaussian import simulate\n",
            "Samples consume",
        ),
        (
            "strategy/ledger.py",
            "from .execution import execute_close\n",
            "Execution and Ledger",
        ),
        (
            "strategy/decision.py",
            "def bypass():\n    from hedging.models.classifier import FittedClassifier\n",
            "Decisions do not",
        ),
    ):
        path = checkout / "hedging" / relative
        original = path.read_text(encoding="utf-8")
        path.write_text(original + "\n" + addition, encoding="utf-8")
        result = subprocess.run(
            command, cwd=tmp_path, env=env, capture_output=True, text=True
        )
        path.write_text(original, encoding="utf-8")
        assert result.returncode == 1 and any(
            line.startswith(contract) and "BROKEN" in line
            for line in result.stdout.splitlines()
        ), result.stdout + result.stderr


_IMPORT_PROBE = """
import importlib, json, os, pathlib, sys

entry, checkout, owners, candidate_owners = sys.argv[1:]
candidate_owners = set(json.loads(candidate_owners))
repo = pathlib.Path(checkout).parent
owners = json.loads(owners)
blocked = []
guarding = True
def check_import(event, args):
    if not guarding:
        return
    if event in {"open", "os.listdir", "os.scandir"} and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(os.fsdecode(args[0])).absolute()
        if path.name in {".env", ".pgpass", "lseg-data.config.json"} or any(
            path.is_relative_to(repo / directory) for directory in ("data", "reports", ".codexlocal", "scratch", "logs")
        ):
            blocked.append((event, path.name))
            raise AssertionError((entry, "import accessed private research input/output", event))
    if event == "open":
        if not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            return
    elif event not in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "builtins.input",
                       "subprocess.Popen", "os.system", "os.remove", "os.rename",
                       "os.mkdir", "os.rmdir", "os.link", "os.symlink", "os.truncate", "os.chmod", "os.utime"}:
        return
    blocked.append(event)
    raise AssertionError((entry, event))

sys.addaudithook(check_import)
def check_research_call(frame, event, arg):
    if event != "call" or not frame.f_globals.get("__name__", "").startswith("hedging."):
        return
    name = frame.f_code.co_qualname
    if name in frame.f_globals.get("__all__", ()) and callable(frame.f_globals.get(name)):
        blocked.append(name)
        raise AssertionError((entry, "research call during import", name))

sys.setprofile(check_research_call)
def loaded_project():
    return {m for m in sys.modules if m.split(".")[0] in {"hedging", "finance_data_access"}}

module = importlib.import_module(entry)
if entry in {"hedging", "hedging.paths", "hedging.domain", "hedging.domain.mechanisms", "hedging.strategy", "hedging.strategy.accounting", "hedging.strategy.execution", "hedging.strategy.ledger"}:
    assert not {"numpy", "pandas", "sklearn"}.intersection(sys.modules), entry
if hasattr(module, "__all__") or owners:
    names = module.__all__
    assert len(set(names)) == len(names) and all(n and not n.startswith("_") for n in names)
    if entry == "hedging":
        assert not names
    for name in names:
        getattr(module, name)
    if owners:
        assert set(names) == {name for values in owners.values() for name in values}
        for owner, names in owners.items():
            source = importlib.import_module(owner)
            for name in names:
                assert getattr(module, name) is getattr(source, name), (entry, name, owner)
sys.setprofile(None)
guarding = False
assert not blocked, (entry, blocked)
loaded = loaded_project()
# Parent initializers and lazy exports are real runtime imports, even when a
# static graph cannot see which exported symbol a caller will request.
owner = next((p for p in candidate_owners if entry == p or entry.startswith(p + ".")), None)
if owner in candidate_owners:
    peers = candidate_owners - {owner}
    assert not any(m == p or m.startswith(p + ".") for m in loaded for p in peers), (entry, loaded)
if entry.startswith("hedging.models") and not entry.startswith("hedging.models.training"):
    assert not any(m == p or m.startswith(p + ".") for m in loaded for p in
                   ("hedging.models.training", "hedging.samples", "hedging.simulation")), (entry, loaded)
for name in loaded:
    assert pathlib.Path(sys.modules[name].__file__).resolve().is_relative_to(checkout), name
forbidden = {"lseg", "databento", "wrds", "psycopg2", "finance_data"}
if not (entry.startswith("finance_data_access") or entry == "hedging.real_data.wrds_cohort"):
    forbidden |= {"finance_data_access", "sqlalchemy"}
if entry.startswith("hedging") and owner not in candidate_owners:
    forbidden |= {"sklearn"}
assert not forbidden.intersection(sys.modules), (entry, forbidden.intersection(sys.modules))
"""


# Infrastructure names are stable; new model/DGP owners are discovered from
# the source tree, including implementations organized as private subpackages.
_SHARED = {
    "hedging.models.contracts",
    "hedging.models.training",
    "hedging.models._fitting",
    "hedging.models.probabilities",
    "hedging.models.combination",
    "hedging.models.reference",
    "hedging.simulation.contracts",
    "hedging.simulation.calibration",
    "hedging.simulation.monte_carlo",
    "hedging.simulation.mechanisms",
    "hedging.simulation.innovations",
    "hedging.models.classifiers",
    "hedging.models.regressors",
}


@pytest.mark.parametrize("entry", sorted(_sources()))
def test_module_imports_from_checkout_without_side_effects(entry):
    candidates = {
        ".".join(
            name.split(".")[
                : 4
                if name.startswith((f"{MODELS}.classifiers.", f"{MODELS}.regressors."))
                else 3
            ]
        )
        for name in _sources()
        if name.startswith((f"{MODELS}.", f"{SIM}."))
    } - _SHARED
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _IMPORT_PROBE,
            entry,
            str(SRC),
            json.dumps(FACADE_OWNERS.get(entry, {})),
            json.dumps(sorted(candidates)),
        ],
        check=True,
    )
