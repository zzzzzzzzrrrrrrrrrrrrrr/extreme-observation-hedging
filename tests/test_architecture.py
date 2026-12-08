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
SIM_API = f"{SIM}.api"
GAUSSIAN = f"{SIM}.methods.gaussian"
REFERENCE = "hedging.reference"
FEATURES = "hedging.features"
MODELS = "hedging.models"
MODEL_API = f"{MODELS}.api"
METHODS = f"{MODELS}.methods"
MODEL_ROLES = {
    "state",
    "regressors",
    "conditional_beta",
    "direct_beta",
    "calibration",
    "reference_forecast",
}
STRATEGY = "hedging.strategy"
EVALUATION = "hedging.evaluation"

# Promised import paths. The files implementing these names may change.
SIMULATION_EXPORTS = [
    "SimulationOutput",
    "FamilyRequest",
    "FamilyGenerator",
    "run_monte_carlo",
]
MODEL_EXPORTS = [
    "Experiment",
    "Signals",
    "ReferenceInputs",
    "Probabilities",
    "ExpertLevels",
    "Forecasts",
]
PUBLIC_EXPORTS = {
    DOMAIN: [
        "MECHANISMS",
        "ObservationHistory",
        "PairSelection",
        "TradingCalendar",
        "prepare_observations",
    ],
    REFERENCE: ["ReferenceResult", "ReferenceSpecification"],
    FEATURES: ["FEATURE_COLUMNS", "validate_feature_columns"],
    MODELS: MODEL_EXPORTS,
    MODEL_API: [
        *MODEL_EXPORTS,
        "forecast_grid",
        "check_prediction_spec",
        "observable_matrix",
        "probability_vector",
    ],
    SIM: SIMULATION_EXPORTS,
    SIM_API: SIMULATION_EXPORTS,
    STRATEGY: [
        "hedge_instructions",
        "revision_targets",
        "replay_shares",
        "replay_returns",
    ],
    EVALUATION: [
        "expected_sessions",
        "reconcile",
        "expected_event_keys",
        "paired_event_losses",
        "score_revisions",
        "select_events",
        "evaluate_beta_forecasts",
        "evaluate_replays",
        "calendar_block_interval",
        "family_interval",
    ],
    REAL_DATA: [
        "CizPreparation",
        "prepare_ciz_observations",
        "load_study_observations",
    ],
    "finance_data_access": [
        "DataAccess",
        "Settings",
        "WRDSConfig",
        "LSEGConfig",
        "DatabentoConfig",
        "DatabentoAdapter",
        "LSEGAdapter",
        "WRDSAdapter",
        "ConfigurationError",
        "DataAccessError",
        "UnsupportedOperationError",
    ],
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
    parts = name.split(".")
    if name.startswith(f"{METHODS}."):
        return ".".join(parts[:5] if parts[3] in MODEL_ROLES else parts[:4])
    if name.startswith(f"{GAUSSIAN}."):
        return ".".join(parts[:5])
    if len(parts) >= 3 and parts[2] == "methods":
        return ".".join(parts[:4])
    if name.startswith(
        (f"{MODELS}.", f"{SIM}.", f"{REFERENCE}.", f"{FEATURES}.", f"{STRATEGY}.")
    ):
        return ".".join(parts[:3])
    return ".".join(name.split(".")[:2])


def _exports(module, trees):
    for node in trees[module].body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 1
            and f"{module}.{node.module}" in trees
            and any(
                n.name == "__all__" and n.asname in {None, "__all__"}
                for n in node.names
            )
        ):
            return _exports(f"{module}.{node.module}", trees)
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
            f"{GAUSSIAN}.calibration": (
                f"{GAUSSIAN}.",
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
        if owner == f"{METHODS}._fitting" and module.startswith(f"{METHODS}."):
            return
        if owner not in trees or _subsystem(module) == _subsystem(owner):
            return
        exports = _exports(owner, trees)
        republishes_api = (
            path.name == "__init__.py"
            and owner == f"{module}.api"
            and symbol in {"*", "__all__"}
        )
        assert exports is not None and (symbol in exports or republishes_api), (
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

    loaders = {"importlib.import_module", "__import__", "builtins.__import__"}
    called = {n.func for n in ast.walk(trees[module]) if isinstance(n, ast.Call)}
    for node in ast.walk(trees[module]):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
            node.ctx, ast.Load
        ):
            root, dot, suffix = ast.unparse(node).partition(".")
            if aliases.get(root, root) + dot + suffix in loaders:
                assert node in called, (module, "aliased dynamic loader", node.lineno)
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
            if name in loaders:
                # Grimp cannot see computed project imports. Keep those ordinary
                # imports (inside functions when lazy); adapters may load SDKs.
                target = (
                    node.args[0].value
                    if node.args and isinstance(node.args[0], ast.Constant)
                    else None
                )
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
            f"{MODEL_API}.inputs",
            'import importlib as il\nload = il.import_module\nload("hedging.models.methods.state.logistic")',
            False,
            id="aliased-dynamic-loader",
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
            (GAUSSIAN, "calibration", "CalibrationResult", "calibrate"),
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
        f"{GAUSSIAN}.calibration": ast.parse(
            '__all__ = ["CalibrationResult", "calibrate"]'
        ),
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


def test_share_replay_books_every_close_through_the_public_ledger(monkeypatch):
    from hedging.domain import TradingCalendar
    from hedging.strategy.ledger import Ledger
    from test_execution_ledger import close, policy, price, replay, signals

    committed = []

    class PublicLedger:
        __slots__ = ("__account",)

        def __init__(self, *args, **kwargs):
            self.__account = Ledger(*args, **kwargs)

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            return getattr(self.__account, name)

        def book(self, result):
            row = self.__account.book(result)
            committed.append(row["session"])
            return row

    monkeypatch.setattr("hedging.strategy.replay.Ledger", PublicLedger)
    clock = TradingCalendar([10, 11, 12, 13])
    market = [close(s, price(10, tradable=s != 12), price(20)) for s in clock.sessions]
    decisions = signals(clock, [(10, 1.0), (11, 0.0), (12, None)], band=0)
    rows = replay(clock, market, decisions, policy(), liquidation_session=13)
    assert committed == list(clock.sessions)
    assert rows.hedge_shares.tolist() == [2.5, 5.0, 5.0, 0.0]


def test_declarative_contracts_allow_new_owners_and_reject_contamination(tmp_path):
    # Exercise this project's declarations, including root-facade re-exports,
    # rather than reproducing Import Linter's implementation in our own tests.
    checkout = tmp_path / "src"
    shutil.copytree(SRC, checkout, ignore=shutil.ignore_patterns("__pycache__"))
    for package, symbol, facade in (
        ("models/methods", "Signals", "models.api"),
        (
            "models/methods/state",
            "ClassifierAlgorithm",
            "models.methods.state.protocols",
        ),
        (
            "models/methods/regressors",
            "RegressorAlgorithm",
            "models.methods.regressors.protocols",
        ),
        ("simulation/methods", "SimulationOutput", "simulation"),
        ("features/methods", "validate_feature_columns", "features"),
        ("reference/methods", "ReferenceResult", "reference"),
    ):
        candidate = checkout / "hedging" / package / "alternative"
        candidate.mkdir()
        (candidate / "__init__.py").write_text("", encoding="utf-8")
        (candidate / "_helper.py").write_text("def compute(): pass\n", encoding="utf-8")
        (candidate / "compute.py").write_text(
            f"from ._helper import compute\nfrom hedging.{facade} import {symbol}\n",
            encoding="utf-8",
        )
    # This module is harmless until a public API imports through it.
    (checkout / "hedging" / "bridge.py").write_text(
        "from hedging.models.methods.state.logistic import LogisticClassifier\n",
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
            "models/methods/state/alternative/compute.py",
            "from hedging.models.methods.state.logistic import LogisticClassifier\n",
            "Model methods",
        ),
        (
            "models/methods/alternative/compute.py",
            "from hedging.models.methods.state.logistic import LogisticClassifier\n",
            "Model method groups",
        ),
        (
            "models/methods/state/classifier.py",
            "from hedging.models.methods.state import LogisticClassifier\n",
            "Model methods",
        ),
        (
            "models/combination.py",
            "from hedging.models.prior_adjustment import adjust_prior\n",
            "Training, prior adjustment",
        ),
        (
            "models/methods/direct_beta/direct.py",
            "from hedging.models.methods.regressors.ridge import RidgeRegressor\n",
            "Model methods",
        ),
        (
            "simulation/api/monte_carlo.py",
            "from hedging.simulation.methods.gaussian import simulate_family\n",
            "Monte Carlo",
        ),
        (
            "simulation/methods/gaussian/calibration.py",
            "def estimate():\n    from hedging.reference.methods.ew import estimate_reference\n",
            "Models and simulators",
        ),
        (
            "simulation/methods/alternative/compute.py",
            "from hedging.simulation.methods.gaussian import simulate_family\n",
            "Simulation generators",
        ),
        (
            "models/methods/_fitting.py",
            "from hedging.models.methods.direct_beta.direct import fit_direct\n",
            "Shared fitting helpers",
        ),
        (
            "models/methods/state/alternative/compute.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from hedging.models.methods.state.classifier import FittedClassifier\n",
            "Model methods",
        ),
        (
            "features/methods/alternative/compute.py",
            "from hedging.features.methods.causal import build_features\n",
            "Reference and feature candidates",
        ),
        (
            "features/api.py",
            "from hedging.features.methods.alternative import compute\n",
            "Public APIs",
        ),
        (
            "models/api/inputs.py",
            "from hedging.bridge import LogisticClassifier\n",
            "Public APIs",
        ),
        (
            "models/api/inputs.py",
            "from hedging.real_data.wrds_cohort import extract_cohort\n",
            "Cohort acquisition is an explicit entry point",
        ),
        (
            "reference/__init__.py",
            "from hedging.reference.methods.ew import estimate_reference\n",
            "Public APIs",
        ),
        (
            "samples.py",
            "from hedging.simulation.methods.gaussian import simulate_family\n",
            "Samples consume",
        ),
        (
            "strategy/ledger.py",
            "from .execution import execute_close\n",
            "Execution and Ledger",
        ),
        (
            "strategy/decision.py",
            "def bypass():\n    from hedging.models.methods.state.classifier import FittedClassifier\n",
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

entry, checkout, expected_names, api_path, candidate_owners = sys.argv[1:]
candidate_owners = set(json.loads(candidate_owners))
repo = pathlib.Path(checkout).parent
sys.path.insert(0, checkout)
expected_names = json.loads(expected_names)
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
children = {p for p in candidate_owners if p.startswith(entry + ".")}
if len(children) > 1:
    assert not children.intersection(loaded_project()), (entry, "eager candidate import", children)
if entry in {"hedging", "hedging.paths", "hedging.domain", "hedging.domain.mechanisms", "hedging.strategy", "hedging.strategy.accounting", "hedging.strategy.execution", "hedging.strategy.ledger"}:
    assert not {"numpy", "pandas", "sklearn"}.intersection(sys.modules), entry
if entry == "hedging" or expected_names or hasattr(module, "__all__"):
    names = module.__all__
    assert len(set(names)) == len(names) and all(n and not n.startswith("_") for n in names)
    if entry == "hedging":
        assert not names
    for name in names:
        getattr(module, name)
    if expected_names:
        assert set(expected_names) <= set(names), (entry, names, expected_names)
    if api_path:
        api = importlib.import_module(api_path)
        for name in expected_names:
            assert getattr(module, name) is getattr(api, name), (entry, name, api_path)
sys.setprofile(None)
guarding = False
assert not blocked, (entry, blocked)
loaded = loaded_project()
# Parent initializers and lazy exports are real runtime imports, even when a
# static graph cannot see which exported symbol a caller will request.
owner = next((p for p in candidate_owners if entry == p or entry.startswith(p + ".")), None)
if owner in candidate_owners:
    peers = candidate_owners - {owner}
    # The explicit hybrid variants compose the fixed method's public numerical
    # operations. This one-way exception does not admit other peer imports.
    if owner == "hedging.simulation.methods.hybrid":
        peers -= {"hedging.simulation.methods.fixed_market"}
    assert not any(m == p or m.startswith(p + ".") for m in loaded for p in peers), (entry, loaded)
if ".methods" not in entry:
    assert not any(".methods" in m for m in loaded), (entry, loaded)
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


def _candidate_owners():
    """Discover alternatives by their physical method boundary, including subpackages."""
    owners = set()
    for name in _sources():
        parts = name.split(".")
        if len(parts) < 4 or parts[2] != "methods":
            continue
        depth = 5 if parts[1] == "models" and parts[3] in MODEL_ROLES else 4
        if len(parts) >= depth:
            owners.add(".".join(parts[:depth]))
    return owners - {
        f"{METHODS}._fitting",
        f"{METHODS}.state.protocols",
        f"{METHODS}.regressors.protocols",
        f"{REFERENCE}.methods.ew_math",
    }


@pytest.mark.parametrize("entry", sorted(_sources()))
def test_module_imports_from_checkout_without_side_effects(entry):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _IMPORT_PROBE,
            entry,
            str(SRC),
            json.dumps(PUBLIC_EXPORTS.get(entry, [])),
            f"{entry}.api" if entry in {REFERENCE, FEATURES, SIM, MODELS} else "",
            json.dumps(sorted(_candidate_owners())),
        ],
        check=True,
    )


def _exercise_independent_stages():
    # Run in a fresh interpreter. Both independent deliveries and the downstream
    # consumers must work with every checked-in method package unavailable.
    from dataclasses import replace

    from hedging.evaluation import evaluate_replays, expected_sessions
    from hedging.models import Experiment, Forecasts
    from hedging.models.api import forecast_grid
    from hedging.models.combination import combine_forecasts
    from hedging.models.training import prepare_population
    from hedging.samples import SamplePlan, build_samples
    from hedging.simulation import FamilyRequest, run_monte_carlo
    from hedging.strategy import hedge_instructions, replay_shares
    from test_execution_ledger import close, policy, price
    from test_forecast_contracts import adjusted, build_handoff
    from test_simulation_contracts import schedule, table_family

    def generator(*, family_id, path_ids, seed):
        return table_family(family_id, (path_ids["N"], path_ids["B"]))

    request = FamilyRequest("hand-family", 7, {"N": "p7", "B": "p2"})
    (out,) = run_monte_carlo(generator, [request])
    clock = schedule()
    plan = SamplePlan(
        out.path_manifest, family_splits={"hand-family": "training"}, calendars=[clock]
    )
    features = out.feature_artifact(
        lambda history: history.at_session_closes()[
            ["series_id", "session", "stock_excess"]
        ],
        feature_spec_id="one-observable",
    )
    reference = out.feature_artifact(
        lambda history: history.at_session_closes()[["series_id", "session"]].assign(
            beta_before=1.0
        ),
        feature_spec_id="unit-anchor",
    )
    batch = build_samples(
        features,
        out.truth,
        clock,
        plan=plan,
        reference=reference,
        feature_columns=("stock_excess",),
        first_signal=15,
        last_signal=20,
        last_target=34,
    )
    population = prepare_population(
        [batch],
        plan=plan,
        role="training",
        weights=1.0,
        windows=(15, 20, 34),
        experiment=Experiment(
            "table-fit", plan.plan_id, "table", "v1", "one-observable", "uniform"
        ),
        feature_columns=("stock_excess",),
    )
    (signals,) = population.signals()
    assert signals.feature_columns == ("stock_excess",)
    targets = population.targets.set_index(["series_id", "session"])
    assert targets.loc[("p2", 15), ["future_beta_2", "future_beta_3"]].tolist() == [
        2,
        3,
    ]

    case, a, b = build_handoff()
    # Replace A holding B fixed, and B holding A fixed. The second fixture
    # signal has N-level 1; the fixed-level expert gives .625 for every state.
    alternative_a = replace(
        a, model_id="only-N", rows=a.rows.assign(N=1.0, O=0.0, V=0.0, B=0.0)
    )
    levels = b.rows.copy()
    levels.loc[levels.status.eq("available"), ["N", "O", "V", "B"]] = 0.625
    alternative_b = replace(b, model_id="constant-expert", rows=levels)
    forecasts = {
        "A": combine_forecasts(adjusted(case, alternative_a), b, method_id="A"),
        "B": combine_forecasts(adjusted(case, a), alternative_b, method_id="B"),
        "complete": Forecasts(
            a.signals,
            a.experiment,
            "complete",
            forecast_grid(a.signals).assign(beta_level=-0.375, status="available"),
            {"training_population_id": a.training_population_id},
        ),
    }

    clock = a.signals.calendar
    stock = case["series_id"]
    market = [
        close(day, price(10 + i), price(5 + i), series_id=stock)
        for i, day in enumerate(clock.sessions)
    ]
    accounts = {}
    expected_levels = {"A": 1.0, "B": 0.625, "complete": -0.375}
    for name, forecast in forecasts.items():
        instructions = hedge_instructions(
            forecast, strategy_id=name, hedge_id="SPY", band=0, limits=(-2, 2)
        )
        assert instructions.set_index("signal_session").loc[
            101, "target_ratio"
        ] == pytest.approx(expected_levels[name])
        accounts[name] = replay_shares(
            clock,
            market,
            instructions,
            series_id=stock,
            hedge_id="SPY",
            strategy_id=name,
            policy=policy(),
            expected_signals=[100, 101],
            observation_source_id=a.signals.source_id,
        )
    evaluation = evaluate_replays(
        expected_sessions(clock, [stock], first=100, last=112),
        accounts,
        tail_probability=0.2,
        allowed_exclusions={"no_opening_exposure"},
    )
    assert len(evaluation.summary) == len(forecasts)
    assert evaluation.summary.paired_dates.eq(len(clock.sessions) - 1).all()


def test_whole_stage_deliveries_run_with_all_candidate_imports_blocked():
    code = """
import runpy, sys
sys.path[:0] = sys.argv[1:3]
class NoMethods:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('hedging.') and 'methods' in fullname.split('.'):
            raise AssertionError(('concrete method used by a public handoff', fullname))
sys.meta_path.insert(0, NoMethods())
runpy.run_path(sys.argv[3])['_exercise_independent_stages']()
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(SRC),
            str(Path(__file__).parent),
            __file__,
        ],
        check=True,
    )
