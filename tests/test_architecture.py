"""Structural and isolated-import checks for the shipped research subsystems."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
from pathlib import Path
import subprocess
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
REAL_DATA = "hedging.real_data"
SIM = "hedging.simulation"
DOMAIN = "hedging.domain"
OBS = f"{DOMAIN}.observations"
REF = "hedging.reference"
STATES = f"{DOMAIN}.mechanisms"
CIZ = f"{REAL_DATA}.ciz"
MEMBERSHIP = f"{REAL_DATA}.cohort_io"
PANEL = f"{REAL_DATA}.panel"
ACQUISITION = f"{REAL_DATA}.wrds_cohort"
GAUSSIAN = f"{SIM}.gaussian"
CONTRACTS = f"{SIM}.contracts"
CALIBRATION = f"{SIM}.calibration"
MODELS = "hedging.models"
PREDICTIONS = f"{MODELS}.contracts"
SUPERVISION = f"{MODELS}.training"
PROBABILITIES = f"{MODELS}.probabilities"
COMBINATION = f"{MODELS}.combination"
PROVIDERS = {"wrds", "lseg", "databento", "psycopg2", "sqlalchemy"}

BASELINES = {f"{MODELS}.{name}" for name in ("classifier", "experts", "direct")}
FITTING = f"{MODELS}._fitting"
REFERENCE_FORECAST = f"{MODELS}.reference"
STRATEGY = "hedging.strategy"
DECISION = f"{STRATEGY}.decision"
ACCOUNT = f"{STRATEGY}.accounting"
EXECUTION = f"{STRATEGY}.execution"
LEDGER = f"{STRATEGY}.ledger"
REPLAY = f"{STRATEGY}.replay"
EVALUATION = "hedging.evaluation"
COVERAGE = f"{EVALUATION}.coverage"
SCORES = {f"{EVALUATION}.{name}" for name in ("revisions", "forecasts", "replays")}
INFERENCE = f"{EVALUATION}.inference"

# Stable infrastructure roles; candidate owners are discovered below.
# A role may grow internal files without turning each file into a new subsystem.
ROLES = (
    ({"hedging", OBS, STATES, "hedging.paths", CIZ, MEMBERSHIP}, set()),
    ({DOMAIN}, {OBS, STATES}),
    ({PANEL, f"{REAL_DATA}.universe"}, {DOMAIN, CIZ, MEMBERSHIP}),
    ({ACQUISITION}, {MEMBERSHIP, "finance_data_access"}),
    ({REF}, {DOMAIN}),
    ({"hedging.samples"}, {DOMAIN, CONTRACTS}),
    ({CONTRACTS}, {DOMAIN}),
    ({CALIBRATION}, {DOMAIN, REF}),
    ({REAL_DATA}, {PANEL}),
    ({SIM}, {CONTRACTS}),
    ({MODELS}, {PREDICTIONS}),
    ({PREDICTIONS}, {REF, DOMAIN}),
    ({SUPERVISION}, {PREDICTIONS, REF, "hedging.samples"}),
    (BASELINES, {PREDICTIONS, MODELS, DOMAIN, FITTING}),
    ({FITTING, PROBABILITIES, COMBINATION}, {PREDICTIONS, DOMAIN}),
    ({REFERENCE_FORECAST}, {PREDICTIONS, REF}),
    ({STRATEGY}, {DECISION, REPLAY, ACCOUNT, EXECUTION, LEDGER}),
    ({DECISION}, {PREDICTIONS, MODELS, DOMAIN}),
    ({ACCOUNT}, set()),
    ({EXECUTION, LEDGER}, {ACCOUNT}),
    ({REPLAY}, {ACCOUNT, EXECUTION, LEDGER, DOMAIN}),
    ({EVALUATION}, SCORES | {COVERAGE, INFERENCE}),
    (SCORES, {COVERAGE, DOMAIN}),
    ({COVERAGE, INFERENCE}, {DOMAIN}),
)
TYPE_ONLY = {(GAUSSIAN, CALIBRATION)}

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
    SIM: {CONTRACTS: ["SimulationOutput"]},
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


# Python resolves these symbols on access. A bare package import has a smaller
# dependency closure than importing one of the named capabilities.
LAZY_OWNERS = {
    (facade, symbol): owner
    for facade in (DOMAIN, STRATEGY)
    for owner, symbols in FACADE_OWNERS[facade].items()
    for symbol in symbols
    if owner != STATES
}


def _sources():
    modules = {}
    for path in SRC.rglob("*.py"):
        parts = path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts).removesuffix(".__init__")
        modules[name] = path
    return modules


def _owner(name):
    """Each concrete model/DGP and infrastructure role may contain internal files."""
    parts = name.split(".")
    if parts[0] == "finance_data_access":
        return parts[0]
    return ".".join(parts[:3] if len(parts) > 2 else parts)


def _subsystem(name):
    if name.startswith("finance_data_access."):
        return "finance_data_access"
    if name.startswith(f"{SIM}."):
        return _owner(name)
    # Models share their contracts and bounded private fitting helpers. Peer
    # model access is separately forbidden by owner dependency rules below.
    return ".".join(name.split(".")[:2])


def _candidate_owners(sources, package):
    shared = {
        SIM: {CONTRACTS, CALIBRATION},
        MODELS: {
            PREDICTIONS,
            SUPERVISION,
            FITTING,
            PROBABILITIES,
            COMBINATION,
            REFERENCE_FORECAST,
        },
    }[package]
    return {_owner(m) for m in sources if m.startswith(f"{package}.")} - shared


def _allowed_dependencies(module, sources):
    owner = _owner(module)
    roles = {m: deps for modules, deps in ROLES for m in modules}
    if owner in roles:
        roots = roles[owner]
    elif owner in _candidate_owners(sources, SIM):
        roots = {DOMAIN, CONTRACTS, SIM, REF}
    elif owner in _candidate_owners(sources, MODELS):
        roots = {PREDICTIONS, MODELS, DOMAIN, FITTING}
    else:
        raise AssertionError((module, "Unclassified infrastructure owner"))
    return {m for m in sources if _owner(m) == owner or _owner(m) in roots}


def _exports(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return None


def _import_edges(module, path, trees, exports):
    """Return ordinary and type-guarded edges, including literal dynamic imports."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = trees[module]
    aliases = {}
    imports = []
    on_access = []

    def public_symbol(owner, symbol, node):
        if owner not in trees or _subsystem(module) == _subsystem(owner):
            return
        assert exports[owner] is not None and symbol in exports[owner], (
            module,
            f"{owner}.{symbol}",
            node.lineno,
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                imports.append((node, name.name))
                root = name.name.split(".")[0]
                aliases[name.asname or root] = name.name if name.asname else root
        elif isinstance(node, ast.ImportFrom):
            owner = resolve_name("." * node.level + (node.module or ""), package)
            for name in node.names:
                symbol = f"{owner}.{name.name}"
                aliases[name.asname or name.name] = symbol
                if symbol in trees:
                    imports.append((node, symbol))
                else:
                    imports.append((node, owner))
                    public_symbol(owner, name.name, node)
                    if (owner, name.name) in LAZY_OWNERS:
                        on_access.append((node, LAZY_OWNERS[owner, name.name]))

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            prefix = ast.unparse(node.value).split(".")
            owner = ".".join([aliases.get(prefix[0], ""), *prefix[1:]])
            if (owner, node.attr) in LAZY_OWNERS:
                on_access.append((node, LAZY_OWNERS[owner, node.attr]))
            if f"{owner}.{node.attr}" not in trees:
                public_symbol(owner, node.attr, node)
            if node.attr.startswith("_"):
                # Class attributes can sit below a re-exported name, even at
                # a root facade such as finance_data_access.DataAccess.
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
                target = ast.literal_eval(node.args[0])
                if target.startswith("."):
                    assert len(node.args) == 2
                    context = node.args[1]
                    if isinstance(context, ast.Name) and context.id == "__name__":
                        owner = module
                    elif isinstance(context, ast.Name) and context.id == "__package__":
                        owner = package
                    else:
                        owner = ast.literal_eval(context)
                    target = resolve_name(target, owner)
                imports.append((node, target))
    guarded = {
        child
        for block in ast.walk(tree)
        if isinstance(block, ast.If)
        and ast.unparse(block.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}
        for stmt in block.body
        for child in ast.walk(stmt)
    }
    deferred = {
        child
        for func in tree.body
        if module in {STRATEGY, DOMAIN}
        and isinstance(func, ast.FunctionDef)
        and func.name == "__getattr__"
        for child in ast.walk(func)
    }
    for node, target in imports:
        if target == SUPERVISION and _owner(module) in _candidate_owners(trees, MODELS):
            assert node in guarded, (module, "runtime training dependency", node.lineno)
        if (_owner(module), _owner(target)) in TYPE_ONLY:
            assert (
                node in guarded
                and isinstance(node, ast.ImportFrom)
                and [n.name for n in node.names] == ["CalibrationResult"]
            ), (module, target, node.lineno)
    for node, target in imports:
        if module in (DOMAIN, STRATEGY) and target in set(LAZY_OWNERS.values()):
            assert node in deferred, (
                module,
                "eager facade import",
                target,
                node.lineno,
            )
    return (
        {target for _, target in imports},
        {
            target
            for node, target in imports + on_access
            if node not in guarded | deferred
        },
    )


@pytest.mark.parametrize("package", [MODELS, SIM])
def test_candidate_packages_allow_local_helpers_but_not_peer_dependencies(package):
    # A generator/classifier split across files is one implementation owner.
    # No export declaration is needed for its private innovation/fit helper.
    candidate = f"{package}.candidate"
    module = f"{candidate}.compute"
    helper = f"{candidate}._helpers"
    peer = f"{package}.independent"
    sources = {candidate, module, helper, peer}
    tree = ast.parse("from ._helpers import _compute\n")
    trees = {name: ast.parse("") for name in sources}
    trees[module] = tree
    exports = {name: None for name in sources}
    edges, runtime = _import_edges(module, Path("compute.py"), trees, exports)
    assert edges == runtime == {helper}
    assert edges <= _allowed_dependencies(module, sources)
    assert peer not in _allowed_dependencies(module, sources)

    trees[module] = ast.parse("from ..independent import _compute\n")
    if package == SIM:
        with pytest.raises(AssertionError):
            _import_edges(module, Path("compute.py"), trees, exports)
    else:
        # Private shared model helpers live in models, but another candidate
        # remains forbidden even if its function happens to be public.
        edges, _ = _import_edges(module, Path("compute.py"), trees, exports)
        assert not edges <= _allowed_dependencies(module, sources)


def test_candidate_inference_cannot_import_training_or_simulation():
    module = f"{MODELS}.alternative.predict"
    names = {module, f"{MODELS}.alternative", SUPERVISION, CONTRACTS}
    trees = {name: ast.parse("") for name in names}
    exports = {name: None for name in names}
    exports[SUPERVISION] = {"TrainingPopulation"}
    trees[module] = ast.parse(
        "from hedging.models.training import TrainingPopulation\n"
    )
    with pytest.raises(AssertionError, match="runtime training dependency"):
        _import_edges(module, Path("predict.py"), trees, exports)
    trees[module] = ast.parse(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from hedging.models.training import TrainingPopulation\n"
    )
    static, runtime = _import_edges(module, Path("predict.py"), trees, exports)
    assert SUPERVISION in static and SUPERVISION not in runtime
    assert CONTRACTS not in _allowed_dependencies(module, names)


@pytest.fixture(scope="module")
def graphs():
    sources = _sources()
    trees = {m: ast.parse(p.read_text(encoding="utf-8")) for m, p in sources.items()}
    exports = {m: _exports(tree) for m, tree in trees.items()}
    project = {"finance_data_access", "hedging"}
    assert {m.split(".")[0] for m in sources} == project
    static, runtime = {}, {}
    for module, path in sources.items():
        edges, regular = _import_edges(module, path, trees, exports)
        assert "finance_data" not in {e.split(".")[0] for e in edges}, module
        internal = {e for e in edges if e.split(".")[0] in project}
        assert internal <= sources.keys(), (module, internal - sources.keys())
        static[module] = internal
        runtime[module] = regular & sources.keys()
        if module.split(".")[0] == "finance_data_access":
            assert all(e.split(".")[0] == "finance_data_access" for e in internal)
        else:
            permitted = _allowed_dependencies(module, sources) | {
                b for a, b in TYPE_ONLY if a == _owner(module)
            }
            if _owner(module) in _candidate_owners(sources, MODELS):
                permitted.add(SUPERVISION)  # _import_edges requires TYPE_CHECKING.
            assert internal <= permitted, (module, internal - permitted)
            assert not {e.split(".")[0] for e in edges} & PROVIDERS, (module, edges)
    return static, runtime


def _closure(root, graph, *, initializers=False):
    reached = set()
    pending = [root]
    while pending:
        current = pending.pop()
        if current in reached:
            continue
        reached.add(current)
        pending.extend(graph[current])
        if initializers and "." in current:
            pending.append(current.rpartition(".")[0])
    return reached


def test_static_dependencies_and_offline_closures(graphs):
    static, runtime = graphs
    list(TopologicalSorter(static).static_order())
    for module in runtime:
        if module.split(".")[0] == "hedging" and module != ACQUISITION:
            reachable = _closure(module, runtime, initializers=True)
            assert not {ACQUISITION, "finance_data_access"} & reachable, (
                module,
                reachable,
            )
    assert not {REF, CALIBRATION, "hedging.samples"} & _closure(
        GAUSSIAN, runtime, initializers=True
    )
    for entry in (SIM, CONTRACTS, "hedging.samples"):
        assert not {GAUSSIAN, CALIBRATION, REF} & _closure(
            entry, runtime, initializers=True
        )
    assert not {SIM, CONTRACTS, GAUSSIAN, CALIBRATION, "hedging.samples"} & _closure(
        REF, static
    )
    for entry in (
        MODELS,
        PREDICTIONS,
        PROBABILITIES,
        COMBINATION,
        DECISION,
    ):
        assert not {
            SIM,
            CONTRACTS,
            GAUSSIAN,
            SUPERVISION,
            "hedging.samples",
        } & _closure(entry, static, initializers=True)
    assert not {FITTING, PROBABILITIES} & _closure(COMBINATION, static)
    # Check indirect and deferred calls as well as direct imports. A shared
    # helper cannot smuggle a peer fitter, ledger or simulator into the chain.
    for owners in (
        _candidate_owners(runtime, MODELS),
        {LEDGER, EXECUTION},
        _candidate_owners(runtime, SIM),
    ):
        for module in runtime:
            owner = _owner(module)
            if owner in owners:
                reached = {
                    _owner(m) for m in _closure(module, runtime, initializers=True)
                }
                assert not (owners - {owner}) & reached, (module, reached)
    for entry in _candidate_owners(runtime, MODELS) | {
        FITTING,
        REFERENCE_FORECAST,
        DECISION,
    }:
        assert not {
            SUPERVISION,
            "hedging.samples",
            SIM,
            CALIBRATION,
            REAL_DATA,
            LEDGER,
            EXECUTION,
            EVALUATION,
        } & _closure(entry, runtime, initializers=True)
    for entry in (OBS, STATES, ACCOUNT, EXECUTION, LEDGER, REPLAY, EVALUATION):
        assert not {MODELS, REF, REAL_DATA, SIM, SUPERVISION} & _closure(
            entry, runtime, initializers=True
        )
    assert not (BASELINES | {FITTING, PROBABILITIES, COMBINATION}) & _closure(
        REFERENCE_FORECAST, runtime, initializers=True
    )
    assert not {DECISION, REPLAY, LEDGER, EXECUTION} & _closure(
        EVALUATION, runtime, initializers=True
    )


_IMPORT_PROBE = """
import importlib, json, os, pathlib, sys

entry, checkout, allowed, expanded, owners, provider_entry, model_entry = sys.argv[1:]
allowed = set(json.loads(allowed))
expanded = set(json.loads(expanded))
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
plain = loaded_project()
assert plain <= allowed, (entry, "plain import", plain - allowed)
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
assert loaded <= expanded, (entry, "explicit API access", loaded - expanded)
for name in loaded:
    assert pathlib.Path(sys.modules[name].__file__).resolve().is_relative_to(checkout), name
forbidden = {"lseg", "databento", "wrds", "psycopg2", "finance_data"}
if provider_entry == "offline":
    forbidden |= {"finance_data_access", "sqlalchemy"}
if entry.startswith("hedging") and model_entry != "candidate":
    forbidden |= {"sklearn"}
assert not forbidden.intersection(sys.modules), (entry, forbidden.intersection(sys.modules))
"""


@pytest.mark.parametrize(
    "entry",
    sorted(_sources()),
)
def test_module_imports_from_checkout_without_side_effects(entry, graphs):
    # Ancestor package initializers run even when importing a specific child.
    # A fresh interpreter per entry exposes accidentally eager sibling imports.
    module = entry
    _, runtime = graphs
    allowed = _closure(module, runtime, initializers=True)
    expanded = allowed.copy()
    for owner in FACADE_OWNERS.get(module, {}):
        expanded |= _closure(owner, runtime, initializers=True)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _IMPORT_PROBE,
            module,
            str(SRC),
            json.dumps(sorted(allowed)),
            json.dumps(sorted(expanded)),
            json.dumps(FACADE_OWNERS.get(module, {})),
            "provider"
            if module.split(".")[0] == "finance_data_access" or module == ACQUISITION
            else "offline",
            "candidate"
            if _owner(module) in _candidate_owners(runtime, MODELS)
            else "shared",
        ],
        check=True,
    )
