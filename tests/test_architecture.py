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
LEGACY = {"hedging.baseline", "hedging.pilot"}
REAL_DATA = "hedging.real_data"
SIM = "hedging.simulation"
OBS = "hedging.observations"
REF = "hedging.reference"
STATES = "hedging.mechanisms"
CIZ = f"{REAL_DATA}.ciz"
MEMBERSHIP = f"{REAL_DATA}.cohort_io"
PANEL = f"{REAL_DATA}.panel"
ACQUISITION = f"{REAL_DATA}.wrds_cohort"
GAUSSIAN = f"{SIM}.gaussian"
CONTRACTS = f"{SIM}.contracts"
CALIBRATION = f"{SIM}.calibration"
MODELS = "hedging.models"
PREDICTIONS = f"{MODELS}.contracts"
FITS = f"{MODELS}.estimators"
SUPERVISION = f"{MODELS}.training"
PROBABILITIES = f"{MODELS}.probabilities"
COMBINATION = f"{MODELS}.combination"
PROVIDERS = {"wrds", "lseg", "databento", "psycopg2", "sqlalchemy"}

# Assign each research module a responsibility. A new assembler, for example,
# can join its role without listing every caller or duplicating its rules.
ROLES = (
    ({"hedging", OBS, STATES, "hedging.paths", CIZ, MEMBERSHIP}, set()),
    ({PANEL, f"{REAL_DATA}.universe"}, {OBS, CIZ, MEMBERSHIP}),
    ({ACQUISITION}, {MEMBERSHIP, "finance_data_access"}),
    ({REF}, {OBS}),
    ({"hedging.samples"}, {OBS, STATES, CONTRACTS}),
    ({CONTRACTS}, {OBS}),
    ({GAUSSIAN}, {CONTRACTS, OBS, STATES}),
    ({CALIBRATION}, {OBS, REF}),
    ({REAL_DATA}, {PANEL}),
    ({SIM}, {CONTRACTS, GAUSSIAN}),  # Gaussian is reachable only on legacy name lookup.
    ({MODELS}, {PREDICTIONS}),
    ({PREDICTIONS}, {REF, OBS, STATES}),
    ({SUPERVISION}, {PREDICTIONS, REF, "hedging.samples"}),
    ({FITS, PROBABILITIES, COMBINATION}, {PREDICTIONS, STATES}),
    ({"hedging.decision"}, {PREDICTIONS}),
)
TYPE_ONLY = {(GAUSSIAN, CALIBRATION)}

# These are independently published package APIs. Re-exports must be the
# owner's objects, including their method/type identity.
FACADE_OWNERS = {
    MODELS: {PREDICTIONS: ["Experiment", "Signals"]},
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


def _sources():
    modules = {}
    for path in SRC.rglob("*.py"):
        parts = path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts).removesuffix(".__init__")
        if name not in LEGACY:
            modules[name] = path
    return modules


def _subsystem(name):
    if name.startswith("finance_data_access."):
        return "finance_data_access"
    if name.startswith(f"{SIM}."):
        # Calibration, each DGP and the shared output have different owners.
        return name
    return ".".join(name.split(".")[:2])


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
                if symbol in trees or symbol in LEGACY:
                    imports.append((node, symbol))
                else:
                    imports.append((node, owner))
                    public_symbol(owner, name.name, node)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            prefix = ast.unparse(node.value).split(".")
            owner = ".".join([aliases.get(prefix[0], ""), *prefix[1:]])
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
        if module == SIM
        and isinstance(func, ast.FunctionDef)
        and func.name == "__getattr__"
        for child in ast.walk(func)
    }
    for node, target in imports:
        if (module, target) in TYPE_ONLY:
            assert (
                node in guarded
                and isinstance(node, ast.ImportFrom)
                and [n.name for n in node.names] == ["CalibrationResult"]
            ), (module, target, node.lineno)
        if (module, target) == (SIM, GAUSSIAN):
            assert node in deferred, (module, "eager Gaussian import", node.lineno)
    return (
        {target for _, target in imports},
        {target for node, target in imports if node not in guarded | deferred},
    )


@pytest.fixture(scope="module")
def graphs():
    sources = _sources()
    trees = {m: ast.parse(p.read_text(encoding="utf-8")) for m, p in sources.items()}
    exports = {m: _exports(tree) for m, tree in trees.items()}
    project = {"finance_data_access", "hedging"}
    assert {m.split(".")[0] for m in sources} == project
    allowed = {m: deps for modules, deps in ROLES for m in modules}
    assert {m for m in sources if m.split(".")[0] == "hedging"} == allowed.keys()
    static, runtime = {}, {}
    for module, path in sources.items():
        edges, regular = _import_edges(module, path, trees, exports)
        assert "finance_data" not in {e.split(".")[0] for e in edges}, module
        internal = {e for e in edges if e.split(".")[0] in project}
        assert internal <= sources.keys(), (module, internal - sources.keys())
        static[module] = internal
        runtime[module] = internal & regular
        if module.split(".")[0] == "finance_data_access":
            assert all(e.split(".")[0] == "finance_data_access" for e in internal)
        else:
            permitted = allowed[module] | {b for a, b in TYPE_ONLY if a == module}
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
        FITS,
        PROBABILITIES,
        COMBINATION,
        "hedging.decision",
    ):
        assert not {
            SIM,
            CONTRACTS,
            GAUSSIAN,
            SUPERVISION,
            "hedging.samples",
        } & _closure(entry, static, initializers=True)
    assert not {FITS, PROBABILITIES} & _closure(COMBINATION, static)


_IMPORT_PROBE = """
import importlib, json, os, pathlib, sys

entry, checkout, allowed, owners, provider_entry, compatibility = sys.argv[1:]
allowed = set(json.loads(allowed))
owners = json.loads(owners)
blocked = []
guarding = True
def check_import(event, args):
    if not guarding:
        return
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
module = importlib.import_module(entry)
if entry.split(".")[0] == "hedging" or owners:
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
if compatibility:
    assert "hedging.simulation.gaussian" not in sys.modules
    from hedging.simulation import SimulatedFamily, SimulationSettings, simulate_family
    gaussian = sys.modules["hedging.simulation.gaussian"]
    for name in ("SimulatedFamily", "SimulationSettings", "simulate_family"):
        assert globals()[name] is getattr(gaussian, name), name
sys.setprofile(None)
guarding = False
assert not blocked, (entry, blocked)
loaded = {m for m in sys.modules if m.split(".")[0] in {"hedging", "finance_data_access"}}
assert loaded <= allowed, (entry, loaded - allowed)
for name in loaded:
    assert pathlib.Path(sys.modules[name].__file__).resolve().is_relative_to(checkout), name
forbidden = {"lseg", "databento", "wrds", "psycopg2", "finance_data"}
if provider_entry == "offline":
    forbidden |= {"finance_data_access", "sqlalchemy"}
if entry in {"hedging", "hedging.mechanisms", "hedging.paths"}:
    forbidden |= {"numpy", "pandas"}
assert not forbidden.intersection(sys.modules), (entry, forbidden.intersection(sys.modules))
"""


@pytest.mark.parametrize(
    "entry",
    sorted(m for m in _sources() if not m.rpartition(".")[-1].startswith("_"))
    + [f"{SIM}:m2-aliases"],
)
def test_public_entry_point_imports_from_checkout_without_side_effects(entry, graphs):
    # Ancestor package initializers run even when importing a specific child.
    # A fresh interpreter per entry exposes accidentally eager sibling imports.
    module, _, compatibility = entry.partition(":")
    _, runtime = graphs
    allowed = _closure(module, runtime, initializers=True)
    if compatibility:
        allowed |= _closure(GAUSSIAN, runtime, initializers=True)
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
            json.dumps(FACADE_OWNERS.get(module, {})),
            "provider"
            if module.split(".")[0] == "finance_data_access" or module == ACQUISITION
            else "offline",
            compatibility,
        ],
        check=True,
    )
