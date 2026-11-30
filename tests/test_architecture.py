"""Local import contracts for the M1/M2 production sources in this checkout."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
# Keep the notebook prototypes available locally, outside the production graph.
LEGACY = {"hedging.baseline", "hedging.pilot"}
ALLOWED = {
    "hedging": set(),
    "hedging.observations": set(),
    "hedging.ciz": set(),
    "hedging.cohort_io": set(),
    "hedging.paths": set(),
    "hedging.panel": {"hedging.observations", "hedging.ciz", "hedging.cohort_io"},
    "hedging.universe": {"hedging.observations", "hedging.ciz", "hedging.cohort_io"},
    "hedging.wrds_cohort": {"hedging.cohort_io", "finance_data"},
    "hedging.reference": {"hedging.observations"},
    "hedging.samples": {"hedging.observations"},
    "hedging.calibration": {"hedging.observations", "hedging.reference"},
    "hedging.simulation": {"hedging.observations"},
}
TYPE_ONLY = {("hedging.simulation", "hedging.calibration")}
PROVIDERS = {"wrds", "lseg", "databento", "psycopg2", "sqlalchemy"}


def _sources():
    modules = {}
    for path in SRC.rglob("*.py"):
        parts = path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts).removesuffix(".__init__")
        if name not in LEGACY:
            modules[name] = path
    return modules


def _import_edges(module, path, sources):
    """Resolve ordinary, relative, re-exported and literal dynamic imports."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    aliases = {}
    imports = []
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
                target = symbol if symbol in sources or symbol in LEGACY else owner
                imports.append((node, target))
                if owner.startswith("hedging") or (
                    module.startswith("hedging") and owner.startswith("finance_data")
                ):
                    assert not name.name.startswith("_") and name.name != "*", (
                        module,
                        symbol,
                        node.lineno,
                    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            prefix = ast.unparse(node.value).split(".")
            owner = ".".join([aliases.get(prefix[0], ""), *prefix[1:]])
            if module.startswith("hedging") and node.attr.startswith("_"):
                assert not any(
                    owner == name or owner.startswith(name + ".") for name in sources
                ), (module, owner, node.attr)
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            root, dot, suffix = name.partition(".")
            name = aliases.get(root, root) + dot + suffix
            if name in {"importlib.import_module", "__import__", "builtins.__import__"}:
                # Runtime-selected SDK operations are allowed; module ownership
                # must remain inspectable if a new dynamic import is introduced.
                target = ast.literal_eval(node.args[0])
                if target.startswith("."):
                    assert len(node.args) == 2
                    context = node.args[1]
                    owner = (
                        package
                        if ast.unparse(context) == "__package__"
                        else ast.literal_eval(context)
                    )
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
    for node, target in imports:
        if (module, target) in TYPE_ONLY:
            assert node in guarded, (module, target, node.lineno)
    return {target for _, target in imports}


def test_discovered_production_modules_have_acyclic_permitted_dependencies():
    sources = _sources()
    assert {name.split(".")[0] for name in sources} == {"hedging", "finance_data"}
    assert {name for name in sources if name.split(".")[0] == "hedging"} == set(ALLOWED)
    graph = {}
    for module, path in sources.items():
        edges = _import_edges(module, path, sources)
        internal = {e for e in edges if e.split(".")[0] in {"finance_data", "hedging"}}
        assert internal <= sources.keys(), (module, internal - sources.keys())
        graph[module] = internal
        if module.startswith("finance_data"):
            assert all(e.split(".")[0] != "hedging" for e in internal), (module, edges)
        else:
            permitted = ALLOWED[module] | {b for a, b in TYPE_ONLY if a == module}
            assert internal <= permitted, (module, internal - permitted)
            assert not {e.split(".")[0] for e in edges} & PROVIDERS, (module, edges)
    list(TopologicalSorter(graph).static_order())


_IMPORT_PROBE = """
import importlib, os, pathlib, sys

entry, checkout, *allowed = sys.argv[1:]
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
module = importlib.import_module(entry)
guarding = False
assert not blocked, (entry, blocked)
assert pathlib.Path(module.__file__).resolve().is_relative_to(checkout), module.__file__
research = {m for m in sys.modules if m == "hedging" or m.startswith("hedging.")}
assert research <= set(allowed), (entry, research - set(allowed))
if entry not in {"hedging.wrds_cohort", "finance_data"}:
    forbidden = {"finance_data", "lseg", "databento", "wrds", "psycopg2", "sqlalchemy"}
    assert not forbidden.intersection(sys.modules), (entry, forbidden.intersection(sys.modules))
"""


@pytest.mark.parametrize("module", ["finance_data", *ALLOWED])
def test_import_is_offline_and_loads_only_runtime_dependencies(module):
    # An isolated interpreter per entry also detects a type-only edge turning
    # into an eager import. The shared editable install must resolve this checkout.
    graph = TopologicalSorter(ALLOWED)
    reachable = {}
    for name in graph.static_order():
        reachable[name] = {name}
        for dep in ALLOWED.get(name, ()):
            reachable[name].update(reachable[dep])
    allowed = reachable[module] | (
        {"hedging"} if module.startswith("hedging") else set()
    )
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", _IMPORT_PROBE, module, str(SRC), *allowed],
        check=True,
    )
