"""Check tracked Python, explicitly selected delivery files and the active environment."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def run_check(label, command, env):
    print(f"\n== {label} ==", flush=True)
    try:
        code = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except OSError as error:
        print(f"Could not run check: {error}", flush=True)
        code = 1
    print(f"{'PASS' if code == 0 else 'FAIL'}: {label} (exit {code})", flush=True)
    return code == 0


def write_coverage_config(directory, sources):
    """Add Git's source scope to the shared settings for this check run."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        settings = tomllib.load(handle)["tool"]["coverage"]
    settings["run"]["include"] = sources
    # Fresh data prevents a failed test startup from reusing an older run.
    settings["run"]["data_file"] = str(directory / ".coverage")
    config = directory / "coverage.toml"
    config.write_text(
        "\n".join(
            f"[tool.coverage.{section}]\n"
            + "\n".join(
                f"{key} = {json.dumps(value)}" for key, value in options.items()
            )
            for section, options in settings.items()
        )
        + "\n",
        encoding="utf-8",
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include",
        nargs="+",
        default=[],
        metavar="FILE",
        help="Additional checkout-relative Python file in the delivery",
    )
    parser.add_argument(
        "--move",
        nargs=2,
        action="append",
        default=[],
        metavar=("OLD", "NEW"),
        help="Check the new path of an explicitly moved, unstaged Python file",
    )
    args = parser.parse_args()
    additional = set()
    for name in [*args.include, *(new for _, new in args.move)]:
        path = (ROOT / name).resolve()
        if (
            not path.is_relative_to(ROOT)
            or path.suffix != ".py"
            or not path.is_file()
            or path.relative_to(ROOT).parts[0]
            not in {"src", "tests", "scripts", "notebooks"}
        ):
            parser.error(
                f"Expected a Python file under src/, tests/, scripts/ or notebooks/: {name}"
            )
        additional.add(path.relative_to(ROOT).as_posix())
    if sys.prefix == sys.base_prefix:
        print("FAIL: Run this script with the project's existing virtual environment.")
        return 1

    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"FAIL: Cannot list tracked Python files: {error}")
        return 1

    tracked = {os.fsdecode(name) for name in result.stdout.split(b"\0") if name}
    moved_to = set()
    for old, new in args.move:
        destination = (ROOT / new).resolve().relative_to(ROOT).as_posix()
        if (
            old not in tracked
            or (ROOT / old).exists()
            or Path(old).parts[0] != Path(destination).parts[0]
            or destination in tracked | moved_to
        ):
            parser.error(
                f"Expected a missing tracked source or test and a unique new path: {old} -> {new}"
            )
        tracked.remove(old)
        moved_to.add(destination)
        print(f"Checking moved file: {old} -> {destination}", flush=True)
    if additional:
        print("Explicit delivery files:", *sorted(additional), sep="\n  ", flush=True)
    selected = tracked | additional
    # Check this entry point even before it has been added to Git.
    files = sorted(selected | {Path(__file__).resolve().relative_to(ROOT).as_posix()})
    tests = sorted(
        name
        for name in selected
        if Path(name).parts[0] == "tests" and Path(name).name.startswith("test")
    )
    if not tests:
        # Never let pytest fall back to discovery without explicit file arguments.
        print(
            "FAIL: No selected tests/test*.py files were found (including subfolders). "
            "Pytest was not started."
        )
        return 1

    sources = sorted(name for name in selected if Path(name).parts[0] == "src")
    if not sources:
        print("FAIL: No selected src/**/*.py files were found for coverage.")
        return 1

    env = os.environ.copy()
    env["UV_PROJECT_ENVIRONMENT"] = sys.prefix
    env["UV_PYTHON_DOWNLOADS"] = "never"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    python = sys.executable
    uv = ["uv", "--project", str(ROOT)]
    print(f"Python: {python}", flush=True)
    print(
        f"Checking {len(files)} Python files and {len(tests)} test files; "
        f"coverage includes {len(sources)} selected source files.",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="hedging-coverage-") as directory:
        config = str(write_coverage_config(Path(directory), sources))
        checks = [
            (
                "Ruff lint",
                [python, "-m", "ruff", "check", "--no-fix", "--no-cache", "--", *files],
            ),
            (
                "Ruff format",
                [python, "-m", "ruff", "format", "--check", "--no-cache", "--", *files],
            ),
            (
                "Import contracts",
                [*uv, "run", "--locked", "--no-sync", "lint-imports", "--no-cache"],
            ),
            (
                "Public interface types",
                [python, "-m", "pyright", "--pythonpath", python],
            ),
            (
                "pytest",
                [
                    python,
                    "-B",
                    "-m",
                    "pytest",
                    "-v",
                    "-p",
                    "no:cacheprovider",
                    # The following option keeps --cov from consuming a test path.
                    "--cov",
                    "--cov-config",
                    config,
                    "--cov-report=",
                    *tests,
                ],
            ),
            # Explicit files also report tracked modules that no test imported.
            (
                "Coverage summary",
                [python, "-m", "coverage", "report", "--rcfile", config, *sources],
            ),
            (
                "Coverage JSON",
                [python, "-m", "coverage", "json", "--rcfile", config, *sources],
            ),
            ("Lockfile consistency", [*uv, "lock", "--check", "--python", python]),
            (
                "Environment synchronization",
                [*uv, "sync", "--locked", "--check", "--python", python],
            ),
            ("Dependency compatibility", [*uv, "pip", "check", "--python", python]),
        ]
        results = [(label, run_check(label, command, env)) for label, command in checks]
    print("\n== Summary ==", flush=True)
    for label, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {label}", flush=True)
    return 0 if all(passed for _, passed in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
