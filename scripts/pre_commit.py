"""Lightweight checks of staged blobs; never modify the index or working files."""

import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    names = git(
        "diff", "--cached", "--no-renames", "--name-only", "--diff-filter=ACMT", "-z"
    ).split(b"\0")
    paths = [name.decode("utf-8", errors="surrogateescape") for name in names if name]
    private_roots = {
        "data",
        "reports",
        "logs",
        "scratch",
        ".codexlocal",
        ".venv",
        "build",
        "dist",
    }
    with tempfile.TemporaryDirectory(prefix="hedging-pre-commit-") as directory:
        config = Path(directory) / "pyproject.toml"
        config.write_bytes(git("show", ":pyproject.toml"))
        for name in paths:
            path = PurePosixPath(name)
            if (
                path.parts[0] in private_roots
                or path.name in {".pgpass", "lseg-data.config.json"}
                or (
                    (path.name == ".env" or path.name.startswith(".env."))
                    and path.name != ".env.example"
                )
            ):
                raise ValueError(f"Keep private/generated paths out of Git: {name}")
            if path.suffix not in {".py", ".pyi", ".ipynb"}:
                continue
            content = git("show", f":{name}")
            if path.suffix == ".ipynb":
                notebook = json.loads(content)
                if any(
                    cell.get("outputs") or cell.get("attachments")
                    for cell in notebook["cells"]
                ):
                    raise ValueError(f"Clear notebook outputs and attachments: {name}")
                continue
            for command in (["check", "--no-fix"], ["format", "--check"]):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "ruff",
                        *command,
                        "--no-cache",
                        "--config",
                        str(config),
                        "--stdin-filename",
                        name,
                        "-",
                    ],
                    input=content,
                    check=True,
                )
    print("Staged checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f"Pre-commit failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
