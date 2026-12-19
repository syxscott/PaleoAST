"""Copy the repository ``harness/`` templates into the installable package.

Run this before building a wheel or sdist so a pip install can render MCP
client configs without the source repository.  The copy is idempotent: a
second run leaves the same files and the same ``MANIFEST.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

CLIENT_IDS: tuple[str, ...] = ("claude-code", "codex", "workbuddy", "minimax-code")
MANIFEST_NAME = "MANIFEST.json"
README_NAME = "README.md"
_CHUNK = 65536


class HarnessTemplateError(RuntimeError):
    """Raised when the harness source tree is incomplete."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_files(root: Path) -> list[Path]:
    return sorted(
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def _check_source(source: Path) -> None:
    if not source.is_dir():
        raise HarnessTemplateError(f"harness source is missing: {source}")
    if not (source / README_NAME).is_file():
        raise HarnessTemplateError(f"harness source has no {README_NAME}: {source}")
    missing = [name for name in CLIENT_IDS if not (source / name).is_dir()]
    if missing:
        raise HarnessTemplateError("harness source is missing client templates: " + ", ".join(missing))


def collect(source: Path, destination: Path) -> dict[str, Any]:
    """Copy ``source`` into ``destination`` and return the manifest payload."""

    source = Path(source)
    destination = Path(destination)
    _check_source(source)

    wanted = {path.as_posix() for path in _relative_files(source)}
    for relative in sorted(wanted):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)

    # A second run must be a no-op, so drop files a previous run left behind.
    # ``__init__.py`` is package source, not a copied template.
    for path in sorted(destination.rglob("*"), reverse=True):
        if not path.is_file():
            continue
        relative = path.relative_to(destination).as_posix()
        if relative in wanted or path.name in {"__init__.py", MANIFEST_NAME}:
            continue
        path.unlink()
    for directory in sorted(
        (path for path in destination.rglob("*") if path.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()

    # The manifest describes the templates, never itself: on a second run the
    # file is already on disk and would otherwise make the payload unstable.
    entries = []
    for relative in _relative_files(destination):
        if relative.name == MANIFEST_NAME:
            continue
        path = destination / relative
        entries.append({"path": relative.as_posix(), "size": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {"clients": list(CLIENT_IDS), "source": "harness", "files": entries}
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy harness/ into the installable package.")
    parser.add_argument("--source", type=Path, default=_repo_root() / "harness", help="Harness template tree")
    parser.add_argument(
        "--destination",
        type=Path,
        default=_repo_root() / "paleoast_agent" / "harness_templates",
        help="Package directory that receives the templates",
    )
    args = parser.parse_args(argv)
    try:
        manifest = collect(args.source, args.destination)
    except HarnessTemplateError as exc:
        print(f"collect_harness: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"destination": str(args.destination), "files": len(manifest["files"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
