"""Build the PaleoAST Agent MCP Bundle (MCPB).

The bundle is a single zip archive with the layout MCPB hosts expect:

    paleoast-agent.mcpb
      manifest.json
      pyproject.toml
      server/entry.py

Nothing is published: this script validates the manifest and zips the
``mcpb/`` directory into one ``.mcpb`` file.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "0.4"
MANIFEST_NAME = "manifest.json"
SERVER_TYPE = "uv"
REQUIRED_TOP_LEVEL = ("manifest_version", "name", "version", "description", "author", "server")


class McpbBuildError(RuntimeError):
    """Raised when the MCPB source tree or manifest is invalid."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _require_text(mapping: dict[str, Any], key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise McpbBuildError(f"{where} must declare a non-empty string '{key}'")
    return value


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Raise :class:`McpbBuildError` when *manifest* is not a valid MCPB manifest."""

    for field in REQUIRED_TOP_LEVEL:
        if field not in manifest:
            raise McpbBuildError(f"manifest is missing required field '{field}'")
    if manifest["manifest_version"] != MANIFEST_VERSION:
        raise McpbBuildError(f"manifest_version must be '{MANIFEST_VERSION}'")
    _require_text(manifest, "name", "manifest")
    _require_text(manifest, "version", "manifest")
    _require_text(manifest, "description", "manifest")

    author = manifest["author"]
    if not isinstance(author, dict):
        raise McpbBuildError("manifest.author must be an object")
    _require_text(author, "name", "manifest.author")

    server = manifest["server"]
    if not isinstance(server, dict):
        raise McpbBuildError("manifest.server must be an object")
    if server.get("type") != SERVER_TYPE:
        raise McpbBuildError(f"manifest.server.type must be '{SERVER_TYPE}'")
    _require_text(server, "entry_point", "manifest.server")
    _require_text(server, "pyproject", "manifest.server")


def _bundle_files(source: Path) -> list[Path]:
    return sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def build_mcpb(output: Path) -> dict[str, Any]:
    """Zip the ``mcpb/`` directory into *output*; return its path, size and file count."""

    source = _repo_root() / "mcpb"
    if not source.is_dir():
        raise McpbBuildError(f"MCPB source directory is missing: {source}")

    manifest_path = source / MANIFEST_NAME
    if not manifest_path.is_file():
        raise McpbBuildError(f"MCPB manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise McpbBuildError(f"MCPB manifest is not valid JSON: {exc}") from exc
    validate_manifest(manifest)

    for key in ("entry_point", "pyproject"):
        referenced = source / manifest["server"][key]
        if not referenced.is_file():
            raise McpbBuildError(f"manifest references a missing file: {referenced}")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = _bundle_files(source)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.relative_to(source).as_posix())
    return {"path": str(output.resolve()), "size": output.stat().st_size, "files": len(files)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the PaleoAST Agent MCPB bundle.")
    parser.add_argument("--output", type=Path, default=_repo_root() / "dist" / "paleoast-agent.mcpb")
    args = parser.parse_args(argv)
    try:
        summary = build_mcpb(args.output)
    except McpbBuildError as exc:
        print(f"build_mcpb: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
