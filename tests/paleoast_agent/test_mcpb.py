from __future__ import annotations

import ast
import importlib.util
import json
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MCPB_DIR = ROOT / "mcpb"


def _load_script(name: str):
    path = ROOT / "scripts" / name
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_declares_required_fields() -> None:
    payload = json.loads((MCPB_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert payload["manifest_version"] == "0.3"
    assert payload["name"] == "paleoast-agent"
    assert payload["description"]
    assert payload["author"]["name"]
    server = payload["server"]
    assert server["type"] == "uv"
    assert server["entry_point"] == "server/entry.py"
    assert server["pyproject"] == "pyproject.toml"


def test_manifest_version_matches_pyproject() -> None:
    manifest = json.loads((MCPB_DIR / "manifest.json").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert manifest["version"] == project["project"]["version"]


def test_entry_imports_package_main() -> None:
    path = MCPB_DIR / "server" / "entry.py"
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert len(imports) == 1
    assert imports[0].level == 0
    assert imports[0].module == "paleoast_agent.mcp"
    assert [alias.name for alias in imports[0].names] == ["main"]


def test_mcpb_pyproject_declares_agent_extra_and_console_script() -> None:
    payload = tomllib.loads((MCPB_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = payload["project"]["dependencies"]
    assert any(requirement.startswith("paleoast[agent]") for requirement in dependencies)
    assert payload["project"]["scripts"]["paleoast-agent-mcp"] == "paleoast_agent.mcp:main"


def test_build_mcpb_creates_zip_with_manifest_and_entry(tmp_path: Path) -> None:
    build = _load_script("build_mcpb.py")
    output = tmp_path / "paleoast-agent.mcpb"
    summary = build.build_mcpb(output)
    assert output.is_file()
    assert summary["path"] == str(output.resolve())
    assert summary["size"] == output.stat().st_size
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
    assert {"manifest.json", "server/entry.py", "pyproject.toml"} <= names


def test_bundle_contains_no_platform_binaries(tmp_path: Path) -> None:
    build = _load_script("build_mcpb.py")
    output = tmp_path / "bundle.mcpb"
    build.build_mcpb(output)
    with zipfile.ZipFile(output) as archive:
        suffixes = {Path(name).suffix for name in archive.namelist()}
    assert not suffixes & {".so", ".dll", ".dylib", ".exe", ".pyd", ".bin"}


def test_build_mcpb_rejects_an_invalid_manifest() -> None:
    build = _load_script("build_mcpb.py")
    with pytest.raises(build.McpbBuildError):
        build.validate_manifest({"manifest_version": "0.2"})
