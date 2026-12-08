from __future__ import annotations

import inspect
import json
import tomllib
from pathlib import Path

import pytest

from paleoast_agent.cli import build_parser, main
from paleoast_agent.mcp import build_server

ROOT = Path(__file__).resolve().parents[2]


def test_cli_exposes_reproducibility_and_registry_commands() -> None:
    parser = build_parser()
    repro = parser.parse_args(["repro", "verify", "--root", "demo", "--run", "run_1", "--baseline", "run_0"])
    assert repro.command == "repro"
    assert repro.action == "verify"
    assert repro.root == Path("demo")

    lock = parser.parse_args(["repro", "export-lock", "--output", "environment-lock.json"])
    assert lock.command == "repro"
    assert lock.action == "export-lock"

    registry = parser.parse_args(["registry", "resolve", "--registry", "projects.json", "--id", "demo"])
    assert registry.command == "registry"
    assert registry.action == "resolve"
    assert registry.registry == Path("projects.json")


def test_registry_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    registry = tmp_path / "registry.json"

    assert main(["registry", "add", "--registry", str(registry), "--id", "demo", "--root", str(project_root)]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["project_id"] == "demo"

    assert main(["registry", "resolve", "--registry", str(registry), "--id", "demo"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["root"] == project_root.resolve().as_posix()

    assert main(["registry", "remove", "--registry", str(registry), "--id", "demo"]) == 0
    capsys.readouterr()
    assert main(["registry", "list", "--registry", str(registry)]) == 0
    assert json.loads(capsys.readouterr().out) == {"projects": []}

    assert (
        main(["registry", "add", "--registry", str(registry), "--id", "missing", "--root", str(tmp_path / "missing")])
        == 2
    )
    assert json.loads(capsys.readouterr().err)["code"] == "invalid_project_root"


def test_repro_export_lock_writes_versions_without_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "state" / "environment-lock.json"
    assert main(["repro", "export-lock", "--output", str(destination)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "paleoast_environment_lock_v1"
    assert payload["distributions"]
    assert "environment" not in payload
    assert json.loads(destination.read_text(encoding="utf-8")) == payload


def test_build_server_accepts_additive_hardening_options() -> None:
    parameters = inspect.signature(build_server).parameters
    assert "project_resolver" in parameters
    assert "operations_config" in parameters
    assert "protocol_extras" in parameters


def test_agent_extra_declares_oidc_jwt_dependency() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    agent = project["project"]["optional-dependencies"]["agent"]
    assert any(requirement.lower().startswith("pyjwt[crypto]") for requirement in agent)
