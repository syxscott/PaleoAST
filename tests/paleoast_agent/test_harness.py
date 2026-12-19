from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent import harness
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    ProjectStore(root).create("demo", DataMatrix([[1.0, 2.0], [3.0, 4.0]], col_labels=["x", "y"]))
    return root


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "home"
    directory.mkdir()
    monkeypatch.setattr(harness, "_home", lambda: directory)
    return directory


def test_config_paths(home: Path, project: Path) -> None:
    assert harness.config_path("claude-code", project_root=project) == home / ".claude.json"
    assert harness.config_path("claude-code", scope="project", project_root=project) == project / ".mcp.json"
    assert harness.config_path("codex", project_root=project) == home / ".codex" / "config.toml"
    assert harness.config_path("codex", scope="project", project_root=project) == project / ".codex" / "config.toml"
    assert harness.config_path("workbuddy", project_root=project) == home / ".codebuddy" / "mcp.json"
    assert harness.config_path("minimax-code", project_root=project) == home / ".minimax" / "mcp.json"


def test_render_json_preserves_existing_servers(project: Path) -> None:
    existing = json.dumps({"mcpServers": {"other": {"command": "other"}}})
    text = harness.render_config("claude-code", project, command=["paleoast-agent-mcp"], existing=existing)
    data = json.loads(text)
    assert data["mcpServers"]["other"] == {"command": "other"}
    entry = data["mcpServers"]["paleoast"]
    assert entry["command"] == "paleoast-agent-mcp"
    assert entry["args"][-2:] == ["--project", str(project.resolve())]


def test_render_codex_upserts_only_its_block(project: Path) -> None:
    existing = (
        "[mcp_servers.other]\n"
        'command = "other"\n'
        "\n"
        "[mcp_servers.paleoast]\n"
        'command = "old"\n'
        'args = ["--project", "old"]\n'
    )
    text = harness.render_config("codex", project, command=["paleoast-agent-mcp"], existing=existing)
    assert "[mcp_servers.other]" in text
    assert 'command = "old"' not in text
    assert 'command = "paleoast-agent-mcp"' in text
    assert json.dumps(str(project.resolve())) in text


def test_render_codex_replaces_block_with_trailing_comment(project: Path) -> None:
    existing = '[mcp_servers.paleoast] # old entry\ncommand = "old"\n'
    text = harness.render_config("codex", project, command=["paleoast-agent-mcp"], existing=existing)
    assert 'command = "old"' not in text
    assert 'command = "paleoast-agent-mcp"' in text


def test_install_writes_and_backs_up(project: Path, home: Path) -> None:
    path = home / ".claude.json"
    path.write_text(json.dumps({"mcpServers": {"other": {"command": "other"}}}), encoding="utf-8")
    result = harness.install("claude-code", project, command=["paleoast-agent-mcp"])
    assert result["written"] is True
    assert path.with_name(".claude.json.bak").is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "other" in data["mcpServers"]
    assert "paleoast" in data["mcpServers"]


def test_print_config_does_not_echo_existing(project: Path, home: Path) -> None:
    (home / ".claude.json").write_text(
        json.dumps({"mcpServers": {"secret": {"command": "do-not-print"}}}), encoding="utf-8"
    )
    text = harness.print_config("claude-code", project, command=["paleoast-agent-mcp"])
    assert "do-not-print" not in text
    assert "paleoast" in text


def test_doctor_reports_missing_clients_noncritical(project: Path, home: Path) -> None:
    report = harness.doctor(project)
    assert report["healthy"] is True
    clients = {item["name"]: item for item in report["checks"] if item["name"].startswith("client:")}
    assert clients["client:claude-code"]["ok"] is False
    assert clients["client:claude-code"]["critical"] is False


def test_doctor_strict_exits_nonzero_without_client_configs(
    project: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    assert main(["doctor", "--strict", "--project", str(project)]) == 1
    capsys.readouterr()


def test_doctor_reports_missing_mcp_command(project: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness, "resolve_mcp_command", lambda: ["/nonexistent/paleoast-agent-mcp"])
    report = harness.doctor(project)
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["mcp-command"]["ok"] is False
    assert report["healthy"] is False


def test_install_rejects_non_project(tmp_path: Path, home: Path) -> None:
    with pytest.raises(AgentError) as caught:
        harness.install("claude-code", tmp_path, command=["paleoast-agent-mcp"])
    assert caught.value.code == "invalid_project"
