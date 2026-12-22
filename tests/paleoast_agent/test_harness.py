from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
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
    # VS Code and Claude Desktop user configs live under %APPDATA% on Windows;
    # keep those inside tmp_path so a failing test cannot touch the real profile.
    monkeypatch.setattr(harness, "_appdata", lambda: directory / "AppData")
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


def _real_command() -> list[str]:
    return [sys.executable, "-m", "paleoast_agent.mcp"]


def test_verify_client_real_handshake(project: Path) -> None:
    result = harness.verify_client(
        "claude-code",
        project,
        command=_real_command(),
        timeout_s=60.0,
    )
    assert result["verified"] is True
    assert "project_inspect" in result["tools"]
    assert result["server_version"] == version("paleoast")


def test_verify_client_invalid_command(project: Path) -> None:
    result = harness.verify_client("claude-code", project, command=["/nonexistent/paleoast-agent-mcp"])
    assert result["verified"] is False
    assert result["error"]["code"] == "verify_command_not_found"


def test_verify_client_invalid_project(tmp_path: Path) -> None:
    empty = tmp_path / "not-a-project"
    empty.mkdir()
    result = harness.verify_client("codex", empty)
    assert result["error"]["code"] == "invalid_project"


def test_verify_client_config_missing_entry(project: Path, home: Path) -> None:
    result = harness.verify_client_config("claude-code", project)
    assert result["verified"] is False
    assert result["error"]["code"] == "client_entry_missing"


def test_verify_client_config_missing_codex_entry(project: Path, home: Path) -> None:
    (home / ".codex").mkdir()
    (home / ".codex" / "config.toml").write_text('[mcp_servers.other]\ncommand = "other"\n', encoding="utf-8")
    result = harness.verify_client_config("codex", project)
    assert result["verified"] is False
    assert result["error"]["code"] == "client_entry_missing"


def test_verify_client_config_reads_codex_entry(project: Path, home: Path) -> None:
    (home / ".codex").mkdir()
    command = _real_command()
    args = [*command[1:], "--project", str(project.resolve())]
    (home / ".codex" / "config.toml").write_text(
        f"[mcp_servers.paleoast]\ncommand = {json.dumps(command[0])}\nargs = {json.dumps(args)}\n",
        encoding="utf-8",
    )
    result = harness.verify_client_config("codex", project)
    assert result["verified"] is True
    assert "project_inspect" in result["tools"]


def test_doctor_reports_missing_bridge(project: Path, home: Path) -> None:
    report = harness.doctor(project)
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["bridge"]["ok"] is False
    assert "not bound" in checks["bridge"]["detail"]


@contextmanager
def _bound_not_listening() -> Iterator[int]:
    # Keep the socket bound (but not listening) for the whole with-block so the
    # port cannot be handed to another process while doctor connects to it.
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        yield sock.getsockname()[1]
    finally:
        sock.close()


def test_doctor_verify_unreachable_bridge(project: Path, home: Path) -> None:
    with _bound_not_listening() as port:
        bridge = {
            "host": "127.0.0.1",
            "port": port,
            "token": "test-token",
            "project_root": str(project.resolve()),
        }
        (project / "agent-bridge.json").write_text(json.dumps(bridge), encoding="utf-8")
        report = harness.doctor(project, verify=True)
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["bridge"]["ok"] is False
    assert "bridge_unavailable" in checks["bridge"]["detail"]


def _start_fake_bridge() -> tuple[int, threading.Thread]:
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    def serve() -> None:
        try:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(10.0)
                data = b""
                while b"\n" not in data:
                    chunk = connection.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                response = json.dumps({"ok": True, "result": {"name": "demo"}}).encode("utf-8") + b"\n"
                connection.sendall(response)
        finally:
            server.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, thread


def test_doctor_verify_fake_bridge(project: Path, home: Path) -> None:
    port, thread = _start_fake_bridge()
    try:
        bridge = {
            "host": "127.0.0.1",
            "port": port,
            "token": "test-token",
            "project_root": str(project.resolve()),
        }
        (project / "agent-bridge.json").write_text(json.dumps(bridge), encoding="utf-8")
        report = harness.doctor(project, verify=True)
        checks = {item["name"]: item for item in report["checks"]}
        assert checks["bridge"]["ok"] is True
    finally:
        thread.join(timeout=10)


def test_doctor_strict_returns_zero_when_bridge_unbound(
    project: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    # Configure the only client we check so no configuration check fails and
    # the unbound bridge is the only failing (readiness) check.
    harness.install("claude-code", project)
    assert main(["doctor", "--strict", "--client", "claude-code", "--project", str(project)]) == 0
    payload = json.loads(capsys.readouterr().out)
    checks = {item["name"]: item for item in payload["checks"]}
    assert checks["bridge"]["ok"] is False
    assert checks["bridge"]["readiness"] is True


def test_doctor_verify_strict_still_reports_bridge(
    project: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    harness.install("claude-code", project)
    with _bound_not_listening() as port:
        bridge = {
            "host": "127.0.0.1",
            "port": port,
            "token": "test-token",
            "project_root": str(project.resolve()),
        }
        (project / "agent-bridge.json").write_text(json.dumps(bridge), encoding="utf-8")
        rc = main(["doctor", "--verify", "--strict", "--client", "claude-code", "--project", str(project)])
    out = capsys.readouterr().out
    payload = json.loads(out[out.find("{") :])
    checks = {item["name"]: item for item in payload["checks"]}
    assert "bridge" in checks
    assert checks["bridge"]["readiness"] is True
    assert checks["bridge"]["ok"] is False
    assert "bridge_unavailable" in checks["bridge"]["detail"]
    assert rc == 0


def _write_client_config(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": {"paleoast": {"command": "paleoast-agent-mcp"}}}), encoding="utf-8")
    return path


def test_workbuddy_config_path_prefers_codebuddy(home: Path, project: Path) -> None:
    codebuddy = _write_client_config(home / ".codebuddy" / "mcp.json")
    _write_client_config(home / ".workbuddy" / "mcp.json")
    assert harness.config_path("workbuddy", project_root=project) == codebuddy


def test_workbuddy_config_path_falls_back_to_workbuddy(home: Path) -> None:
    workbuddy = _write_client_config(home / ".workbuddy" / "mcp.json")
    assert not (home / ".codebuddy").exists()
    assert harness.config_path("workbuddy") == workbuddy


def test_workbuddy_install_writes_the_detected_path(home: Path, project: Path) -> None:
    target = _write_client_config(home / ".workbuddy" / "mcp.json")
    result = harness.install("workbuddy", project)
    assert result["path"] == str(target)
    assert "paleoast" in json.loads(target.read_text(encoding="utf-8"))["mcpServers"]


def test_doctor_reports_both_workbuddy_paths(home: Path, project: Path) -> None:
    codebuddy = _write_client_config(home / ".codebuddy" / "mcp.json")
    workbuddy = _write_client_config(home / ".workbuddy" / "mcp.json")
    report = harness.doctor(project, clients=("workbuddy",))
    check = {item["name"]: item for item in report["checks"]}["client:workbuddy"]
    assert check["ok"] is True
    assert str(codebuddy) in check["detail"]
    assert str(workbuddy) in check["detail"]


def test_config_path_override_beats_detection(home: Path, project: Path, tmp_path: Path) -> None:
    custom = tmp_path / "custom" / "mcp.json"
    result = harness.install("workbuddy", project, config_path_override=custom)
    assert result["path"] == str(custom)
    assert custom.is_file()
    assert not (home / ".codebuddy" / "mcp.json").exists()


def test_doctor_config_path_override(home: Path, project: Path) -> None:
    custom = _write_client_config(home / "custom-mcp.json")
    report = harness.doctor(project, clients=("claude-code",), config_path_override=custom)
    check = {item["name"]: item for item in report["checks"]}["client:claude-code"]
    assert check["ok"] is True
    assert str(custom) in check["detail"]


def test_cli_setup_config_path_override(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    custom = home / "custom" / "config.json"
    assert main(["setup", "--project", str(project), "--client", "workbuddy", "--config-path", str(custom)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["path"] == str(custom)
    assert custom.is_file()


def test_cli_doctor_config_path_override(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    custom = _write_client_config(home / "custom.json")
    rc = main(["doctor", "--project", str(project), "--client", "claude-code", "--config-path", str(custom)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    checks = {item["name"]: item for item in payload["checks"]}
    assert checks["client:claude-code"]["ok"] is True
    assert str(custom) in checks["client:claude-code"]["detail"]


def test_config_paths_new_clients(home: Path, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness.platform, "system", lambda: "Linux")
    assert harness.config_path("cursor", project_root=project) == home / ".cursor" / "mcp.json"
    assert harness.config_path("cursor", scope="project", project_root=project) == project / ".cursor" / "mcp.json"
    assert harness.config_path("vscode", project_root=project) == home / ".config" / "Code" / "User" / "mcp.json"
    assert harness.config_path("vscode", scope="project", project_root=project) == project / ".vscode" / "mcp.json"
    assert (
        harness.config_path("claude-desktop", project_root=project)
        == home / ".config" / "Claude" / "claude_desktop_config.json"
    )


def test_vscode_and_claude_desktop_windows_paths(
    home: Path, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    appdata = tmp_path / "AppData" / "Roaming"
    monkeypatch.setenv("APPDATA", str(appdata))
    # The home fixture redirects _appdata into tmp_path; this test asserts the
    # Windows branch of config_path, so point _appdata at its own APPDATA.
    monkeypatch.setattr(harness, "_appdata", lambda: appdata)
    monkeypatch.setattr(harness.platform, "system", lambda: "Windows")
    assert harness.config_path("vscode", project_root=project) == appdata / "Code" / "User" / "mcp.json"
    assert (
        harness.config_path("claude-desktop", project_root=project) == appdata / "Claude" / "claude_desktop_config.json"
    )


def test_vscode_and_claude_desktop_macos_paths(home: Path, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness.platform, "system", lambda: "Darwin")
    assert (
        harness.config_path("vscode", project_root=project)
        == home / "Library" / "Application Support" / "Code" / "User" / "mcp.json"
    )
    assert (
        harness.config_path("claude-desktop", project_root=project)
        == home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    )


def test_claude_desktop_project_scope_raises_invalid_scope(home: Path, project: Path) -> None:
    with pytest.raises(AgentError) as caught:
        harness.config_path("claude-desktop", scope="project", project_root=project)
    assert caught.value.code == "invalid_scope"


@pytest.fixture
def detect_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "detect-home"
    directory.mkdir()
    monkeypatch.setattr(harness, "_home", lambda: directory)
    monkeypatch.setattr(harness.platform, "system", lambda: "Linux")
    monkeypatch.setattr(harness.shutil, "which", lambda _name: None)
    return directory


def test_detect_clients_finds_config_dirs(detect_home: Path) -> None:
    (detect_home / ".claude.json").write_text("{}", encoding="utf-8")
    (detect_home / ".codex").mkdir()
    (detect_home / ".codex" / "config.toml").write_text("", encoding="utf-8")
    (detect_home / ".cursor").mkdir()
    (detect_home / ".vscode").mkdir()
    assert harness.detect_clients() == ["claude-code", "codex", "cursor", "vscode"]


def test_detect_clients_uses_which(detect_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = {"claude", "codex", "cursor", "code"}
    monkeypatch.setattr(harness.shutil, "which", lambda name: f"/usr/bin/{name}" if name in found else None)
    assert harness.detect_clients() == ["claude-code", "codex", "cursor", "vscode"]


def test_detect_clients_empty_when_nothing_present(detect_home: Path) -> None:
    assert harness.detect_clients() == []


def test_detect_clients_workbuddy_dirs_and_claude_desktop(detect_home: Path) -> None:
    (detect_home / ".workbuddy").mkdir()
    (detect_home / ".config" / "Claude").mkdir(parents=True)
    assert harness.detect_clients() == ["claude-desktop", "workbuddy"]


def test_cli_setup_detect_writes_only_detected(
    project: Path, detect_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    (detect_home / ".cursor").mkdir()
    assert main(["setup", "--project", str(project), "--detect"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["client"] == "cursor"
    assert (detect_home / ".cursor" / "mcp.json").is_file()


def test_cli_setup_detect_is_the_default(project: Path, detect_home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    (detect_home / ".cursor").mkdir()
    assert main(["setup", "--project", str(project)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["client"] == "cursor"


def test_cli_setup_all_writes_every_client(
    project: Path, detect_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--all", "--project", str(project)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["client"] for item in payload["results"]] == list(harness.CLIENT_IDS)


def test_cli_setup_falls_back_when_nothing_detected(
    project: Path, detect_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--project", str(project)]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert [item["client"] for item in payload["results"]] == ["claude-code", "codex", "workbuddy", "minimax-code"]
    assert "no_clients_detected" in captured.err


def test_doctor_includes_new_clients(project: Path, detect_home: Path) -> None:
    report = harness.doctor(project)
    names = {item["name"] for item in report["checks"]}
    for client in ("cursor", "vscode", "claude-desktop"):
        assert f"client:{client}" in names


def test_vscode_config_uses_servers_key(project: Path) -> None:
    text = harness.render_config("vscode", project, command=["paleoast-agent-mcp"])
    data = json.loads(text)
    assert "servers" in data
    assert "mcpServers" not in data
    assert data["servers"]["paleoast"]["command"] == "paleoast-agent-mcp"

    printed = json.loads(harness.print_config("vscode", project, command=["paleoast-agent-mcp"]))
    assert "servers" in printed
    assert "mcpServers" not in printed


def test_setup_client_and_all_are_mutually_exclusive(
    project: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from paleoast_agent.cli import main

    for extra in (["--all"], ["--detect"]):
        assert main(["setup", "--project", str(project), "--client", "cursor", *extra]) == 2
        captured = capsys.readouterr()
        assert "invalid_arguments" in captured.err, extra
        assert not (home / ".cursor" / "mcp.json").exists(), extra
        assert not (project / ".cursor" / "mcp.json").exists(), extra

    assert main(["setup", "--project", str(project), "--client", "cursor", "--detect"]) == 2
    assert "invalid_arguments" in capsys.readouterr().err
    assert not (home / ".cursor" / "mcp.json").exists()


def test_setup_project_scope_skips_user_only_clients(
    project: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import paleoast_agent.cli as cli

    monkeypatch.setattr(cli, "detect_clients", lambda: ["claude-desktop", "claude-code"])

    assert cli.main(["setup", "--project", str(project), "--scope", "project"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    items = payload.get("results", [payload])
    assert [item["client"] for item in items] == ["claude-code"]
    assert "scope_skipped" in captured.err
    assert not (home / ".claude.json").exists()
    assert (project / ".mcp.json").is_file()


def test_setup_all_scope_project_writes_only_project_configs(project: Path, home: Path) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--project", str(project), "--all", "--scope", "project"]) == 0
    assert (project / ".mcp.json").is_file()
    assert (project / ".codex" / "config.toml").is_file()
    assert (project / ".cursor" / "mcp.json").is_file()
    assert (project / ".vscode" / "mcp.json").is_file()
    assert not (home / ".claude.json").exists()
    assert not (home / ".codebuddy" / "mcp.json").exists()
    assert not (home / ".minimax" / "mcp.json").exists()


def test_render_vscode_merges_existing_servers_key(project: Path) -> None:
    existing = json.dumps({"servers": {"other": {"command": "other"}}})
    text = harness.render_config("vscode", project, command=["paleoast-agent-mcp"], existing=existing)
    data = json.loads(text)
    assert data["servers"]["other"] == {"command": "other"}
    assert data["servers"]["paleoast"]["command"] == "paleoast-agent-mcp"
    assert "mcpServers" not in data


def test_setup_human_output_is_plain_text(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--project", str(project), "--client", "claude-code", "--scope", "project", "--human"]) == 0
    out = capsys.readouterr().out
    assert "wrote claude-code -> " in out
    assert ".mcp.json" in out
    assert "{" not in out


def test_setup_without_human_still_emits_json(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--project", str(project), "--client", "claude-code"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["client"] == "claude-code"
    assert payload["written"] is True


def test_setup_human_scope_skip_is_plain_text(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    assert main(["setup", "--project", str(project), "--client", "workbuddy", "--scope", "project", "--human"]) == 2
    captured = capsys.readouterr()
    assert "{" not in captured.err
    assert "do not support project scope" in captured.err


def test_human_error_goes_to_stderr(home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    missing = tmp_path / "missing"
    assert main(["setup", "--project", str(missing), "--human"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    # stderr may also carry a no_clients_detected notice before the error, so
    # assert the error line itself rather than the first line.
    assert "error: invalid_project:" in captured.err.splitlines()[-1]


def test_doctor_and_verify_client_human_output(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from paleoast_agent.cli import main

    assert main(["doctor", "--project", str(project), "--human"]) == 0
    doctor_out = capsys.readouterr().out
    assert "healthy:" in doctor_out
    assert "{" not in doctor_out

    assert main(["verify-client", "--client", "claude-code", "--project", str(project), "--human"]) == 0
    verify_out = capsys.readouterr()
    assert verify_out.out.startswith("failed claude-code: client_entry_missing: No paleoast entry")
