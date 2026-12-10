from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import paleoast_agent.bridge_client as bridge_client
import paleoast_agent.cli as cli
import paleoast_agent.mcp as mcp_adapter
from models.data_matrix import DataMatrix
from paleoast_agent.bridge_client import BridgeClient
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService

ERROR_KEYS = {"code", "message", "details", "retryable", "traceback"}


@contextmanager
def serve_chunks(chunks: list[bytes], delay: float = 0.0):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port = listener.getsockname()[1]
    state: dict[str, Any] = {"requests": [], "errors": []}

    def serve() -> None:
        try:
            connection = listener.accept()[0]
            with connection:
                connection.settimeout(5)
                with connection.makefile("rb") as stream:
                    line = stream.readline()
                state["requests"].append(json.loads(line.decode("utf-8")))
                for chunk in chunks:
                    time.sleep(delay)
                    try:
                        connection.sendall(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
        except Exception as exc:
            state["errors"].append(exc)
        finally:
            listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield port, state
    finally:
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert not state["errors"], state["errors"]


def write_connection(root: Path, **overrides: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "host": "127.0.0.1",
        "port": 12345,
        "token": "test-bridge-token",
        "project_root": str(root.resolve()),
    }
    config.update(overrides)
    (root / "agent-bridge.json").write_text(json.dumps(config), encoding="utf-8")


def test_bridge_slow_drip_is_bounded_by_absolute_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_client, "_BRIDGE_TIMEOUT_SECONDS", 0.05, raising=False)
    response = json.dumps({"ok": True, "result": {"status": "pending"}}).encode("utf-8") + b"\n"
    quarter = len(response) // 4
    chunks = [response[index : index + quarter] for index in range(0, len(response), quarter)]

    with serve_chunks(chunks, delay=0.02) as (port, state):
        write_connection(tmp_path, port=port)
        started = time.monotonic()
        with pytest.raises(AgentError) as caught:
            BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})
        elapsed = time.monotonic() - started

    assert caught.value.code == "bridge_unavailable"
    assert elapsed < 1.0
    assert len(state["requests"]) == 1


def test_bridge_rejects_response_line_over_maximum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_client, "_MAX_RESPONSE_LINE_BYTES", 64, raising=False)
    response = json.dumps({"ok": True, "result": {"padding": "x" * 128}}).encode("utf-8") + b"\n"

    with serve_chunks([response]) as (port, state):
        write_connection(tmp_path, port=port)
        with pytest.raises(AgentError) as caught:
            BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})

    assert caught.value.code == "bridge_error"
    assert "maximum" in caught.value.message.lower()
    assert len(state["requests"]) == 1


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    return root


def make_working_project(tmp_path: Path) -> Path:
    snapshots = SnapshotService(ProjectStore(make_project(tmp_path)))
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def assert_typed_error(capsys: pytest.CaptureFixture[str], code: str) -> dict[str, Any]:
    streams = capsys.readouterr()
    assert streams.out == ""
    payload = json.loads(streams.err)
    assert set(payload) == ERROR_KEYS
    assert payload["code"] == code
    return payload


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (
            ["snapshot", "work", "--root", "{root}", "--base", "missing", "--id", "agent_002"],
            "snapshot_not_found",
        ),
        (["patch", "preview", "--root", "{root}", "--id", "missing"], "patch_not_found"),
        (
            [
                "patch",
                "create",
                "--root",
                "{root}",
                "--base",
                "missing",
                "--work",
                "agent_001",
                "--id",
                "patch_001",
            ],
            "snapshot_not_found",
        ),
    ],
)
def test_cli_not_found_inputs_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], code: str
) -> None:
    root = make_project(tmp_path)
    command = [part.format(root=root) for part in argv]

    assert cli.main(command) == 2
    assert_typed_error(capsys, code)


def test_cli_unknown_approval_is_an_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    root = make_project(tmp_path)

    class MissingApprovalBridge:
        def __init__(self, project_root: Path) -> None:
            pass

        def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            raise AgentError("approval_not_found", "Unknown approval")

    monkeypatch.setattr(cli, "BridgeClient", MissingApprovalBridge)

    assert cli.main(["approval", "status", "--root", str(root), "--id", "missing"]) == 2
    assert_typed_error(capsys, "approval_not_found")


def test_cli_missing_workflow_recipe_is_typed_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = make_working_project(tmp_path)

    exit_code = cli.main(
        [
            "workflow",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--recipe",
            "workflows/missing.json",
        ]
    )

    assert exit_code == 2
    assert_typed_error(capsys, "invalid_workflow")


def test_cli_workflow_recipe_io_error_is_not_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    work = make_working_project(tmp_path)
    recipe = work / "workflows" / "recipe.json"
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text('{"steps": []}', encoding="utf-8")
    original_read_text = Path.read_text

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == recipe:
            raise PermissionError("blocked for test")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)

    exit_code = cli.main(
        [
            "workflow",
            "run",
            "--root",
            str(work.parent.parent),
            "--work",
            "agent_001",
            "--recipe",
            "workflows/recipe.json",
        ]
    )

    assert exit_code == 1
    assert_typed_error(capsys, "workflow_io_error")


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    return make_project(tmp_path)


@pytest.fixture
def server(project_root: Path):
    pytest.importorskip("mcp.server.fastmcp", reason="optional MCP SDK is not installed")
    instance = mcp_adapter.build_server(project_root)
    try:
        yield instance
    finally:
        instance._paleoast_jobs.close()


def make_working_snapshot(project_root: Path) -> Path:
    snapshots = SnapshotService(ProjectStore(project_root))
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def read_resource_error(server: Any, uri: str) -> dict[str, Any]:
    with pytest.raises(Exception) as caught:
        list(asyncio.run(server.read_resource(uri)))
    message = str(caught.value)
    start = message.find("{")
    assert start >= 0, message
    payload = json.JSONDecoder().raw_decode(message[start:])[0]
    assert set(payload) == ERROR_KEYS
    return payload


def test_snapshot_artifact_resource_missing_file_is_typed(server: Any, project_root: Path) -> None:
    make_working_snapshot(project_root)

    payload = read_resource_error(server, "paleoast://snapshot/agent_001/artifact/results%2Fmissing.json")

    assert payload["code"] == "artifact_not_found"


def test_snapshot_artifact_resource_oserror_is_typed(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = make_working_snapshot(project_root)
    (work / "results" / "blocked.bin").write_bytes(b"blocked")
    original_open = os.open

    def open_blocked(path: str | bytes | os.PathLike, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == "blocked.bin":
            raise PermissionError("blocked for test")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(mcp_adapter.os, "open", open_blocked)

    payload = read_resource_error(server, "paleoast://snapshot/agent_001/artifact/results%2Fblocked.bin")

    assert payload["code"] == "resource_io_error"
