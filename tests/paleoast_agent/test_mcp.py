from __future__ import annotations

import asyncio
import builtins
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import textwrap
import time
import tomllib
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

import paleoast_agent.mcp as mcp_adapter
from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.errors import AgentError
from paleoast_agent.jsoncodec import dumps_canonical
from paleoast_agent.matrix_codec import encode_matrix
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.job_worker_fixture import sleep_worker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_TOOLS = {
    "project_inspect",
    "project_create",
    "project_validate",
    "data_summary",
    "catalog_list",
    "catalog_describe",
    "snapshot_create",
    "snapshot_work",
    "analysis_run",
    "workflow_run",
    "job_status",
    "job_cancel",
    "job_list",
    "run_list",
    "artifact_link",
    "artifact_read",
    "result_link",
    "result_read",
    "patch_create",
    "patch_preview",
    "patch_request_apply",
    "patch_request_rollback",
    "approval_status",
    "analysis_run_wait",
    "client_roots",
    "plan_analysis",
    "project_create_guided",
}
EXPECTED_RESOURCES = {
    "paleoast://project/summary",
    "paleoast://project/schema",
    "paleoast://project/data",
    "paleoast://project/runs",
}
EXPECTED_TEMPLATES = {
    "paleoast://projects/{project_id}/project/summary",
    "paleoast://projects/{project_id}/project/schema",
    "paleoast://projects/{project_id}/project/data",
    "paleoast://projects/{project_id}/project/runs",
    "paleoast://projects/{project_id}/snapshot/{snapshot_id}/results",
    "paleoast://projects/{project_id}/snapshot/{snapshot_id}/result/{run_id}",
    "paleoast://projects/{project_id}/snapshot/{snapshot_id}/artifact/{artifact_path}",
    "paleoast://snapshot/{snapshot_id}/results",
    "paleoast://snapshot/{snapshot_id}/result/{run_id}",
    "paleoast://snapshot/{snapshot_id}/artifact/{artifact_path}",
}
CORE_TOOLS = {
    "project_inspect",
    "project_validate",
    "data_summary",
    "catalog_list",
    "catalog_describe",
    "project_list",
}
ANALYSIS_TOOLS = CORE_TOOLS | {
    "snapshot_create",
    "snapshot_work",
    "analysis_run",
    "workflow_run",
    "job_status",
    "job_cancel",
    "job_list",
    "run_list",
    "result_read",
    "artifact_read",
    "analysis_run_wait",
}
ANALYSIS_MUTATING_TOOLS = ANALYSIS_TOOLS - {
    "project_inspect",
    "project_validate",
    "data_summary",
    "catalog_list",
    "catalog_describe",
    "project_list",
    "job_status",
    "job_list",
    "run_list",
    "result_read",
    "artifact_read",
    "analysis_run_wait",
}


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    return root


@pytest.fixture
def sdk_available() -> None:
    try:
        import mcp.server.fastmcp  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "MCP SDK is required for Agent tests; install the 'agent' extra "
            f"(paleoast[agent]) before running this file: {exc}"
        ) from exc


def test_sdk_available_fails_instead_of_skipping(monkeypatch) -> None:
    original_import = builtins.__import__

    def import_without_mcp(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mcp.server.fastmcp":
            raise ImportError("blocked MCP SDK")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_mcp)
    with pytest.raises(RuntimeError, match="MCP SDK is required") as caught:
        sdk_available.__wrapped__()
    assert isinstance(caught.value.__cause__, ImportError)


@pytest.fixture
def server(project_root: Path, sdk_available: None):
    instance = mcp_adapter.build_server(project_root)
    try:
        yield instance
    finally:
        instance._paleoast_jobs.close()


def make_working_snapshot(project_root: Path) -> Path:
    snapshots = SnapshotService(ProjectStore(project_root))
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def write_run(snapshot: Path, run_id: str = "run_001") -> dict[str, Any]:
    record = {
        "run_id": run_id,
        "analysis": "pca",
        "status": "succeeded",
        "summary": "PCA complete",
        "data": {"scores": [[1.0, 2.0]]},
        "warnings": [],
        "error": None,
    }
    path = snapshot / "results" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_canonical(record), encoding="utf-8")
    return record


def call_tool(server: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    from mcp.server.fastmcp.exceptions import ToolError

    try:
        result = asyncio.run(server.call_tool(name, arguments or {}))
    except ToolError as exc:
        return {"error": error_envelope(str(exc))}
    if isinstance(result, tuple):
        content, structured = result
        if structured is not None:
            return structured["result"] if set(structured) == {"result"} else structured
        result = content
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        texts = [json.loads(item.text) for item in result if hasattr(item, "text")]
        return texts[0] if len(texts) == 1 else texts
    return result


def call_tool_blocks(server: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Call a tool and return its raw MCP content blocks, or an error envelope."""
    from mcp.server.fastmcp.exceptions import ToolError

    try:
        result = asyncio.run(server.call_tool(name, arguments or {}))
    except ToolError as exc:
        return {"error": error_envelope(str(exc))}
    blocks = result[0] if isinstance(result, tuple) else result
    return list(blocks) if isinstance(blocks, (list, tuple)) else blocks


def make_profile_server(project_root: Path, profile: str, *, read_only: bool = False) -> Any:
    """Build a server exposing one tool profile with project_list available."""

    def resolver(_project_id: str | None = None) -> Path:
        return project_root

    def lister() -> dict[str, Any]:
        return {"projects": []}

    return mcp_adapter.build_server(
        project_root,
        profile=profile,
        read_only=read_only,
        project_resolver=resolver,
        project_lister=lister,
    )


def tool_names(server: Any) -> set[str]:
    return {tool.name for tool in asyncio.run(server.list_tools())}


def read_resource(server: Any, uri: str) -> bytes:
    contents = list(asyncio.run(server.read_resource(uri)))
    assert len(contents) == 1
    content = contents[0].content
    return content.encode("utf-8") if isinstance(content, str) else content


def read_json_resource(server: Any, uri: str) -> Any:
    return json.loads(read_resource(server, uri))


def root_error(exc: BaseException) -> BaseException:
    current = exc
    while current.__context__ is not None:
        current = current.__context__
    return current


def error_envelope(message: str) -> dict[str, Any]:
    start = message.find("{")
    assert start >= 0, message
    payload = json.JSONDecoder().raw_decode(message[start:])[0]
    assert isinstance(payload, dict)
    return payload


@asynccontextmanager
async def wire_session(project_root: Path) -> AsyncIterator[Any]:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "paleoast_agent.mcp", "--project", str(project_root)],
        cwd=PROJECT_ROOT,
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    async with (
        stdio_client(parameters) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        yield session


def wait_for_job(server: Any, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = server._paleoast_jobs.status(job_id)
        if status["status"] in {"succeeded", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    raise AssertionError(f"Job did not finish: {server._paleoast_jobs.status(job_id)}")


def assert_compact_status(status: dict[str, Any]) -> None:
    record = status.get("record")
    if isinstance(record, dict):
        assert "data" not in record
    for item in status.get("records") or []:
        assert "data" not in item


def test_mcp_discovers_exact_tools_and_resources(server: Any) -> None:
    tools = asyncio.run(server.list_tools())
    resources = asyncio.run(server.list_resources())
    templates = asyncio.run(server.list_resource_templates())

    assert {tool.name for tool in tools} == EXPECTED_TOOLS
    assert {str(resource.uri) for resource in resources} == EXPECTED_RESOURCES
    assert {template.uriTemplate for template in templates} == EXPECTED_TEMPLATES
    assert "local stdio is not a sandbox" in server.instructions


def test_project_tools_return_only_summaries_and_audit_without_raw_data(server: Any, project_root: Path) -> None:
    inspected = call_tool(server, "project_inspect")
    summary = call_tool(server, "data_summary")
    catalog = call_tool(server, "catalog_list")

    assert inspected["name"] == "demo"
    assert inspected["shape"] == [3, 2]
    assert summary["metadata_keys"] == []
    assert summary["specimen_metadata_count"] == 0
    assert summary["column_metadata_count"] == 2
    assert "data" not in inspected
    assert "data" not in summary
    assert "pca" in {entry["name"] for entry in catalog}
    audit = json.loads((project_root / "audit.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert audit["tool"] == "project_inspect"
    assert audit["actor"] == "agent"
    assert audit["detail_keys"] == ["args_sha256"]


def test_data_summary_counts_only_nonempty_specimen_metadata(server: Any, project_root: Path) -> None:
    matrix = DataMatrix(
        [[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]],
        col_labels=["x", "y"],
        specimen_metadata=[{"taxon": "A"}, {}, {"taxon": "C"}],
    )
    ProjectStore.write_json(project_root / "data" / "matrix.json", encode_matrix(matrix))

    summary = call_tool(server, "data_summary")

    assert summary["specimen_metadata_count"] == 2


def test_snapshot_tools_create_base_and_working_copy(server: Any, project_root: Path) -> None:
    created = call_tool(server, "snapshot_create", {"snapshot_id": "base_001"})
    worked = call_tool(server, "snapshot_work", {"base_snapshot_id": "base_001", "working_snapshot_id": "agent_001"})

    assert created["snapshot_id"] == "base_001"
    assert worked["working_snapshot_id"] == "agent_001"
    assert (project_root / "snapshots" / "agent_001" / "project.json").is_file()


def test_analysis_and_workflow_return_job_ids_and_compact_terminal_status(server: Any, project_root: Path) -> None:
    make_working_snapshot(project_root)

    analysis_submission = call_tool(
        server,
        "analysis_run",
        {"working_snapshot_id": "agent_001", "analysis": "pca", "params": {"n_components": 1}, "seed": 7},
    )
    assert set(analysis_submission) == {"job_id"}
    analysis_status = wait_for_job(server, analysis_submission["job_id"])
    assert analysis_status["status"] == "succeeded"
    analysis_projection = call_tool(server, "job_status", {"job_id": analysis_submission["job_id"]})
    assert_compact_status(analysis_projection)
    assert analysis_projection["record"]["run_id"]
    result = call_tool(
        server,
        "result_read",
        {"working_snapshot_id": "agent_001", "run_id": analysis_projection["record"]["run_id"]},
    )
    assert result["status"] == "succeeded"
    assert "data" not in result

    workflow_submission = call_tool(
        server,
        "workflow_run",
        {
            "working_snapshot_id": "agent_001",
            "steps": [{"analysis": "pca", "params": {"n_components": 1}}],
            "seed": 8,
        },
    )
    assert set(workflow_submission) == {"job_id"}
    workflow_status = wait_for_job(server, workflow_submission["job_id"])
    assert workflow_status["status"] == "succeeded"
    workflow_projection = call_tool(server, "job_status", {"job_id": workflow_submission["job_id"]})
    assert_compact_status(workflow_projection)
    assert len(workflow_projection["records"]) == 1


def test_result_read_accepts_real_generated_run_id(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = make_working_snapshot(project_root)
    monkeypatch.setattr("paleoast_agent.analysis.utc_now", lambda: "2026-12-07T01:02:03.123456+00:00")
    record = AnalysisService().run(work, "pca", {"n_components": 1}, seed=7)
    assert "." in record.run_id

    result = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": record.run_id})

    assert result["run_id"] == record.run_id
    assert result["status"] == "succeeded"
    assert "data" not in result


@pytest.mark.parametrize(
    "run_id",
    ["../escape", "a/b", "a\\b", "C:escape", "/absolute", "bad\x00id", "..", "a" * 129],
)
def test_result_read_rejects_unsafe_run_ids(server: Any, project_root: Path, run_id: str) -> None:
    make_working_snapshot(project_root)

    payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": run_id})

    assert payload["error"]["code"] == "invalid_identifier"


def test_job_cancel_cancels_running_work_and_uses_compact_projection(server: Any) -> None:
    job_id = server._paleoast_jobs.submit_callable(sleep_worker, 30)
    deadline = time.monotonic() + 10.0
    while server._paleoast_jobs.status(job_id)["status"] != "running" and time.monotonic() < deadline:
        time.sleep(0.02)

    cancelled = call_tool(server, "job_cancel", {"job_id": job_id})
    assert_compact_status(cancelled)
    terminal = wait_for_job(server, job_id)
    assert terminal["status"] == "cancelled"
    repeated = call_tool(server, "job_cancel", {"job_id": job_id})
    status = call_tool(server, "job_status", {"job_id": job_id})
    assert repeated == status
    assert_compact_status(repeated)


def test_artifact_tool_and_resource_handle_encoded_nested_paths(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    artifact = work / "results" / "nested" / "run_001.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"status":"succeeded"}', encoding="utf-8")
    relative = "results/nested/run_001.json"
    encoded = quote(relative, safe="")

    descriptor = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": relative})
    assert descriptor == {
        "path": relative,
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "resource": f"paleoast://snapshot/agent_001/artifact/{encoded}",
    }
    assert read_resource(server, descriptor["resource"]) == artifact.read_bytes()


def test_artifact_paths_cannot_escape_snapshot(server: Any, project_root: Path) -> None:
    make_working_snapshot(project_root)

    tool_payload = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": "../outside.txt"})
    assert tool_payload["error"]["code"] == "path_escape"

    with pytest.raises(Exception) as resource_error:
        read_resource(server, "paleoast://snapshot/agent_001/artifact/..%2Foutside.txt")
    assert error_envelope(str(resource_error.value))["code"] == "path_escape"


def test_tool_agent_errors_are_structured_and_audited(server: Any, project_root: Path) -> None:
    payload = call_tool(server, "artifact_read", {"working_snapshot_id": "missing", "path": "results/run.json"})

    assert set(payload) == {"error"}
    assert set(payload["error"]) == {"code", "message", "details", "retryable", "traceback"}
    assert payload["error"]["code"] == "snapshot_not_found"
    audit = json.loads((project_root / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert audit["tool"] == "artifact_read"
    assert audit["actor"] == "agent"
    assert audit["status"] == "failed"


def test_project_create_tool_initializes_empty_root_when_allowed(tmp_path: Path, sdk_available: None):
    root = tmp_path / "headless-mcp"
    root.mkdir()
    instance = mcp_adapter.build_server(root, allow_create=True)
    try:
        created = call_tool(
            instance,
            "project_create",
            {"name": "headless-mcp", "matrix": encode_matrix(DataMatrix([[1.0, 2.0]], col_labels=["x", "y"]))},
        )
        assert created["name"] == "headless-mcp"
        assert created["shape"] == [1, 2]
        assert call_tool(instance, "project_inspect")["name"] == "headless-mcp"
    finally:
        instance._paleoast_jobs.close()


def test_project_create_tool_rejects_when_not_allowed(server: Any):
    payload = call_tool(
        server,
        "project_create",
        {"name": "blocked", "matrix": encode_matrix(DataMatrix([[1.0]], col_labels=["x"]))},
    )

    assert payload["error"]["code"] == "project_creation_disabled"


def test_project_validate_tool_returns_hash(server: Any):
    payload = call_tool(server, "project_validate")

    assert payload["valid"] is True
    assert len(payload["hash"]) == 64


def test_tool_metadata_is_self_describing(server: Any):
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

    assert tools["analysis_run"].description
    assert tools["analysis_run"].annotations is not None
    assert tools["project_inspect"].annotations.readOnlyHint is True
    assert tools["patch_request_apply"].annotations.destructiveHint is True


def test_job_list_tool_uses_persisted_store(server: Any, project_root: Path) -> None:
    from paleoast_agent.job_store import JobStore

    JobStore(project_root).create("job-1", {"status": "succeeded", "created_at": 1.0, "result": {"value": 1}})

    payload = call_tool(server, "job_list", {"limit": 1, "offset": 0})

    assert payload["total"] == 1
    assert payload["items"][0]["job_id"] == "job-1"


def test_run_list_tool_paginates(server: Any, project_root: Path) -> None:
    for index in range(3):
        write_run(project_root, f"run_{index}")

    payload = call_tool(server, "run_list", {"limit": 2, "offset": 0})

    assert payload["total"] == 3
    assert len(payload["items"]) == 2
    assert payload["next_offset"] == 2


def test_run_list_reports_non_object_record_without_failing_output_validation(server: Any, project_root: Path) -> None:
    (project_root / "results" / "broken.json").write_text("[]", encoding="utf-8")

    payload = call_tool(server, "run_list")

    item = next(item for item in payload["items"] if item["run_id"] == "broken")
    assert item["status"] == "invalid"
    assert item["error"]["code"] == "invalid_run_record"


def test_run_list_checks_result_paths_against_project_root(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_run(project_root)
    checked: list[tuple[Path, Path]] = []
    original = mcp_adapter.checked_project_path

    def record_checked_path(root: Path, relative: str | Path) -> Path:
        checked.append((Path(root), Path(relative)))
        return original(root, relative)

    monkeypatch.setattr(mcp_adapter, "checked_project_path", record_checked_path)

    payload = call_tool(server, "run_list")

    assert payload["items"][0]["run_id"] == "run_001"
    assert (project_root.resolve(), Path("results") / "run_001.json") in checked


@pytest.mark.parametrize("outside_project", [True, False], ids=["outside", "inside"])
def test_run_list_rejects_symlinked_results(
    server: Any,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outside_project: bool,
) -> None:
    write_run(project_root, "run_target")
    if outside_project:
        target = tmp_path / "outside.json"
        target.write_text(dumps_canonical({"run_id": "outside", "summary": "outside-secret"}), encoding="utf-8")
    else:
        target = project_root / "results" / "run_target.json"
    link = project_root / "results" / "run_link.json"
    try:
        link.symlink_to(target)
    except OSError:
        original = mcp_adapter.checked_project_path

        def reject_link(root: Path, relative: str | Path) -> Path:
            if Path(relative).name == link.name:
                raise AgentError("path_escape", "Run result must not be a symbolic link")
            return original(root, relative)

        monkeypatch.setattr(mcp_adapter, "checked_project_path", reject_link)

    payload = call_tool(server, "run_list")

    assert payload["error"]["code"] == "path_escape"
    assert "outside-secret" not in json.dumps(payload)


def test_run_list_reports_result_read_oserror_as_structured_error(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_run(project_root)
    result_path = project_root / "results" / "run_001.json"
    original = mcp_adapter._read_checked_text

    def fail_result_read(path: Path, *, budget: Any = None) -> str:
        if path == result_path:
            raise OSError("simulated read failure")
        return original(path, budget=budget)

    monkeypatch.setattr(mcp_adapter, "_read_checked_text", fail_result_read)

    payload = call_tool(server, "run_list")

    assert payload["error"]["code"] == "invalid_run_record"


def test_wire_run_list_invalid_utf8_is_structured(project_root: Path, sdk_available: None) -> None:
    result_path = project_root / "results" / "run_001.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_bytes(b"\xff\xfe")

    async def scenario() -> None:
        async with wire_session(project_root) as session:
            result = await session.call_tool("run_list", {})

            assert result.isError is True
            assert result.structuredContent is None
            text_payloads = [{"error": error_envelope(item.text)} for item in result.content if hasattr(item, "text")]
            assert text_payloads[0]["error"]["code"] == "invalid_run_record"

    asyncio.run(scenario())


def test_run_resources_reject_unbounded_lists(server: Any, project_root: Path) -> None:
    from mcp.server.fastmcp.exceptions import ResourceError

    for index in range(101):
        write_run(project_root, f"run_{index}")

    with pytest.raises(ResourceError) as caught:
        read_resource(server, "paleoast://project/runs")

    assert error_envelope(str(caught.value))["code"] == "resource_too_large"


def test_http_transport_requires_token_for_non_loopback(project_root: Path, capsys) -> None:
    exit_code = mcp_adapter.main(
        [
            "--project",
            str(project_root),
            "--transport",
            "streamable-http",
            "--host",
            "0.0.0.0",
            "--port",
            "8765",
            "--allowed-host",
            "example.test:*",
        ]
    )

    assert exit_code == 2
    assert "require a token" in capsys.readouterr().err


def test_http_transport_passes_auth_config_to_server(project_root: Path, monkeypatch) -> None:
    captured = {}

    class FakeServer:
        _paleoast_jobs = type("Jobs", (), {"close": lambda self: None})()

        def run(self, transport):
            captured["transport"] = transport

    def fake_build_server(root, *, allow_create=False, http_config=None, read_only=False, **kwargs):
        captured["allow_create"] = allow_create
        captured["http_config"] = http_config
        captured["read_only"] = read_only
        return FakeServer()

    monkeypatch.setattr(mcp_adapter, "build_server", fake_build_server)

    exit_code = mcp_adapter.main(
        [
            "--project",
            str(project_root),
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--auth-token",
            "test-token",
            "--public-url",
            "https://paleoast.example/mcp",
        ]
    )

    assert exit_code == 0
    assert captured["transport"] == "streamable-http"
    assert captured["http_config"].token == "test-token"
    assert captured["http_config"].public_url == "https://paleoast.example/mcp"
    assert captured["http_config"].allowed_hosts


@contextmanager
def running_http_server(
    project_root: Path,
    transport: str,
    *,
    host: str = "127.0.0.1",
    extra_args: tuple[str, ...] = (),
) -> Iterator[tuple[int, subprocess.Popen[str]]]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "paleoast_agent.mcp",
            "--project",
            str(project_root),
            "--transport",
            transport,
            "--host",
            host,
            "--port",
            str(port),
            *extra_args,
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", ""), "PALEOAST_MCP_TOKEN": "wire-token"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if process.poll() is not None or time.monotonic() >= deadline:
                    process.terminate()
                    stdout, stderr = process.communicate(timeout=10)
                    raise AssertionError(f"MCP HTTP server did not start: {stdout}\n{stderr}")
                time.sleep(0.05)
        yield port, process
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def test_streamable_http_wire_requires_and_accepts_bearer_token(project_root: Path) -> None:
    import httpx
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    with running_http_server(project_root, "streamable-http") as (port, _):

        async def scenario() -> None:
            async with httpx.AsyncClient(trust_env=False) as unauthorized_client:
                response = await unauthorized_client.get(f"http://127.0.0.1:{port}/mcp")
                assert response.status_code == 401
                auth_headers = {"Authorization": "Bearer wire-token"}
                bad_host = await unauthorized_client.get(
                    f"http://127.0.0.1:{port}/mcp", headers={**auth_headers, "Host": "evil.test"}
                )
                assert bad_host.status_code == 421
                bad_origin = await unauthorized_client.get(
                    f"http://127.0.0.1:{port}/mcp", headers={**auth_headers, "Origin": "http://evil.test"}
                )
                assert bad_origin.status_code == 403

            async with (
                httpx.AsyncClient(headers={"Authorization": "Bearer wire-token"}, trust_env=False) as http_client,
                streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=http_client) as (
                    read_stream,
                    write_stream,
                    _,
                ),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                tools = await session.list_tools()
                assert "project_inspect" in {tool.name for tool in tools.tools}

        asyncio.run(scenario())


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_streamable_http_accepts_bare_loopback_host_and_origin(project_root: Path, host: str) -> None:
    import httpx

    with running_http_server(project_root, "streamable-http") as (port, _):

        async def scenario() -> None:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.get(
                    f"http://127.0.0.1:{port}/mcp",
                    headers={
                        "Authorization": "Bearer wire-token",
                        "Host": host,
                        "Origin": f"http://{host}",
                    },
                )
                assert response.status_code == 406

        asyncio.run(scenario())


def test_streamable_http_wildcard_without_public_url_omits_resource_metadata(project_root: Path) -> None:
    import httpx

    with running_http_server(
        project_root,
        "streamable-http",
        host="0.0.0.0",
        extra_args=("--allowed-host", "127.0.0.1:*"),
    ) as (port, _):

        async def scenario() -> None:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.get(f"http://127.0.0.1:{port}/mcp")
                assert response.status_code == 401
                assert "resource_metadata" not in response.headers.get("www-authenticate", "")
                metadata = await client.get(f"http://127.0.0.1:{port}/.well-known/oauth-protected-resource")
                assert metadata.status_code == 404

        asyncio.run(scenario())


def test_streamable_http_wildcard_public_url_drives_resource_metadata(project_root: Path) -> None:
    import httpx

    public_url = "https://paleoast.example/mcp"
    with running_http_server(
        project_root,
        "streamable-http",
        host="0.0.0.0",
        extra_args=("--allowed-host", "127.0.0.1:*", "--public-url", public_url),
    ) as (port, _):

        async def scenario() -> None:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.get(f"http://127.0.0.1:{port}/mcp")
                assert response.status_code == 401
                metadata_url = "https://paleoast.example/.well-known/oauth-protected-resource/mcp"
                assert f'resource_metadata="{metadata_url}"' in response.headers["www-authenticate"]
                metadata = await client.get(f"http://127.0.0.1:{port}/.well-known/oauth-protected-resource/mcp")
                assert metadata.status_code == 200
                assert metadata.json()["resource"] == public_url
                assert metadata.json()["authorization_servers"] == [public_url]

        asyncio.run(scenario())


def test_sse_wire_requires_and_accepts_bearer_token(project_root: Path) -> None:
    import httpx
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client

    with running_http_server(project_root, "sse") as (port, _):

        async def scenario() -> None:
            async with httpx.AsyncClient(trust_env=False) as unauthorized_client:
                response = await unauthorized_client.get(f"http://127.0.0.1:{port}/sse")
                assert response.status_code == 401

            async with (
                sse_client(
                    f"http://127.0.0.1:{port}/sse",
                    headers={"Authorization": "Bearer wire-token"},
                    timeout=5,
                    sse_read_timeout=10,
                ) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                tools = await session.list_tools()
                assert "project_inspect" in {tool.name for tool in tools.tools}

        asyncio.run(scenario())


def test_tool_unexpected_errors_are_not_swallowed(server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_summary(project_store: ProjectStore) -> dict[str, Any]:
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(ProjectStore, "summary", fail_summary)

    with pytest.raises(Exception) as caught:
        call_tool(server, "project_inspect")

    assert isinstance(root_error(caught.value), RuntimeError)
    assert str(root_error(caught.value)) == "unexpected failure"


def test_project_resources_expose_summary_schema_data_and_runs(server: Any, project_root: Path) -> None:
    record = {"run_id": "gui_alpha", "analysis": "pca", "status": "succeeded", "data": [1, 2]}
    ProjectStore.write_json(project_root / "results" / "gui_alpha.json", record)

    summary = read_json_resource(server, "paleoast://project/summary")
    schema = read_json_resource(server, "paleoast://project/schema")
    data = read_json_resource(server, "paleoast://project/data")
    runs = read_json_resource(server, "paleoast://project/runs")

    assert summary["name"] == "demo"
    assert schema["row_labels"] == ["Sample_1", "Sample_2", "Sample_3"]
    assert schema["col_labels"] == ["x", "y"]
    assert "data" not in schema
    assert data["data"] == [[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]
    assert runs == [record]


def test_project_data_resource_uses_current_state_matrix_path(server: Any, project_root: Path) -> None:
    original = (project_root / "data" / "matrix.json").read_bytes()
    custom_payload = encode_matrix(DataMatrix([[9.0, 8.0]], col_labels=["x", "y"]))
    custom_path = project_root / "data" / "custom matrix.json"
    custom_path.write_text(dumps_canonical(custom_payload), encoding="utf-8")
    manifest_path = project_root / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["current_state"]["matrix"] = "data/custom matrix.json"
    manifest_path.write_text(dumps_canonical(manifest), encoding="utf-8")

    data = read_json_resource(server, "paleoast://project/data")

    assert data["data"] == [[9.0, 8.0]]
    assert (project_root / "data" / "matrix.json").read_bytes() == original


def test_snapshot_resources_return_summaries_and_full_result_on_demand(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    record = write_run(work)

    summaries = read_json_resource(server, "paleoast://snapshot/agent_001/results")
    full_result = read_json_resource(server, "paleoast://snapshot/agent_001/result/run_001")

    assert summaries == [{key: value for key, value in record.items() if key != "data"}]
    assert full_result == record


@pytest.mark.parametrize(
    "uri",
    [
        "paleoast://snapshot/missing/results",
        "paleoast://snapshot/missing/result/run_001",
        "paleoast://snapshot/missing/artifact/results%2Frun_001.json",
    ],
)
def test_unknown_snapshot_resources_expose_typed_error_json(server: Any, uri: str) -> None:
    with pytest.raises(Exception) as caught:
        read_resource(server, uri)

    payload = error_envelope(str(caught.value))
    assert set(payload) == {"code", "message", "details", "retryable", "traceback"}
    assert payload["code"] == "snapshot_not_found"


def test_result_read_rejects_record_whose_run_id_does_not_match(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    record = write_run(work, "run_001")
    record["run_id"] = "other_run"
    (work / "results" / "run_001.json").write_text(dumps_canonical(record), encoding="utf-8")

    tool_payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})
    assert tool_payload["error"]["code"] == "result_mismatch"

    with pytest.raises(Exception) as resource_error:
        read_resource(server, "paleoast://snapshot/agent_001/result/run_001")
    assert error_envelope(str(resource_error.value))["code"] == "result_mismatch"


def test_wire_tool_agent_error_is_structured(project_root: Path, sdk_available: None) -> None:
    async def scenario() -> None:
        async with wire_session(project_root) as session:
            result = await session.call_tool(
                "artifact_read",
                {"working_snapshot_id": "missing", "path": "results/run.json"},
            )

            assert result.isError is True
            assert result.structuredContent is None
            text_payloads = [{"error": error_envelope(item.text)} for item in result.content if hasattr(item, "text")]
            payload = text_payloads[0]["error"]
            assert payload["code"] == "snapshot_not_found"
            assert set(payload) == {"code", "message", "details", "retryable", "traceback"}

    asyncio.run(scenario())


def test_wire_resource_agent_error_message_contains_json(project_root: Path, sdk_available: None) -> None:
    from mcp.shared.exceptions import McpError

    async def scenario() -> None:
        async with wire_session(project_root) as session:
            with pytest.raises(McpError) as caught:
                await session.read_resource("paleoast://snapshot/missing/results")

            payload = error_envelope(str(caught.value))
            assert payload["code"] == "snapshot_not_found"
            assert set(payload) == {"code", "message", "details", "retryable", "traceback"}

    asyncio.run(scenario())


def test_patch_create_and_preview_return_summary_without_result_data(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    write_run(work)

    created = call_tool(
        server,
        "patch_create",
        {"base_snapshot_id": "base_001", "working_snapshot_id": "agent_001", "patch_id": "patch_001"},
    )
    preview = call_tool(server, "patch_preview", {"patch_id": "patch_001"})

    assert created["patch_id"] == "patch_001"
    assert ("add", "results/run_001.json") in {(change["op"], change["path"]) for change in created["changes"]}
    assert preview["runs"][0]["status"] == "succeeded"
    assert "data" not in preview["runs"][0]


@pytest.mark.parametrize(
    ("tool_name", "method", "params"),
    [
        ("patch_request_apply", "request_apply_patch", {"patch_id": "patch_001"}),
        ("patch_request_rollback", "request_rollback_patch", {"patch_id": "patch_001"}),
        ("approval_status", "approval_status", {"approval_id": "approval_001"}),
    ],
)
def test_bridge_tools_require_gui_approval_requests(
    server: Any, monkeypatch: pytest.MonkeyPatch, tool_name: str, method: str, params: dict[str, str]
) -> None:
    calls: list[tuple[Path, str, dict[str, str]]] = []

    class FakeBridgeClient:
        def __init__(self, project_root: Path) -> None:
            self.project_root = project_root

        def request(self, request_method: str, request_params: dict[str, str]) -> dict[str, str]:
            calls.append((self.project_root, request_method, request_params))
            return {"status": "pending"}

    monkeypatch.setattr(mcp_adapter, "BridgeClient", FakeBridgeClient)

    result = call_tool(server, tool_name, params)

    assert result == {"status": "pending"}
    assert calls == [(server._paleoast_jobs.project_root, method, params)]


def test_catalog_describe_returns_parameter_details(server: Any) -> None:
    detail = call_tool(server, "catalog_describe", {"name": "pca"})

    assert detail["name"] == "pca"
    assert detail["parameters"]
    assert all({"name", "kind", "required", "default", "annotation"} <= set(item) for item in detail["parameters"])


def test_analysis_and_workflow_forward_mcp_timeout(server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    submissions: list[tuple[str, float | None]] = []

    def fake_submit(working_snapshot_id, analysis, params, seed=None, timeout_s=None):
        submissions.append((analysis, timeout_s))
        return "analysis-job"

    def fake_workflow(working_snapshot_id, steps, seed=None, timeout_s=None):
        submissions.append(("workflow", timeout_s))
        return "workflow-job"

    monkeypatch.setattr(server._paleoast_jobs, "submit", fake_submit)
    monkeypatch.setattr(server._paleoast_jobs, "submit_workflow", fake_workflow)

    assert call_tool(
        server,
        "analysis_run",
        {"working_snapshot_id": "agent_001", "analysis": "pca", "params": {}, "timeout_s": 1.5},
    ) == {"job_id": "analysis-job"}
    assert call_tool(
        server,
        "workflow_run",
        {"working_snapshot_id": "agent_001", "steps": [], "timeout_s": 2.5},
    ) == {"job_id": "workflow-job"}
    assert submissions == [("pca", 1.5), ("workflow", 2.5)]


def test_wire_discovers_catalog_describe_and_timeout_arguments(project_root: Path, sdk_available: None) -> None:
    async def scenario() -> None:
        async with wire_session(project_root) as session:
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert "catalog_describe" in tools
            for name in ("analysis_run", "workflow_run"):
                assert "timeout_s" in tools[name].inputSchema["properties"]
            detail = await session.call_tool("catalog_describe", {"name": "pca"})
            assert detail.structuredContent["name"] == "pca"

    asyncio.run(scenario())


def test_agent_extra_and_console_script_are_registered() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["optional-dependencies"]["agent"] == ["mcp>=1.26,<2", "PyJWT[crypto]>=2.10,<3"]
    assert pyproject["project"]["scripts"]["paleoast-agent-mcp"] == "paleoast_agent.mcp:main"


def test_main_runs_stdio_and_closes_job_manager(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Path, str]] = []

    class FakeJobs:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeServer:
        def __init__(self) -> None:
            self._paleoast_jobs = FakeJobs()

        def run(self, transport: str) -> None:
            calls.append((project_root, transport))

    fake_server = FakeServer()
    monkeypatch.setattr(mcp_adapter, "build_server", lambda root, **kwargs: fake_server)

    assert mcp_adapter.main(["--project", str(project_root)]) == 0
    assert calls == [(project_root.resolve(), "stdio")]
    assert fake_server._paleoast_jobs.closed


def test_main_help_is_qt_free_in_fresh_process() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                from paleoast_agent.mcp import main

                try:
                    main(["--help"])
                except SystemExit as exc:
                    assert exc.code == 0
                else:
                    raise AssertionError("--help did not exit")
                qt_modules = sorted(name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6."))
                assert not qt_modules, qt_modules
                """
            ),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert "paleoast-agent-mcp" in completed.stdout
    assert "--project" in completed.stdout


def test_main_missing_sdk_reports_optional_extra_without_qt(project_root: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import builtins
                import sys

                from paleoast_agent.mcp import main

                original_import = builtins.__import__

                def without_mcp(name, globals=None, locals=None, fromlist=(), level=0):
                    if name == "mcp" or name.startswith("mcp."):
                        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
                    return original_import(name, globals, locals, fromlist, level)

                builtins.__import__ = without_mcp
                assert main(["--project", sys.argv[1]]) == 2
                qt_modules = sorted(name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6."))
                assert not qt_modules, qt_modules
                """
            ),
            str(project_root),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert "paleoast[agent]" in completed.stderr


def test_main_does_not_mask_broken_sdk_dependency(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def broken_sdk(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mcp.server.fastmcp":
            raise ModuleNotFoundError("DLL load failed", name="_win32sysloader")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", broken_sdk)

    with pytest.raises(ModuleNotFoundError) as caught:
        mcp_adapter.main(["--project", str(project_root)])
    assert caught.value.name == "_win32sysloader"


def test_profile_core_exposes_exact_tool_set(project_root: Path) -> None:
    instance = make_profile_server(project_root, "core")
    try:
        assert tool_names(instance) == CORE_TOOLS
    finally:
        instance._paleoast_jobs.close()


def test_profile_analysis_excludes_mutating_tools_and_includes_analysis_tools(project_root: Path) -> None:
    instance = make_profile_server(project_root, "analysis")
    try:
        names = tool_names(instance)
        assert names == ANALYSIS_TOOLS
        assert not (names & {"project_create", "patch_create", "patch_request_apply", "patch_request_rollback"})
        for name in (
            "snapshot_create",
            "snapshot_work",
            "analysis_run",
            "workflow_run",
            "job_status",
            "job_cancel",
            "job_list",
            "run_list",
            "result_read",
            "artifact_read",
            "analysis_run_wait",
        ):
            assert name in names
    finally:
        instance._paleoast_jobs.close()


def test_profile_full_includes_all_tools(project_root: Path, sdk_available: None) -> None:
    instance = mcp_adapter.build_server(project_root, profile="full")
    try:
        assert tool_names(instance) == EXPECTED_TOOLS
    finally:
        instance._paleoast_jobs.close()


def test_profile_analysis_with_read_only_keeps_only_read_only_tools(project_root: Path) -> None:
    instance = make_profile_server(project_root, "analysis", read_only=True)
    try:
        names = tool_names(instance)
        assert names == ANALYSIS_TOOLS - ANALYSIS_MUTATING_TOOLS
        assert not (names & {"snapshot_create", "snapshot_work", "analysis_run", "workflow_run", "job_cancel"})
    finally:
        instance._paleoast_jobs.close()


def test_unknown_profile_raises_invalid_profile(project_root: Path) -> None:
    with pytest.raises(AgentError) as caught:
        mcp_adapter.build_server(project_root, profile="bogus")
    assert caught.value.code == "invalid_profile"


def test_main_invalid_profile_exits_two_with_invalid_profile(project_root: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "paleoast_agent.mcp",
            "--project",
            str(project_root),
            "--profile",
            "bogus",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 2, completed.stderr
    assert "invalid_profile" in completed.stderr


def test_artifact_link_returns_resource_link_matching_artifact_read(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    artifact = work / "results" / "nested" / "run_001.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"status":"succeeded"}', encoding="utf-8")
    relative = "results/nested/run_001.json"

    descriptor = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": relative})
    blocks = call_tool_blocks(server, "artifact_link", {"working_snapshot_id": "agent_001", "path": relative})

    links = [block for block in blocks if getattr(block, "type", None) == "resource_link"]
    assert len(links) == 1
    assert str(links[0].uri) == descriptor["resource"]

    texts = [block for block in blocks if getattr(block, "type", None) == "text"]
    assert len(texts) == 1
    summary = json.loads(texts[0].text)
    assert summary["path"] == relative
    assert summary["sha256"] == descriptor["sha256"]


def test_result_link_returns_resource_link_with_json_mime(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    write_run(work)

    blocks = call_tool_blocks(server, "result_link", {"working_snapshot_id": "agent_001", "run_id": "run_001"})

    links = [block for block in blocks if getattr(block, "type", None) == "resource_link"]
    assert len(links) == 1
    assert links[0].mimeType == "application/json"
    assert str(links[0].uri) == "paleoast://snapshot/agent_001/result/run_001"

    texts = [block for block in blocks if getattr(block, "type", None) == "text"]
    summary = json.loads(texts[0].text)
    assert summary["run_id"] == "run_001"
    assert summary["status"] == "succeeded"
    assert "data" not in summary


def test_artifact_and_result_link_missing_targets_are_errors(server: Any, project_root: Path) -> None:
    make_working_snapshot(project_root)

    artifact = call_tool_blocks(
        server, "artifact_link", {"working_snapshot_id": "agent_001", "path": "results/missing.json"}
    )
    assert artifact["error"]["code"] == "artifact_not_found"

    result = call_tool_blocks(server, "result_link", {"working_snapshot_id": "agent_001", "run_id": "missing_run"})
    assert result["error"]["code"] == "result_not_found"


def test_wire_link_missing_target_is_error(project_root: Path, sdk_available: None) -> None:
    async def scenario() -> None:
        async with wire_session(project_root) as session:
            result = await session.call_tool(
                "artifact_link", {"working_snapshot_id": "missing", "path": "results/run.json"}
            )
            assert result.isError is True
            assert result.structuredContent is None
            text_payloads = [{"error": error_envelope(item.text)} for item in result.content if hasattr(item, "text")]
            assert text_payloads[0]["error"]["code"] == "snapshot_not_found"

    asyncio.run(scenario())


def test_data_summary_loads_project_once(server, project_root, monkeypatch):
    from paleoast_agent.project import ProjectStore

    calls = []
    original = ProjectStore.load

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(ProjectStore, "load", counting)

    summary = call_tool(server, "data_summary")

    assert len(calls) == 1
    assert summary["name"] == "demo"


TOOLS_WITH_USAGE_EXAMPLES = {
    "project_inspect",
    "data_summary",
    "catalog_describe",
    "snapshot_create",
    "analysis_run",
    "job_status",
    "result_read",
    "patch_preview",
    "patch_request_apply",
}


def test_core_tools_document_usage_and_examples(server: Any) -> None:
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

    for name in TOOLS_WITH_USAGE_EXAMPLES:
        description = tools[name].description or ""
        assert "When to use" in description, name
        assert "When not to use" in description, name
        assert "Example" in description, name


def _tool_table_rows() -> dict[str, tuple[str, str]]:
    """Parse the docs/tools.md table into {tool: (read_only, example_json)}."""
    rows: dict[str, tuple[str, str]] = {}
    text = (PROJECT_ROOT / "docs/tools.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        match = re.match(r"^\| `([a-z_]+)` \| (yes|no) \|", line)
        if match is None:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows[match.group(1)] = (match.group(2), cells[-1].strip("`"))
    return rows


def test_h5_docs_and_verification_script_exist() -> None:
    for relative in ("docs/tools.md", "docs/remote-hosting.md", "docs/harness-verification.md"):
        path = PROJECT_ROOT / relative
        assert path.is_file(), relative
        assert "paleoast-agent-mcp" in path.read_text(encoding="utf-8"), relative

    script = PROJECT_ROOT / "scripts/verify_all_harnesses.ps1"
    assert script.is_file()
    assert "verify-client" in script.read_text(encoding="utf-8")


def test_tools_doc_covers_every_registered_tool(server: Any) -> None:
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    rows = _tool_table_rows()

    # project_list is registered only in --registry mode, so it is the one
    # documented tool that the stdio fixture does not expose.
    assert set(rows) == EXPECTED_TOOLS | {"project_list"}
    assert set(tools) == EXPECTED_TOOLS
    assert rows["project_list"][1] == '{"name": "project_list", "arguments": {}}'


def test_tools_doc_examples_match_schema_and_read_only_flags(server: Any) -> None:
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    rows = _tool_table_rows()

    for name, (read_only, example) in rows.items():
        payload = json.loads(example.replace("{...}", "{}"))
        assert payload["name"] == name, name
        if name == "project_list":
            continue
        schema = tools[name].inputSchema or {}
        properties = set(schema.get("properties", {}))
        unknown = set(payload["arguments"]) - properties
        assert not unknown, f"{name}: unknown arguments {sorted(unknown)}"

        annotations = tools[name].annotations
        hint = bool(annotations is not None and annotations.readOnlyHint)
        assert hint is (read_only == "yes"), name
