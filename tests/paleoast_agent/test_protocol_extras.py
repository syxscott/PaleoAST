from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

import paleoast_agent.mcp as mcp_adapter
from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.matrix_codec import encode_matrix
from paleoast_agent.project import ProjectStore
from paleoast_agent.protocol_extras import register_protocol_extras

EXISTING_TOOLS = {
    "project_list",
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
}
NEW_TOOLS = {"analysis_run_wait", "client_roots", "plan_analysis", "project_create_guided"}
ERROR_KEYS = {"code", "message", "details", "retryable", "traceback"}


class FakeCatalog:
    def list(self) -> list[dict[str, Any]]:
        return [
            {"name": "pca", "category": "multivariate", "description": "Principal component analysis"},
            {"name": "permanova", "category": "multivariate", "description": "Permutational MANOVA"},
        ]

    def describe(self, name: str) -> dict[str, Any]:
        if name not in {"pca", "permanova"}:
            raise AgentError("analysis_not_found", f"Unknown analysis: {name}")
        return {
            "name": name,
            "category": "multivariate",
            "description": f"Description for {name}",
            "schema": {
                "type": "object",
                "properties": {"n_components": {"type": "integer", "default": 2}},
                "required": [],
            },
        }


class SequenceJobManager:
    def __init__(self, statuses: list[dict[str, Any]]) -> None:
        self.statuses = statuses
        self.calls = 0

    def status(self, job_id: str) -> dict[str, Any]:
        self.calls += 1
        if self.calls > len(self.statuses):
            return self.statuses[-1]
        return self.statuses[self.calls - 1]


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    return root


def make_server(root: Path, jobs: Any | None = None) -> FastMCP:
    server = FastMCP("protocol-extras-test")
    register_protocol_extras(server, FakeCatalog(), jobs or SequenceJobManager([]), lambda: root)
    return server


def _json_from_text(message: str) -> dict[str, Any]:
    start = message.find("{")
    assert start >= 0, message
    payload = json.JSONDecoder().raw_decode(message[start:])[0]
    assert isinstance(payload, dict)
    return payload


def tool_payload(result: types.CallToolResult) -> dict[str, Any]:
    if result.isError:
        texts = [item.text for item in result.content if isinstance(item, types.TextContent)]
        assert len(texts) == 1, result
        return {"error": _json_from_text(texts[0])}
    if result.structuredContent is not None:
        structured = result.structuredContent
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    texts = [item.text for item in result.content if isinstance(item, types.TextContent)]
    assert len(texts) == 1, result
    return json.loads(texts[0])


def assert_typed_error(payload: dict[str, Any], code: str) -> None:
    assert set(payload) == {"error"}
    assert set(payload["error"]) == ERROR_KEYS
    assert payload["error"]["code"] == code


def call_tool_payload(server: Any, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    from mcp.server.fastmcp.exceptions import ToolError

    try:
        result = asyncio.run(server.call_tool(name, arguments or {}))
    except ToolError as exc:
        return {"error": _json_from_text(str(exc))}
    return direct_tool_payload(result)


def direct_tool_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        structured = result[1]
        return structured["result"] if set(structured) == {"result"} else structured
    if isinstance(result, dict):
        return result["result"] if set(result) == {"result"} else result
    texts = [item.text for item in result if isinstance(item, types.TextContent)]
    assert len(texts) == 1, result
    return json.loads(texts[0])


def canonical_contract(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def audit_entries(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]


def test_registration_preserves_existing_tool_and_resource_contracts(project_root: Path) -> None:
    server = mcp_adapter.build_server(
        project_root,
        project_resolver=lambda _project_id: project_root,
        project_lister=lambda: {"projects": []},
        protocol_extras=False,
    )
    try:
        old_tools = {
            tool.name: canonical_contract(tool.model_dump(mode="json", exclude_none=True))
            for tool in asyncio.run(server.list_tools())
        }
        old_resources = {
            str(resource.uri): canonical_contract(resource.model_dump(mode="json", exclude_none=True))
            for resource in asyncio.run(server.list_resources())
        }
        old_templates = {
            template.uriTemplate: canonical_contract(template.model_dump(mode="json", exclude_none=True))
            for template in asyncio.run(server.list_resource_templates())
        }

        register_protocol_extras(server, FakeCatalog(), server._paleoast_jobs, lambda: project_root)

        new_tools = {
            tool.name: canonical_contract(tool.model_dump(mode="json", exclude_none=True))
            for tool in asyncio.run(server.list_tools())
        }
        assert set(new_tools) == EXISTING_TOOLS | NEW_TOOLS
        for name, contract in old_tools.items():
            assert new_tools[name] == contract
        assert {
            str(resource.uri): canonical_contract(resource.model_dump(mode="json", exclude_none=True))
            for resource in asyncio.run(server.list_resources())
        } == old_resources
        assert {
            template.uriTemplate: canonical_contract(template.model_dump(mode="json", exclude_none=True))
            for template in asyncio.run(server.list_resource_templates())
        } == old_templates
        assert {prompt.name for prompt in asyncio.run(server.list_prompts())} == {"analysis_plan", "result_summary"}
        capabilities = server._mcp_server.create_initialization_options().capabilities
        assert capabilities.prompts is not None
        assert capabilities.completions is not None
    finally:
        server._paleoast_jobs.close()


def test_prompts_are_discoverable_and_render_actionable_text(project_root: Path) -> None:
    server = make_server(project_root)

    async def exercise() -> tuple[types.GetPromptResult, types.GetPromptResult]:
        async with create_connected_server_and_client_session(server) as session:
            planning = await session.get_prompt(
                "analysis_plan",
                {"analysis": "pca", "objective": "Compare grouping structure", "working_snapshot_id": "agent_001"},
            )
            summary = await session.get_prompt(
                "result_summary", {"run_id": "run_001", "working_snapshot_id": "agent_001"}
            )
            return planning, summary

    planning, summary = asyncio.run(exercise())
    planning_text = planning.messages[0].content.text
    summary_text = summary.messages[0].content.text
    assert "pca" in planning_text
    assert "Compare grouping structure" in planning_text
    assert "n_components" in planning_text
    assert "analysis_run_wait" in planning_text
    assert "run_001" in summary_text
    assert "agent_001" in summary_text
    assert "result_read" in summary_text


def test_completion_returns_analysis_and_snapshot_identifiers(project_root: Path) -> None:
    snapshots = project_root / "snapshots"
    (snapshots / "agent_002").mkdir(parents=True)
    (snapshots / "base_001").mkdir()
    (snapshots / "not safe").mkdir()
    server = make_server(project_root)

    async def exercise() -> tuple[types.CompleteResult, types.CompleteResult, types.CompleteResult]:
        async with create_connected_server_and_client_session(server) as session:
            analyses = await session.complete(
                types.PromptReference(type="ref/prompt", name="analysis_plan"),
                {"name": "analysis", "value": "p"},
            )
            snapshot_ids = await session.complete(
                types.ResourceTemplateReference(type="ref/resource", uri="paleoast://snapshot/{snapshot_id}/results"),
                {"name": "snapshot_id", "value": "agent"},
            )
            prompt_snapshot_ids = await session.complete(
                types.PromptReference(type="ref/prompt", name="analysis_plan"),
                {"name": "working_snapshot_id", "value": ""},
            )
            return analyses, snapshot_ids, prompt_snapshot_ids

    analyses, snapshot_ids, prompt_snapshot_ids = asyncio.run(exercise())
    assert analyses.completion.values == ["pca", "permanova"]
    assert snapshot_ids.completion.values == ["agent_002"]
    assert prompt_snapshot_ids.completion.values == ["agent_002", "base_001"]


@pytest.mark.parametrize(
    ("tool_name", "arguments", "capability"),
    [
        ("client_roots", {}, "roots"),
        ("plan_analysis", {"objective": "Plan a PCA"}, "sampling"),
        ("project_create_guided", {"name": "new", "matrix": {}}, "elicitation"),
    ],
)
def test_unsupported_client_capabilities_return_typed_errors(
    project_root: Path, tool_name: str, arguments: dict[str, Any], capability: str
) -> None:
    server = make_server(project_root)

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server) as session:
            return tool_payload(await session.call_tool(tool_name, arguments))

    payload = asyncio.run(exercise())
    assert_typed_error(payload, "client_capability_unsupported")
    assert payload["error"]["details"] == {"capability": capability}


def test_client_roots_uses_client_session(project_root: Path) -> None:
    server = make_server(project_root)
    calls = 0

    async def list_roots(context: Any) -> types.ListRootsResult:
        nonlocal calls
        calls += 1
        return types.ListRootsResult(
            roots=[types.Root(uri="file:///D:/demo", name="demo"), types.Root(uri="file:///D:/other")]
        )

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, list_roots_callback=list_roots) as session:
            return tool_payload(await session.call_tool("client_roots"))

    payload = asyncio.run(exercise())
    assert calls == 1
    assert payload == {
        "roots": [
            {"uri": "file:///D:/demo", "name": "demo"},
            {"uri": "file:///D:/other", "name": None},
        ]
    }


def test_plan_analysis_uses_client_sampling_without_raw_matrix(project_root: Path) -> None:
    server = make_server(project_root)
    captured: dict[str, Any] = {}

    async def sample(context: Any, params: types.CreateMessageRequestParams) -> types.CreateMessageResult:
        captured["params"] = params
        return types.CreateMessageResult(
            role="assistant",
            content=types.TextContent(type="text", text="1. Validate data\n2. Run PCA"),
            model="client-model",
            stopReason="endTurn",
        )

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, sampling_callback=sample) as session:
            return tool_payload(
                await session.call_tool(
                    "plan_analysis", {"objective": "Compare grouping structure", "analysis": "pca", "max_tokens": 256}
                )
            )

    payload = asyncio.run(exercise())
    assert payload == {"plan": "1. Validate data\n2. Run PCA", "model": "client-model", "stop_reason": "endTurn"}
    params = captured["params"]
    assert params.maxTokens == 256
    assert params.messages[0].role == "user"
    message_text = params.messages[0].content.text
    assert "Compare grouping structure" in message_text
    assert "pca" in message_text
    assert "demo" in message_text
    assert "n_components" in message_text
    assert "9.0" not in message_text
    plan_audits = [entry for entry in audit_entries(project_root) if entry["tool"] == "plan_analysis"]
    assert len(plan_audits) == 1
    assert plan_audits[0]["status"] == "succeeded"
    assert plan_audits[0]["detail_keys"] == ["analysis", "max_tokens", "working_snapshot_id"]


def test_analysis_run_wait_reports_progress_and_compacts_result(project_root: Path) -> None:
    jobs = SequenceJobManager(
        [
            {"job_id": "job_001", "status": "running", "progress": 0.4, "message": "working"},
            {
                "job_id": "job_001",
                "status": "succeeded",
                "progress": 1.0,
                "message": "done",
                "record": {"run_id": "run_001", "data": {"scores": [[1.0]]}},
            },
        ]
    )
    server = make_server(project_root, jobs)
    progress: list[tuple[float, float | None, str | None]] = []

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server) as session:
            result = await session.call_tool(
                "analysis_run_wait",
                {"job_id": "job_001", "poll_interval_s": 0.01},
                progress_callback=lambda value, total, message: progress.append((value, total, message)),
            )
            return tool_payload(result)

    payload = asyncio.run(exercise())
    assert payload["status"] == "succeeded"
    assert payload["record"] == {"run_id": "run_001"}
    assert progress[0][0] == 0.0
    assert any(item[0] == 0.4 for item in progress)
    assert progress[-1][0] == 1.0


def test_analysis_run_wait_without_request_context_skips_progress(project_root: Path) -> None:
    jobs = SequenceJobManager(
        [{"job_id": "job_001", "status": "succeeded", "progress": 1.0, "record": {"run_id": "run_001"}}]
    )
    server = make_server(project_root, jobs)

    try:
        result = asyncio.run(server.call_tool("analysis_run_wait", {"job_id": "job_001", "poll_interval_s": 0.01}))
    except Exception as exc:
        pytest.fail(f"analysis_run_wait raised outside an active request: {type(exc).__name__}: {exc}")

    payload = direct_tool_payload(result)
    assert {key: payload[key] for key in ("job_id", "status", "progress", "record")} == {
        "job_id": "job_001",
        "status": "succeeded",
        "progress": 1.0,
        "record": {"run_id": "run_001"},
    }


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("analysis_run_wait", {"job_id": "job_001", "timeout_s": True}),
        ("analysis_run_wait", {"job_id": "job_001", "poll_interval_s": True}),
        ("plan_analysis", {"objective": "Plan a PCA", "max_tokens": True}),
    ],
)
def test_direct_server_call_rejects_boolean_numeric_parameters(
    project_root: Path, tool_name: str, arguments: dict[str, Any]
) -> None:
    jobs = SequenceJobManager([{"job_id": "job_001", "status": "succeeded", "progress": 1.0}])
    server = make_server(project_root, jobs)

    payload = call_tool_payload(server, tool_name, arguments)

    assert_typed_error(payload, "invalid_parameters")


@pytest.mark.parametrize("max_tokens", [1.0, 1.5, "1"], ids=["integral-float", "fractional-float", "numeric-string"])
def test_plan_analysis_invalid_max_tokens_return_typed_error_and_audit(project_root: Path, max_tokens: Any) -> None:
    server = make_server(project_root)
    schema = server._tool_manager._tools["plan_analysis"].parameters["properties"]["max_tokens"]
    assert schema["type"] == "integer"
    assert schema["default"] == 1024

    payload = call_tool_payload(server, "plan_analysis", {"objective": "Plan a PCA", "max_tokens": max_tokens})

    assert_typed_error(payload, "invalid_parameters")
    plan_audits = [entry for entry in audit_entries(project_root) if entry["tool"] == "plan_analysis"]
    assert len(plan_audits) == 1
    assert plan_audits[0]["status"] == "failed"
    assert plan_audits[0]["detail_keys"] == ["code"]


def test_analysis_run_wait_timeout_is_typed(project_root: Path) -> None:
    jobs = SequenceJobManager([{"job_id": "job_001", "status": "running", "progress": 0.1, "message": "working"}])
    server = make_server(project_root, jobs)

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server) as session:
            return tool_payload(
                await session.call_tool(
                    "analysis_run_wait", {"job_id": "job_001", "timeout_s": 0.02, "poll_interval_s": 0.01}
                )
            )

    payload = asyncio.run(exercise())
    assert_typed_error(payload, "job_wait_timeout")
    assert payload["error"]["retryable"] is True


def test_project_create_guided_elicit_accept_creates_project(tmp_path: Path) -> None:
    root = tmp_path / "guided"
    server = mcp_adapter.build_server(root, allow_create=True)
    captured: dict[str, Any] = {}

    async def elicit(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        captured["params"] = params
        return types.ElicitResult(action="accept", content={"confirm": True})

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, elicitation_callback=elicit) as session:
            return tool_payload(
                await session.call_tool(
                    "project_create_guided",
                    {"name": "guided", "matrix": encode_matrix(DataMatrix([[1.0, 2.0]], col_labels=["x", "y"]))},
                )
            )

    try:
        payload = asyncio.run(exercise())
        assert payload["name"] == "guided"
        assert payload["elicitation"] == "accept"
        assert ProjectStore(root).load().matrix.n_samples == 1
        assert captured["params"].requestedSchema["properties"]["confirm"]["type"] == "boolean"
        guided_audits = [entry for entry in audit_entries(root) if entry["tool"] == "project_create_guided"]
        assert len(guided_audits) == 1
        assert guided_audits[0]["actor"] == "agent"
        assert guided_audits[0]["status"] == "succeeded"
        assert guided_audits[0]["detail_keys"] == ["confirm", "elicitation"]
    finally:
        server._paleoast_jobs.close()


@pytest.mark.parametrize("action", ["decline", "cancel"])
def test_project_create_guided_non_accept_is_audited_without_creating_project(tmp_path: Path, action: str) -> None:
    root = tmp_path / action
    server = mcp_adapter.build_server(root, allow_create=True)

    async def elicit(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        return types.ElicitResult(action=action)

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, elicitation_callback=elicit) as session:
            return tool_payload(await session.call_tool("project_create_guided", {"name": action, "matrix": {}}))

    try:
        assert asyncio.run(exercise()) == {"action": action}
        assert not (root / "project.json").exists()
        guided_audits = [entry for entry in audit_entries(root) if entry["tool"] == "project_create_guided"]
        assert len(guided_audits) == 1
        assert guided_audits[0]["status"] == "succeeded"
        assert guided_audits[0]["detail_keys"] == ["elicitation"]
    finally:
        server._paleoast_jobs.close()


def test_project_create_guided_preserves_allow_create_gate(tmp_path: Path) -> None:
    root = tmp_path / "disabled"
    server = mcp_adapter.build_server(root, allow_create=False)

    async def elicit(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        return types.ElicitResult(action="accept", content={"confirm": True})

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, elicitation_callback=elicit) as session:
            return tool_payload(await session.call_tool("project_create_guided", {"name": "disabled", "matrix": {}}))

    try:
        payload = asyncio.run(exercise())
        assert_typed_error(payload, "project_creation_disabled")
        assert not (root / "project.json").exists()
        guided_audits = [entry for entry in audit_entries(root) if entry["tool"] == "project_create_guided"]
        assert len(guided_audits) == 1
        assert guided_audits[0]["status"] == "failed"
        assert guided_audits[0]["detail_keys"] == ["code", "confirm", "elicitation"]
    finally:
        server._paleoast_jobs.close()


@pytest.mark.parametrize(
    "content",
    [None, {"confirm": "not-a-bool"}, {"confirm": 1}, {"confirm": "true"}],
    ids=["missing-content", "invalid-string", "integer", "boolean-string"],
)
def test_project_create_guided_invalid_elicitation_content_returns_typed_error(
    tmp_path: Path, content: dict[str, Any] | None
) -> None:
    root = tmp_path / "invalid-elicitation"
    server = mcp_adapter.build_server(root, allow_create=True)

    async def elicit(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        return types.ElicitResult(action="accept", content=content)

    async def exercise() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server, elicitation_callback=elicit) as session:
            try:
                return tool_payload(
                    await session.call_tool(
                        "project_create_guided",
                        {
                            "name": "invalid",
                            "matrix": encode_matrix(DataMatrix([[1.0, 2.0]], col_labels=["x", "y"])),
                        },
                    )
                )
            except Exception as exc:
                return {"unstructured_error": f"{type(exc).__name__}: {exc}"}

    try:
        payload = asyncio.run(exercise())
        assert_typed_error(payload, "invalid_elicitation_response")
        assert not (root / "project.json").exists()
        guided_audits = [entry for entry in audit_entries(root) if entry["tool"] == "project_create_guided"]
        assert len(guided_audits) == 1
        assert guided_audits[0]["status"] == "failed"
        assert guided_audits[0]["detail_keys"] == ["code"]
    finally:
        server._paleoast_jobs.close()


def test_project_create_guided_requires_form_elicitation_capability(tmp_path: Path) -> None:
    server = make_server(tmp_path)
    advertised = types.ClientCapabilities(elicitation=types.ElicitationCapability(url=types.UrlElicitationCapability()))
    elicit_calls = 0

    class UrlOnlySession:
        client_params = SimpleNamespace(capabilities=advertised)

        def check_client_capability(self, capability: types.ClientCapabilities) -> bool:
            return capability.elicitation is None or advertised.elicitation is not None

    async def elicit(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        nonlocal elicit_calls
        elicit_calls += 1
        return types.ElicitResult(action="decline")

    context = SimpleNamespace(session=UrlOnlySession(), elicit=elicit)
    tool = server._tool_manager._tools["project_create_guided"]

    from mcp.server.fastmcp.exceptions import ToolError

    try:
        payload = asyncio.run(tool.fn(ctx=context, name="new", matrix={}))
    except ToolError as exc:
        payload = {"error": _json_from_text(str(exc))}

    assert_typed_error(payload, "client_capability_unsupported")
    assert payload["error"]["details"] == {"capability": "elicitation"}
    assert elicit_calls == 0
