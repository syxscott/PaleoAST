"""Additive MCP prompts, completions, and client-capability tools."""

import asyncio
import functools
import json
import math
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from typing_extensions import TypedDict

from .audit import _record_best_effort
from .errors import AgentError
from .jsoncodec import dumps_canonical
from .paths import checked_project_path
from .project import ProjectStore
from .snapshots import checked_identifier

_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
_MAX_COMPLETIONS = 100
_DEFAULT_WAIT_TIMEOUT_S = 300.0
_MIN_POLL_INTERVAL_S = 0.01
_MAX_POLL_INTERVAL_S = 5.0


class JobStatus(TypedDict, total=False):
    job_id: str | None
    status: str | None
    progress: float | None
    message: str | None
    created_at: float | None
    started_at: float | None
    finished_at: float | None
    project_root: str | None
    error: dict[str, Any] | None
    record: dict[str, Any] | None
    records: list[dict[str, Any]] | None


class RootsList(TypedDict):
    roots: list[dict[str, Any]]


class PlanResult(TypedDict):
    plan: str
    model: str
    stop_reason: str | None


_SNAPSHOT_TEMPLATES = frozenset(
    {
        "paleoast://snapshot/{snapshot_id}/results",
        "paleoast://snapshot/{snapshot_id}/result/{run_id}",
        "paleoast://snapshot/{snapshot_id}/artifact/{artifact_path}",
    }
)


def _bool_to_nan(value: Any) -> Any:
    """Keep boolean input past Pydantic so the typed validator can reject it."""
    return math.nan if isinstance(value, bool) else value


def _preserve_value(value: Any) -> Any:
    """Preserve raw tool input for typed validation inside the handler.

    The ``str`` annotation on max_tokens is intentional: FastMCP pre-parses
    numeric strings for non-str fields before Pydantic validation.
    """
    return value


def _has_progress_context(ctx: Any) -> bool:
    try:
        request_context = ctx.request_context
    except (AttributeError, ValueError):
        return False
    meta = getattr(request_context, "meta", None)
    return meta is not None and getattr(meta, "progressToken", None) is not None


def _typed_tool_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return await func(*args, **kwargs)
        except AgentError as exc:
            from mcp.server.fastmcp.exceptions import ToolError

            raise ToolError(dumps_canonical(exc.to_dict())) from exc

    return wrapper


def _agent_error_from_tool_error(exc: Any) -> AgentError:
    # A delegated tool reports its typed error as a ToolError whose message is
    # canonical JSON.  Preserve the original code instead of collapsing every
    # failure into a generic "unavailable".
    message = str(exc)
    start = message.find("{")
    if start >= 0:
        try:
            payload = json.loads(message[start:])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("code"), str):
            details = payload.get("details")
            return AgentError(
                payload["code"],
                str(payload.get("message") or "Delegated tool failed"),
                details if isinstance(details, dict) else {},
            )
    return AgentError("project_creation_unavailable", "Existing project_create tool is unavailable")


def _checked_run_id(value: str) -> str:
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value) or value in {".", ".."}:
        raise AgentError("invalid_identifier", "Invalid run identifier")
    return value


def _compact_job_status(status: dict[str, Any]) -> dict[str, Any]:
    compact = dict(status)
    # JobManager.cancel returns the internal result slot alongside the status
    # fields; job_status does not.  Dropping it keeps the two tools comparable.
    compact.pop("result", None)
    compact.setdefault("project_root", None)
    record = compact.get("record")
    if isinstance(record, dict):
        compact["record"] = {key: value for key, value in record.items() if key != "data"}
    records = compact.get("records")
    if isinstance(records, list):
        compact["records"] = [
            {key: value for key, value in item.items() if key != "data"} if isinstance(item, dict) else item
            for item in records
        ]
    return compact


def _validated_wait_options(timeout_s: float | None, poll_interval_s: float) -> tuple[float | None, float]:
    if timeout_s is not None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or timeout_s <= 0
        ):
            raise AgentError("invalid_parameters", "timeout_s must be a positive finite number or null")
        timeout_s = float(timeout_s)
    if (
        isinstance(poll_interval_s, bool)
        or not isinstance(poll_interval_s, (int, float))
        or not math.isfinite(float(poll_interval_s))
        or not _MIN_POLL_INTERVAL_S <= poll_interval_s <= _MAX_POLL_INTERVAL_S
    ):
        raise AgentError(
            "invalid_parameters",
            f"poll_interval_s must be between {_MIN_POLL_INTERVAL_S} and {_MAX_POLL_INTERVAL_S} seconds",
        )
    return timeout_s, float(poll_interval_s)


def _require_client_capability(ctx: Any, capability_name: str, capability: Any) -> None:
    session = ctx.session
    checker = getattr(session, "check_client_capability", None)
    if not callable(checker) or not checker(capability):
        raise AgentError(
            "client_capability_unsupported",
            f"Client does not support {capability_name}",
            {"capability": capability_name},
        )


def _client_request_error(exc: Exception, capability_name: str) -> AgentError:
    from mcp.shared.exceptions import McpError

    if isinstance(exc, McpError):
        if exc.error.code == -32601:
            return AgentError(
                "client_capability_unsupported",
                f"Client does not support {capability_name}",
                {"capability": capability_name},
            )
        return AgentError(
            "client_request_failed",
            f"Client {capability_name} request failed",
            {"mcp_code": exc.error.code},
        )
    return AgentError("client_request_failed", str(exc) or f"Client {capability_name} request failed")


def _snapshot_identifiers(project_root_provider: Callable[[], Path], prefix: str) -> list[str]:
    try:
        root = Path(project_root_provider()).resolve()
        snapshots_root = checked_project_path(root, "snapshots")
        entries = list(snapshots_root.iterdir()) if snapshots_root.is_dir() else []
    except (AgentError, OSError):
        return []
    values: list[str] = []
    folded_prefix = prefix.casefold()
    for entry in entries:
        try:
            identifier = checked_identifier(entry.name)
        except AgentError:
            continue
        if not identifier.casefold().startswith(folded_prefix):
            continue
        is_junction = getattr(entry, "is_junction", None)
        if entry.is_symlink() or (callable(is_junction) and is_junction()):
            continue
        if entry.is_dir():
            values.append(identifier)
    return sorted(values, key=str.casefold)


def _project_create_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if isinstance(result, dict):
        if set(result) == {"result"} and isinstance(result["result"], dict):
            return result["result"]
        return result
    if isinstance(result, (list, tuple)):
        texts = [getattr(item, "text", None) for item in result]
        texts = [text for text in texts if isinstance(text, str)]
        if len(texts) == 1:
            payload = json.loads(texts[0])
            if isinstance(payload, dict):
                return payload
    raise AgentError("project_create_failed", "Existing project_create tool returned an invalid result")


def register_protocol_extras(
    server: Any,
    catalog_service: Any,
    job_manager: Any,
    project_root_provider: Callable[[], Path],
) -> None:
    """Register additive MCP protocol features without changing existing handlers."""
    from mcp.server.fastmcp import Context
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.shared.exceptions import McpError
    from mcp.types import (
        ClientCapabilities,
        Completion,
        ElicitationCapability,
        FormElicitationCapability,
        PromptReference,
        ResourceTemplateReference,
        RootsCapability,
        SamplingCapability,
        SamplingMessage,
        TextContent,
        ToolAnnotations,
    )
    from pydantic import BaseModel, BeforeValidator, Field, PlainValidator, WithJsonSchema

    def require_form_elicitation(ctx: Any) -> None:
        _require_client_capability(
            ctx,
            "elicitation",
            ClientCapabilities(elicitation=ElicitationCapability(form=FormElicitationCapability())),
        )
        client_params = getattr(ctx.session, "client_params", None)
        capabilities = getattr(client_params, "capabilities", None)
        elicitation = getattr(capabilities, "elicitation", None)
        if getattr(elicitation, "form", None) is None:
            raise AgentError(
                "client_capability_unsupported",
                "Client does not support form elicitation",
                {"capability": "elicitation"},
            )

    @server.prompt()
    def analysis_plan(
        analysis: str,
        objective: str | None = None,
        working_snapshot_id: str | None = None,
    ) -> str:
        """Build an analysis plan from typed catalog metadata, without executing it."""
        detail = catalog_service.describe(analysis)
        lines = [
            f"Plan a PaleoAST {analysis} analysis.",
            "Use the catalog metadata below to choose valid parameters; do not invent unsupported parameters.",
            json.dumps(detail, ensure_ascii=False, sort_keys=True),
        ]
        if objective:
            lines.append(f"Objective: {objective}")
        if working_snapshot_id:
            lines.append(f"Working snapshot: {checked_identifier(working_snapshot_id)}")
        lines.extend(
            [
                "Suggested workflow: inspect the project, create or select a working snapshot, call analysis_run,",
                "then call analysis_run_wait for progress and result_read for the compact result.",
                "Return a plan only unless the user explicitly authorizes execution.",
            ]
        )
        return "\n".join(lines)

    @server.prompt()
    def result_summary(run_id: str, working_snapshot_id: str | None = None) -> str:
        """Build a grounded summary request for a stored PaleoAST run."""
        identifier = _checked_run_id(run_id)
        lines = [
            f"Summarize PaleoAST run {identifier} using only its stored result.",
            "Call result_read with the identifiers below and report status, summary, warnings, and error.",
            "Do not invent numeric findings; use the linked result resource if more detail is required.",
        ]
        if working_snapshot_id:
            lines.append(f"Working snapshot: {checked_identifier(working_snapshot_id)}")
        else:
            lines.append("Ask the user for the working snapshot identifier or locate the run with run_list first.")
        return "\n".join(lines)

    @server.completion()
    async def complete(ref: Any, argument: Any, context: Any) -> Completion | None:
        values: list[str]
        if isinstance(ref, PromptReference):
            if ref.name == "analysis_plan" and argument.name == "analysis":
                values = [str(item["name"]) for item in catalog_service.list()]
            elif ref.name in {"analysis_plan", "result_summary"} and argument.name == "working_snapshot_id":
                values = _snapshot_identifiers(project_root_provider, argument.value)
            else:
                return None
        elif isinstance(ref, ResourceTemplateReference):
            if ref.uri not in _SNAPSHOT_TEMPLATES or argument.name != "snapshot_id":
                return None
            values = _snapshot_identifiers(project_root_provider, argument.value)
        else:
            return None
        folded_prefix = argument.value.casefold()
        values = sorted({value for value in values if value.casefold().startswith(folded_prefix)}, key=str.casefold)
        return Completion(
            values=values[:_MAX_COMPLETIONS],
            total=len(values),
            hasMore=len(values) > _MAX_COMPLETIONS,
        )

    @server.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    @_typed_tool_errors
    async def analysis_run_wait(
        ctx: Context,
        job_id: str,
        timeout_s: Annotated[float | None, Field(strict=True), BeforeValidator(_bool_to_nan)] = _DEFAULT_WAIT_TIMEOUT_S,
        poll_interval_s: Annotated[float, Field(strict=True), BeforeValidator(_bool_to_nan)] = 0.1,
    ) -> JobStatus:
        """Wait for an analysis job while reporting MCP progress notifications."""
        timeout_s, poll_interval_s = _validated_wait_options(timeout_s, poll_interval_s)
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        last_progress: float | None = None

        async def report(value: float, message: str | None) -> None:
            nonlocal last_progress
            progress = min(1.0, max(0.0, float(value)))
            if progress == last_progress or not _has_progress_context(ctx):
                return
            try:
                await ctx.report_progress(progress, 1.0, message)
            except Exception:
                return
            last_progress = progress

        await report(0.0, "analysis_wait_started")
        while True:
            status = await asyncio.to_thread(job_manager.status, job_id)
            raw_progress = status.get("progress")
            if isinstance(raw_progress, (int, float)) and not isinstance(raw_progress, bool):
                if math.isfinite(float(raw_progress)):
                    await report(float(raw_progress), str(status.get("message") or "analysis_waiting"))
            if status.get("status") in _TERMINAL_STATES:
                await report(1.0, str(status.get("message") or "analysis_wait_finished"))
                return _compact_job_status(status)
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise AgentError(
                    "job_wait_timeout",
                    f"Job did not finish within {timeout_s} seconds",
                    {"job_id": job_id, "timeout_s": timeout_s},
                    retryable=True,
                )
            sleep_s = poll_interval_s
            if deadline is not None:
                sleep_s = min(sleep_s, max(0.0, deadline - now))
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)

    @server.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    @_typed_tool_errors
    async def client_roots(ctx: Context) -> RootsList:
        """List roots advertised by the connected MCP client."""
        _require_client_capability(ctx, "roots", ClientCapabilities(roots=RootsCapability()))
        try:
            result = await ctx.session.list_roots()
        except McpError as exc:
            raise _client_request_error(exc, "roots") from exc
        return {"roots": [{"uri": str(root.uri), "name": root.name} for root in result.roots]}

    @server.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    @_typed_tool_errors
    async def plan_analysis(
        ctx: Context,
        objective: str,
        analysis: str | None = None,
        working_snapshot_id: str | None = None,
        max_tokens: Annotated[str, PlainValidator(_preserve_value), WithJsonSchema({"type": "integer"})] = 1024,
    ) -> PlanResult:
        """Ask the connected client to sample an analysis plan from typed metadata."""
        root = Path(project_root_provider())
        audit_status = "failed"
        audit_details: dict[str, Any] = {}
        try:
            if not isinstance(objective, str) or not objective.strip():
                raise AgentError("invalid_parameters", "objective must be a non-empty string")
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 8192:
                raise AgentError("invalid_parameters", "max_tokens must be an integer between 1 and 8192")
            if working_snapshot_id is not None:
                checked_identifier(working_snapshot_id)
            audit_details = {
                "analysis": analysis,
                "working_snapshot_id": working_snapshot_id,
                "max_tokens": max_tokens,
            }
            project = ProjectStore(root).summary()
            if analysis is not None:
                analysis_context = catalog_service.describe(analysis)
            else:
                analysis_context = catalog_service.list()
            request_context = {
                "objective": objective.strip(),
                "project": project,
                "working_snapshot_id": working_snapshot_id,
                "analysis": analysis_context,
            }
            prompt = (
                "Create a concise PaleoAST analysis plan using only the supplied project and catalog metadata. "
                "Do not claim that tools were executed and do not request raw matrix values.\n"
                + json.dumps(request_context, ensure_ascii=False, sort_keys=True)
            )
            _require_client_capability(ctx, "sampling", ClientCapabilities(sampling=SamplingCapability()))
            try:
                result = await ctx.session.create_message(
                    messages=[SamplingMessage(role="user", content=TextContent(type="text", text=prompt))],
                    max_tokens=max_tokens,
                    system_prompt=(
                        "You are a careful PaleoAST analysis planner. Return actionable steps grounded in the supplied "
                        "catalog schema and project summary."
                    ),
                    related_request_id=ctx.request_id,
                )
            except McpError as exc:
                raise _client_request_error(exc, "sampling") from exc
            if not isinstance(result.content, TextContent):
                raise AgentError("invalid_sampling_response", "Client sampling response must contain text")
            audit_status = "succeeded"
            return {
                "plan": result.content.text,
                "model": result.model,
                "stop_reason": result.stopReason,
            }
        except AgentError as exc:
            audit_details = {"code": exc.code}
            raise
        finally:
            _record_best_effort(root, "plan_analysis", "agent", audit_status, audit_details)

    class ProjectCreationConfirmation(BaseModel):
        confirm: bool = Field(strict=True, description="Confirm creation of the PaleoAST project")

    @server.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        )
    )
    @_typed_tool_errors
    async def project_create_guided(ctx: Context, name: str, matrix: dict[str, Any]) -> dict[str, Any]:
        """Elicit confirmation, then delegate to the existing audited project_create tool."""
        root = Path(project_root_provider())
        audit_status = "failed"
        audit_details: dict[str, Any] = {}
        try:
            if not isinstance(name, str) or not name:
                raise AgentError("invalid_project", "Project name must be a non-empty string")
            require_form_elicitation(ctx)
            try:
                decision = await ctx.elicit(
                    f"Confirm creation of PaleoAST project {name!r} in the bound project directory.",
                    ProjectCreationConfirmation,
                )
            except (ToolError, ValueError) as exc:
                raise AgentError(
                    "invalid_elicitation_response",
                    "Client returned invalid elicitation content",
                ) from exc
            except McpError as exc:
                raise _client_request_error(exc, "elicitation") from exc
            audit_details = {"elicitation": decision.action}
            if decision.action != "accept":
                audit_status = "succeeded"
                return {"action": decision.action}
            audit_details["confirm"] = decision.data.confirm
            if not decision.data.confirm:
                audit_status = "succeeded"
                return {"action": "decline"}
            try:
                result = await ctx.fastmcp.call_tool("project_create", {"name": name, "matrix": matrix})
            except ToolError as exc:
                raise _agent_error_from_tool_error(exc) from exc
            payload = _project_create_payload(result)
            if "error" in payload:
                error = payload["error"]
                audit_details["code"] = (
                    error.get("code", "project_create_failed") if isinstance(error, dict) else "project_create_failed"
                )
                return payload
            audit_status = "succeeded"
            return {"elicitation": "accept", **payload}
        except AgentError as exc:
            audit_details = {**audit_details, "code": exc.code}
            raise
        finally:
            _record_best_effort(root, "project_create_guided", "agent", audit_status, audit_details)
