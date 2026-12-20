from __future__ import annotations

import argparse
import asyncio
import errno
import functools
import hashlib
import inspect
import json
import os
import re
import stat
import sys
import threading
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

from .audit import audited_call
from .bridge_client import BridgeClient
from .catalog import CatalogService
from .errors import AgentError
from .http_transport import HttpTransportConfig
from .jobs import JobManager
from .jsoncodec import dumps_canonical, loads_strict
from .matrix_codec import decode_matrix
from .patches import PatchService
from .paths import checked_project_path, safe_relative_path
from .project import ProjectStore
from .registry import ProjectRegistry
from .snapshots import SnapshotService, checked_identifier

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

_RESULT_SUMMARY_FIELDS = ("run_id", "analysis", "status", "summary", "warnings", "error")
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_MAX_PAGE_SIZE = 100
_MAX_RESOURCE_ITEMS = 100
_MAX_RESOURCE_BYTES = 16 * 1024 * 1024
_CURRENT_PROJECT_ID: ContextVar[str | None] = ContextVar("paleoast_mcp_project_id", default=None)

PROFILE_TOOLS: dict[str, frozenset[str]] = {
    "core": frozenset(
        {
            "project_inspect",
            "project_validate",
            "data_summary",
            "catalog_list",
            "catalog_describe",
            "project_list",
        }
    ),
    "analysis": frozenset(
        {
            # core
            "project_inspect",
            "project_validate",
            "data_summary",
            "catalog_list",
            "catalog_describe",
            "project_list",
            # analysis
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
    ),
}


class ProjectSummary(TypedDict):
    name: str
    revision: int
    shape: list[int]
    row_labels: list[str]
    col_labels: list[str]
    runs: int


class CatalogEntry(TypedDict):
    name: str
    category: str
    description: str


class CatalogParameter(BaseModel):
    name: str
    kind: str
    required: bool
    default: Any = None
    annotation: str


class CatalogDetail(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    name: str
    category: str
    description: str
    schema_: dict[str, Any] = Field(alias="schema")
    parameters: list[CatalogParameter] = Field(default_factory=list)


class DataSummary(ProjectSummary):
    metadata_keys: list[str]
    specimen_metadata_count: int
    column_metadata_count: int


class ProjectList(TypedDict):
    projects: list[dict[str, Any]]


class ProjectValidation(TypedDict):
    valid: bool
    hash: str
    summary: ProjectSummary


class ProjectCreated(ProjectSummary):
    hash: str


class SnapshotWork(TypedDict):
    working_snapshot_id: str
    path: str


class JobSubmitted(TypedDict):
    job_id: str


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


class RunSummary(TypedDict):
    run_id: str
    analysis: str
    status: str
    summary: str
    warnings: list[str]
    error: dict[str, Any] | None


class ResultRead(RunSummary):
    resource: str


class ArtifactRead(TypedDict):
    path: str
    sha256: str
    resource: str


class RunList(TypedDict):
    items: list[RunSummary]
    total: int
    limit: int
    offset: int
    next_offset: int | None


class RootsList(TypedDict):
    roots: list[dict[str, Any]]


class PlanResult(TypedDict):
    plan: str
    model: str
    stop_reason: str | None


def _package_version() -> str:
    try:
        return version("paleoast")
    except PackageNotFoundError:
        return "unknown"


class _LazyCatalogService:
    """Defer built-in analysis discovery until catalog data is requested."""

    def __init__(self) -> None:
        self._service: CatalogService | None = None
        self._lock = threading.Lock()

    def _get(self) -> CatalogService:
        with self._lock:
            if self._service is None:
                self._service = CatalogService()
            return self._service

    def list(self) -> list[dict[str, Any]]:
        return self._get().list()

    def describe(self, name: str) -> dict[str, Any]:
        return self._get().describe(name)


class _ProjectJobManagers:
    """Route job operations to the manager bound to the active project."""

    def __init__(self, project_resolver: Callable[[], Path]) -> None:
        self._project_resolver = project_resolver
        self._managers: dict[Path, JobManager] = {}
        self._lock = threading.RLock()
        self._closed = False

    def _manager(self) -> JobManager:
        project_root = self._project_resolver().resolve()
        with self._lock:
            if self._closed:
                raise AgentError("job_manager_closed", "Job manager is closed")
            manager = self._managers.get(project_root)
            if manager is None:
                manager = JobManager(project_root)
                self._managers[project_root] = manager
            return manager

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager(), name)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            managers = tuple(self._managers.values())
            self._managers.clear()
        first_error: BaseException | None = None
        for manager in managers:
            try:
                manager.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def _tool_io_error(exc: OSError) -> AgentError:
    if isinstance(exc, PermissionError):
        return AgentError("permission_denied", "Filesystem permission denied")
    return AgentError("io_error", str(exc) or "IO operation failed")


def _tool_error(exc: AgentError) -> Any:
    """Build the MCP tool-execution error that carries the typed payload.

    MCP separates protocol errors (JSON-RPC error) from tool execution
    errors (isError true).  A rejected parameter, a missing project, or a
    failed analysis is the latter: the model must see a failed call so it can
    correct the arguments instead of reading a successful result that happens
    to contain an error key.  The canonical JSON stays in the message so
    clients that only render text still expose code/details.
    """

    from mcp.server.fastmcp.exceptions import ToolError

    return ToolError(dumps_canonical(exc.to_dict()))


def _project_aware_tool(func: Callable[..., Any], scopes: tuple[str, ...]) -> Callable[..., Any]:
    from .auth import InsufficientScopeError, enforce_scopes

    guarded = enforce_scopes(scopes)(func) if scopes else func
    signature = inspect.signature(guarded, eval_str=True)
    parameters = list(signature.parameters.values())
    if "project_id" not in signature.parameters:
        parameters.append(
            inspect.Parameter("project_id", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | None)
        )
    signature = signature.replace(parameters=parameters)

    def select_project(kwargs: dict[str, Any]) -> tuple[str | None, Any]:
        project_id = kwargs.pop("project_id", None)
        current = _CURRENT_PROJECT_ID.get()
        return project_id if project_id is not None else current, _CURRENT_PROJECT_ID.set(
            project_id if project_id is not None else current
        )

    if inspect.iscoroutinefunction(guarded):

        @functools.wraps(guarded)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            _, token = select_project(kwargs)
            try:
                return await guarded(*args, **kwargs)
            except AgentError as exc:
                raise _tool_error(exc) from exc
            except InsufficientScopeError:
                raise _tool_error(AgentError("insufficient_scope", "Required OIDC scopes are missing")) from None
            except OSError as exc:
                raise _tool_error(_tool_io_error(exc)) from exc
            finally:
                _CURRENT_PROJECT_ID.reset(token)

        async_wrapper.__signature__ = signature  # type: ignore[attr-defined]
        async_wrapper.__annotations__ = {
            name: parameter.annotation
            for name, parameter in signature.parameters.items()
            if parameter.annotation is not inspect.Parameter.empty
        }
        if signature.return_annotation is not inspect.Signature.empty:
            async_wrapper.__annotations__["return"] = signature.return_annotation
        return async_wrapper

    @functools.wraps(guarded)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _, token = select_project(kwargs)
        try:
            return guarded(*args, **kwargs)
        except AgentError as exc:
            raise _tool_error(exc) from exc
        except InsufficientScopeError:
            raise _tool_error(AgentError("insufficient_scope", "Required OIDC scopes are missing")) from None
        except OSError as exc:
            raise _tool_error(_tool_io_error(exc)) from exc
        finally:
            _CURRENT_PROJECT_ID.reset(token)

    wrapper.__signature__ = signature  # type: ignore[attr-defined]
    wrapper.__annotations__ = {
        name: parameter.annotation
        for name, parameter in signature.parameters.items()
        if parameter.annotation is not inspect.Parameter.empty
    }
    if signature.return_annotation is not inspect.Signature.empty:
        wrapper.__annotations__["return"] = signature.return_annotation
    return wrapper


def _install_project_aware_tools(server: Any, tool_scopes: Mapping[str, Any]) -> None:
    from mcp.server.fastmcp.tools.base import Tool

    for name, tool in tuple(server._tool_manager._tools.items()):
        configured = tool_scopes.get(name, ())
        scopes = (configured,) if isinstance(configured, str) else tuple(configured)
        wrapped = _project_aware_tool(tool.fn, scopes)
        server._tool_manager._tools[name] = Tool.from_function(
            wrapped,
            name=tool.name,
            title=tool.title,
            description=tool.description,
            annotations=tool.annotations,
            icons=tool.icons,
            meta=tool.meta,
        )


def _pagination(limit: int, offset: int) -> tuple[int, int]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_PAGE_SIZE:
        raise AgentError("invalid_limit", f"limit must be an integer between 1 and {_MAX_PAGE_SIZE}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise AgentError("invalid_offset", "offset must be an integer greater than or equal to 0")
    return limit, offset


def _reject_multiple_hardlinks(path: Path) -> None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return
    except PermissionError:
        raise
    except OSError as exc:
        raise AgentError("resource_io_error", str(exc) or "Resource could not be read") from exc
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise AgentError("path_escape", "Files with multiple hard links are not allowed")


def _checked_project_file(root: Path, relative: str | Path) -> Path:
    target = checked_project_path(root, relative)
    _reject_multiple_hardlinks(target)
    return target


def _open_checked_file(path: Path, *, max_bytes: int | None = _MAX_RESOURCE_BYTES) -> BinaryIO:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        raise
    except PermissionError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise AgentError("path_escape", "Resource paths must not contain symbolic links") from exc
        raise AgentError("resource_io_error", str(exc) or "Resource could not be read") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AgentError("path_escape", "Resource must be a regular file with exactly one hard link")
        if max_bytes is not None and info.st_size > max_bytes:
            raise AgentError("resource_too_large", "Resource exceeds the 16 MiB inline limit")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def _read_bounded(stream: BinaryIO, limit: int) -> bytes:
    chunks: list[bytes] = []
    remaining = limit + 1
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    if len(data) > limit:
        raise AgentError("resource_too_large", "Resource exceeds the 16 MiB inline limit")
    return data


def _checked_resource_bytes(path: Path) -> bytes:
    try:
        with _open_checked_file(path) as stream:
            return _read_bounded(stream, _MAX_RESOURCE_BYTES)
    except FileNotFoundError as exc:
        raise AgentError("artifact_not_found", "Artifact does not exist") from exc
    except OSError as exc:
        raise AgentError("resource_io_error", str(exc) or "Resource could not be read") from exc


def _checked_file_hash(path: Path) -> str:
    try:
        with _open_checked_file(path, max_bytes=None) as stream:
            digest = hashlib.sha256()
            while chunk := stream.read(64 * 1024):
                digest.update(chunk)
            return digest.hexdigest()
    except FileNotFoundError as exc:
        raise AgentError("artifact_not_found", "Artifact does not exist") from exc
    except PermissionError:
        raise
    except OSError as exc:
        raise AgentError("resource_io_error", str(exc) or "Resource could not be read") from exc


def _checked_run_id(value: str) -> str:
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value) or value in {".", ".."}:
        raise AgentError("invalid_identifier", "Invalid run identifier")
    return value


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name != "nt":
        return False
    return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _checked_run_result_path(root: Path, path: Path) -> Path:
    relative = Path("results") / path.name
    target = checked_project_path(root, relative)
    current = root
    for part in (None, *relative.parts):
        if part is not None:
            current = current / part
        if _is_reparse_point(current):
            raise AgentError("path_escape", "Run result paths must not contain symbolic links or reparse points")
    _reject_multiple_hardlinks(target)
    return target


def _snapshot_root(project_root: Path, snapshot_id: str) -> Path:
    identifier = checked_identifier(snapshot_id)
    snapshot_root = checked_project_path(project_root, Path("snapshots") / identifier)
    if not snapshot_root.is_dir():
        raise AgentError("snapshot_not_found", f"Unknown snapshot: {identifier}")
    return snapshot_root


class _ResourceBudget:
    __slots__ = ("output_remaining", "read_remaining")

    def __init__(self) -> None:
        self.read_remaining = _MAX_RESOURCE_BYTES
        self.output_remaining = _MAX_RESOURCE_BYTES - 2

    def consume_read(self, size: int) -> None:
        if size > self.read_remaining:
            raise AgentError("resource_too_large", "Resource exceeds the 16 MiB inline limit")
        self.read_remaining -= size

    def consume_output(self, size: int) -> None:
        if size > self.output_remaining:
            raise AgentError("resource_too_large", "Resource exceeds the 16 MiB inline limit")
        self.output_remaining -= size


def _read_checked_text(path: Path, *, budget: _ResourceBudget | None = None) -> str:
    limit = budget.read_remaining if budget is not None else _MAX_RESOURCE_BYTES
    with _open_checked_file(path, max_bytes=limit) as stream:
        data = _read_bounded(stream, limit)
    if budget is not None:
        budget.consume_read(len(data))
    return data.decode("utf-8")


def _result_record(path: Path, *, budget: _ResourceBudget | None = None) -> Any:
    try:
        text = _read_checked_text(path, budget=budget)
    except FileNotFoundError:
        raise
    except PermissionError:
        raise
    except UnicodeDecodeError as exc:
        raise AgentError("invalid_run_record", "Run result is not valid UTF-8") from exc
    except OSError as exc:
        raise AgentError("resource_io_error", str(exc) or "Resource could not be read") from exc
    try:
        return loads_strict(text)
    except AgentError as exc:
        if exc.code == "invalid_json":
            raise AgentError("invalid_run_record", "Run result is not valid JSON") from exc
        raise


def _read_result(snapshot_root: Path, run_id: str) -> dict[str, Any]:
    identifier = _checked_run_id(run_id)
    target = _checked_run_result_path(snapshot_root, Path(f"{identifier}.json"))
    try:
        record = _result_record(target)
    except FileNotFoundError as exc:
        raise AgentError("result_not_found", f"Unknown run: {identifier}") from exc
    if not isinstance(record, dict) or record.get("run_id") != identifier:
        raise AgentError("result_mismatch", "Stored run identifier does not match the requested run")
    return record


def _bounded_json_resource(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text.encode("utf-8")) > _MAX_RESOURCE_BYTES:
        raise AgentError("resource_too_large", "Resource exceeds the 16 MiB inline limit")
    return text


def _bounded_result_records(root: Path, *, summaries: bool) -> str:
    paths = sorted((root / "results").glob("*.json"))
    if len(paths) > _MAX_RESOURCE_ITEMS:
        raise AgentError("resource_too_large", "Use the run_list tool to paginate more than 100 runs")
    budget = _ResourceBudget()
    parts: list[str] = []
    for path in paths:
        target = _checked_run_result_path(root, path)
        record = _result_record(target, budget=budget)
        if summaries:
            value = _result_summary(record) if isinstance(record, dict) else {"error": "invalid_run_record"}
        else:
            value = record
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        budget.consume_output(len(text.encode("utf-8")) + (1 if parts else 0))
        parts.append(text)
    return "[" + ",".join(parts) + "]"


def _result_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {field: record.get(field) for field in _RESULT_SUMMARY_FIELDS}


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


def build_server(
    project_root: Path | None,
    *,
    allow_create: bool = False,
    http_config: HttpTransportConfig | None = None,
    project_resolver: Callable[[str | None], Path | str] | None = None,
    project_lister: Callable[[], Mapping[str, Any]] | None = None,
    operations_config: Mapping[str, Any] | None = None,
    protocol_extras: bool = True,
    read_only: bool = False,
    profile: str = "full",
) -> FastMCP:
    if profile != "full" and profile not in PROFILE_TOOLS:
        raise AgentError("invalid_profile", f"Unknown tool profile: {profile}")

    from mcp.server.fastmcp import FastMCP
    from mcp.types import ResourceLink, TextContent, ToolAnnotations

    root = Path(project_root).resolve() if project_root is not None else None
    server = FastMCP(
        "PaleoAST Agent",
        instructions=(
            "Analyze a PaleoAST project through typed tools. Workflow: project_inspect -> "
            "catalog_describe -> snapshot_create -> snapshot_work -> analysis_run -> "
            "analysis_run_wait -> result_read -> patch_create -> patch_preview -> "
            "patch_request_apply -> approval_status. Never edit project files directly. "
            "Project data may be sent to the model provider; local stdio is not a sandbox. "
            "Apply and rollback only request GUI approval; report applied only when "
            "approval_status says applied."
        ),
        **(http_config.fastmcp_kwargs() if http_config is not None else {}),
    )
    low_level = getattr(server, "_mcp_server", None)
    if low_level is not None:
        low_level.version = _package_version()
    tool_scopes = dict((operations_config or {}).get("tool_scopes", {}))
    if project_lister is None and project_resolver is not None:
        project_lister = getattr(project_resolver, "list_projects", None)

    def resolve_project(project_id: str | None = None) -> Path:
        selected = project_id if project_id is not None else _CURRENT_PROJECT_ID.get()
        if project_resolver is None:
            if root is None:
                raise AgentError("project_required", "A project root is required")
            if selected not in (None, "default"):
                raise AgentError("project_not_found", f"Unknown project: {selected}")
            return root
        return Path(project_resolver(selected)).resolve()

    def list_projects() -> dict[str, Any]:
        if project_lister is not None:
            return dict(project_lister())
        if project_resolver is not None:
            return {"projects": []}
        if root is None:
            return {"projects": []}
        try:
            name = ProjectStore(resolve_project()).summary()["name"]
        except (AgentError, OSError):
            name = root.name
        return {"projects": [{"project_id": "default", "root": root.as_posix(), "name": name}]}

    def snapshot_resource_uri(path: str) -> str:
        project_id = _CURRENT_PROJECT_ID.get()
        if project_resolver is not None and project_id is not None:
            return f"paleoast://projects/{quote(project_id, safe='')}/snapshot/{path}"
        return f"paleoast://snapshot/{path}"

    jobs = _ProjectJobManagers(resolve_project)
    catalog_service = _LazyCatalogService()

    def tool(*, read_only: bool = False, destructive: bool = False, idempotent: bool = False):
        def decorate(func):
            return server.tool(
                annotations=ToolAnnotations(
                    readOnlyHint=read_only,
                    destructiveHint=destructive,
                    idempotentHint=idempotent,
                    openWorldHint=False,
                )
            )(func)

        return decorate

    def audited(name: str, *, requires_project: bool = True):
        def decorate(func):
            @functools.wraps(func)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                # The MCP SDK calls a plain (non-coroutine) tool function on the
                # event-loop thread: ``FuncMetadata.call_fn_with_arg_validation``
                # is ``return fn(**arguments)``, with no ``to_thread``.  A slow
                # ``artifact_read`` therefore stalled every other request and the
                # keepalive for its whole duration.  ``to_thread`` copies the
                # current context, so ``resolve_project()`` still sees the
                # caller's contextvars.
                try:
                    if not requires_project:
                        return func(*args, **kwargs)
                    return await asyncio.to_thread(
                        audited_call, resolve_project(), name, "agent", func, *args, **kwargs
                    )
                except AgentError as exc:
                    raise _tool_error(exc) from exc

            return wrapper

        return decorate

    def resource_errors(func):
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except AgentError as exc:
                raise ValueError(dumps_canonical(exc.to_dict())) from exc
            except OSError as exc:
                error = AgentError("resource_io_error", str(exc) or "Resource could not be read")
                raise ValueError(dumps_canonical(error.to_dict())) from exc

        return wrapper

    if project_resolver is not None:

        @tool(read_only=True)
        async def project_list() -> ProjectList:
            """List projects available to this MCP server."""
            # Directory scanning is I/O; keep it off the event loop for the same
            # reason the audited tools run in a worker thread.
            return await asyncio.to_thread(list_projects)

    @tool(read_only=True)
    @audited("project_inspect")
    def project_inspect() -> ProjectSummary:
        """Return a compact project summary without exposing the full matrix.

        When to use: confirm the bound project, its shape, revision, and run count before any analysis.
        When not to use: to read matrix values or metadata details; read the project resources or data_summary instead.
        Example: call with no arguments to confirm the project is bound.
        """
        return ProjectStore(resolve_project()).summary()

    @tool()
    @audited("project_create")
    def project_create(name: str, matrix: dict[str, Any]) -> ProjectCreated:
        """Create a project from a PaleoAST matrix payload when the server was started with --allow-create."""
        if not allow_create:
            raise AgentError("project_creation_disabled", "Project creation requires --allow-create")
        store = ProjectStore(resolve_project())
        store.create(name, decode_matrix(matrix))
        return cast(ProjectCreated, {**store.summary(), "hash": store.hash()})

    @tool(read_only=True)
    @audited("project_validate")
    def project_validate() -> ProjectValidation:
        """Validate the bound project and return its content hash and summary."""
        store = ProjectStore(resolve_project())
        return cast(ProjectValidation, {"valid": True, "hash": store.hash(), "summary": store.summary()})

    @tool(read_only=True)
    @audited("data_summary")
    def data_summary() -> DataSummary:
        """Return project shape plus metadata counts without returning raw matrix values.

        When to use: check dimensions and how many specimens or columns carry metadata.
        When not to use: to fetch the matrix itself; read the project/data resource instead.
        Example: call with no arguments after project_inspect to plan an analysis.
        """
        store = ProjectStore(resolve_project())
        project = store.load()
        return cast(
            DataSummary,
            {
                **store.summary(project),
                "metadata_keys": sorted(project.matrix.metadata),
                "specimen_metadata_count": sum(bool(metadata) for metadata in project.matrix.specimen_metadata),
                "column_metadata_count": project.matrix.n_variables,
            },
        )

    @tool(read_only=True)
    @audited("catalog_list", requires_project=False)
    def catalog_list() -> list[CatalogEntry]:
        """List available PaleoAST analyses with categories and descriptions."""
        return catalog_service.list()

    @tool(read_only=True)
    @audited("catalog_describe", requires_project=False)
    def catalog_describe(name: str) -> CatalogDetail:
        """Describe an analysis, including a JSON Schema for its parameters.

        When to use: before analysis_run to learn the required parameter names and types.
        When not to use: to list analyses; use catalog_list for names and categories.
        Example: describe "pca" to see its parameter schema, then run it.
        """
        return catalog_service.describe(name)

    @tool()
    @audited("snapshot_create")
    def snapshot_create(snapshot_id: str) -> dict[str, Any]:
        """Create an immutable base snapshot of the bound project.

        When to use: capture a stable baseline before any analysis or working copy.
        When not to use: to edit or run analysis; snapshot_work creates the writable copy.
        Example: create "base_001", then snapshot_work from it.
        """
        return SnapshotService(ProjectStore(resolve_project())).create(snapshot_id)

    @tool()
    @audited("snapshot_work")
    def snapshot_work(base_snapshot_id: str, working_snapshot_id: str) -> SnapshotWork:
        """Create a working snapshot from an immutable base snapshot."""
        path = SnapshotService(ProjectStore(resolve_project())).create_working_copy(
            base_snapshot_id, working_snapshot_id
        )
        return {"working_snapshot_id": working_snapshot_id, "path": str(path)}

    @tool()
    @audited("analysis_run")
    def analysis_run(
        working_snapshot_id: str,
        analysis: str,
        params: dict[str, Any],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> JobSubmitted:
        """Start one typed analysis job; call catalog_describe first for the parameter JSON Schema.

        When to use: run a named PaleoAST analysis on a working snapshot in the background.
        When not to use: for multi-step recipes; use workflow_run, or read results with result_read.
        Example: run "pca" with params {} on "agent_001" and poll job_status.
        """
        return {"job_id": jobs.submit(working_snapshot_id, analysis, params, seed, timeout_s=timeout_s)}

    @tool()
    @audited("workflow_run")
    def workflow_run(
        working_snapshot_id: str,
        steps: list[dict[str, Any]],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> JobSubmitted:
        """Start a data-only workflow recipe and return a job identifier."""
        return {"job_id": jobs.submit_workflow(working_snapshot_id, steps, seed, timeout_s=timeout_s)}

    @tool(read_only=True)
    @audited("job_status")
    def job_status(job_id: str) -> JobStatus:
        """Return compact status, progress, and result summaries for a job.

        When to use: poll a job_id from analysis_run or workflow_run until it reaches a terminal state.
        When not to use: to fetch full result data; use result_read once the job succeeds.
        Example: poll "job_id" until status is "succeeded" or "failed".
        """
        return _compact_job_status(jobs.status(job_id))

    @tool(destructive=True)
    @audited("job_cancel")
    def job_cancel(job_id: str) -> dict[str, Any]:
        """Request cancellation of a running job and return its resulting status."""
        return _compact_job_status(jobs.cancel(job_id))

    @tool(read_only=True)
    @audited("job_list")
    def job_list(limit: int = 20, offset: int = 0) -> dict[str, Any]:
        """List persisted jobs with bounded pagination."""
        return jobs.list(limit=limit, offset=offset)

    @tool(read_only=True)
    @audited("run_list")
    def run_list(working_snapshot_id: str | None = None, limit: int = 20, offset: int = 0) -> RunList:
        """List compact run records for the project or a working snapshot with pagination."""
        limit, offset = _pagination(limit, offset)
        project_root = resolve_project()
        result_root = project_root if working_snapshot_id is None else _snapshot_root(project_root, working_snapshot_id)
        paths = sorted((result_root / "results").glob("*.json"))
        items = []
        for path in paths[offset : offset + limit]:
            target = _checked_run_result_path(result_root, path)
            try:
                record = _result_record(target)
            except FileNotFoundError as exc:
                raise AgentError("invalid_run_record", f"Run result could not be read: {path.name}") from exc
            except AgentError as exc:
                if exc.code == "resource_io_error":
                    raise AgentError("invalid_run_record", f"Run result could not be read: {path.name}") from exc
                raise
            if isinstance(record, dict):
                items.append(_result_summary(record))
            else:
                # Keep the list item inside the RunSummary schema.  A bare
                # {"error": ...} here made the whole tool fail output
                # validation instead of reporting the bad record.
                items.append(
                    {
                        "run_id": path.stem,
                        "analysis": "unknown",
                        "status": "invalid",
                        "summary": "Invalid run record",
                        "warnings": [],
                        "error": {
                            "code": "invalid_run_record",
                            "message": "Stored run record is not an object",
                        },
                    }
                )
        total = len(paths)
        return cast(
            RunList,
            {
                "items": items,
                "total": total,
                "limit": limit,
                "offset": offset,
                "next_offset": offset + limit if offset + limit < total else None,
            },
        )

    @tool(read_only=True)
    @audited("artifact_read")
    def artifact_read(working_snapshot_id: str, path: str) -> ArtifactRead:
        """Return an artifact descriptor and MCP resource URI without inlining file bytes."""
        snapshot_root = _snapshot_root(resolve_project(), working_snapshot_id)
        relative = safe_relative_path(path)
        target = _checked_project_file(snapshot_root, relative)
        if not target.is_file():
            raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}")
        return {
            "path": relative.as_posix(),
            "sha256": _checked_file_hash(target),
            "resource": snapshot_resource_uri(f"{working_snapshot_id}/artifact/{quote(relative.as_posix(), safe='')}"),
        }

    @tool(read_only=True)
    @audited("result_read")
    def result_read(working_snapshot_id: str, run_id: str) -> ResultRead:
        """Return a compact run record and the URI of its full result resource.

        When to use: read a finished run summary and locate its full result resource.
        When not to use: to start analysis; use analysis_run, or read artifacts with artifact_read.
        Example: read run "run_001" from working snapshot "agent_001".
        """
        snapshot_root = _snapshot_root(resolve_project(), working_snapshot_id)
        record = _read_result(snapshot_root, run_id)
        return cast(
            ResultRead,
            {
                **_result_summary(record),
                "resource": snapshot_resource_uri(f"{working_snapshot_id}/result/{run_id}"),
            },
        )

    @tool(read_only=True)
    @audited("artifact_link")
    def artifact_link(working_snapshot_id: str, path: str):
        """Return a text summary and an MCP resource link for a snapshot artifact."""
        snapshot_root = _snapshot_root(resolve_project(), working_snapshot_id)
        relative = safe_relative_path(path)
        target = _checked_project_file(snapshot_root, relative)
        if not target.is_file():
            raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}")
        uri = snapshot_resource_uri(f"{working_snapshot_id}/artifact/{quote(relative.as_posix(), safe='')}")
        summary = {"path": relative.as_posix(), "sha256": _checked_file_hash(target)}
        return [
            TextContent(type="text", text=dumps_canonical(summary)),
            ResourceLink(
                type="resource_link",
                uri=uri,
                name=relative.as_posix(),
                mimeType="application/octet-stream",
            ),
        ]

    @tool(read_only=True)
    @audited("result_link")
    def result_link(working_snapshot_id: str, run_id: str):
        """Return a compact run summary and an MCP resource link for a stored result."""
        snapshot_root = _snapshot_root(resolve_project(), working_snapshot_id)
        try:
            record = _read_result(snapshot_root, run_id)
        except FileNotFoundError as exc:
            raise AgentError("result_not_found", f"Unknown run: {run_id}") from exc
        uri = snapshot_resource_uri(f"{working_snapshot_id}/result/{run_id}")
        return [
            TextContent(type="text", text=dumps_canonical(_result_summary(record))),
            ResourceLink(type="resource_link", uri=uri, name=run_id, mimeType="application/json"),
        ]

    @tool()
    @audited("patch_create")
    def patch_create(base_snapshot_id: str, working_snapshot_id: str, patch_id: str) -> dict[str, Any]:
        """Create a hashed patch describing differences between two snapshots."""
        return PatchService.create(resolve_project(), base_snapshot_id, working_snapshot_id, patch_id)

    @tool(read_only=True)
    @audited("patch_preview")
    def patch_preview(patch_id: str) -> dict[str, Any]:
        """Preview patch operations, hashes, run summaries, figures, and warnings.

        When to use: review exactly what a patch will change before requesting approval.
        When not to use: to apply the patch; use patch_request_apply after the GUI shows the preview.
        Example: preview "patch_001" and inspect its operations and warnings.
        """
        return PatchService.preview(resolve_project(), patch_id)

    @tool(destructive=True)
    @audited("patch_request_apply")
    def patch_request_apply(patch_id: str) -> dict[str, Any]:
        """Ask the running GUI Bridge for human approval before applying a patch.

        When to use: after the user has reviewed patch_preview and wants the patch applied.
        When not to use: to apply a patch automatically; a person must approve in the GUI.
        Example: request approval for "patch_001", then poll approval_status.
        """
        return BridgeClient(resolve_project()).request("request_apply_patch", {"patch_id": patch_id})

    @tool(destructive=True)
    @audited("patch_request_rollback")
    def patch_request_rollback(patch_id: str) -> dict[str, Any]:
        """Ask the running GUI Bridge for human approval before rolling back a patch."""
        return BridgeClient(resolve_project()).request("request_rollback_patch", {"patch_id": patch_id})

    @tool(read_only=True)
    @audited("approval_status")
    def approval_status(approval_id: str) -> dict[str, Any]:
        """Poll the GUI Bridge for the current human approval decision."""
        return BridgeClient(resolve_project()).request("approval_status", {"approval_id": approval_id})

    def project_summary_data(project_root: Path) -> str:
        return json.dumps(ProjectStore(project_root).summary(), ensure_ascii=False, sort_keys=True)

    def project_schema_data(project_root: Path) -> str:
        project = ProjectStore(project_root).load()
        return json.dumps(
            {
                "row_labels": project.matrix.row_labels,
                "col_labels": project.matrix.col_labels,
                "metadata": project.matrix.metadata,
                "specimen_metadata": project.matrix.specimen_metadata,
                "column_metadata": [
                    project.matrix.get_column_metadata(index) for index in range(project.matrix.n_variables)
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def project_data_data(project_root: Path) -> str:
        project = ProjectStore(project_root).load()
        matrix_relative = project.manifest["current_state"].get("matrix", "data/matrix.json")
        return _checked_resource_bytes(_checked_project_file(project_root, matrix_relative)).decode("utf-8")

    def project_runs_data(project_root: Path) -> str:
        return _bounded_result_records(project_root, summaries=False)

    def snapshot_results_data(project_root: Path, snapshot_id: str) -> str:
        snapshot_root = _snapshot_root(project_root, snapshot_id)
        return _bounded_result_records(snapshot_root, summaries=True)

    def snapshot_result_data(project_root: Path, snapshot_id: str, run_id: str) -> str:
        record = _read_result(_snapshot_root(project_root, snapshot_id), run_id)
        return _bounded_json_resource(record)

    def snapshot_artifact_data(project_root: Path, snapshot_id: str, artifact_path: str) -> bytes:
        snapshot_root = _snapshot_root(project_root, snapshot_id)
        relative = safe_relative_path(unquote(artifact_path))
        target = _checked_project_file(snapshot_root, relative)
        try:
            return _checked_resource_bytes(target)
        except FileNotFoundError as exc:
            raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}") from exc

    @server.resource("paleoast://project/summary")
    @resource_errors
    def project_summary() -> str:
        return project_summary_data(resolve_project())

    @server.resource("paleoast://projects/{project_id}/project/summary")
    @resource_errors
    def project_summary_alias(project_id: str) -> str:
        return project_summary_data(resolve_project(project_id))

    @server.resource("paleoast://project/schema")
    @resource_errors
    def project_schema() -> str:
        return project_schema_data(resolve_project())

    @server.resource("paleoast://projects/{project_id}/project/schema")
    @resource_errors
    def project_schema_alias(project_id: str) -> str:
        return project_schema_data(resolve_project(project_id))

    @server.resource("paleoast://project/data")
    @resource_errors
    def project_data() -> str:
        return project_data_data(resolve_project())

    @server.resource("paleoast://projects/{project_id}/project/data")
    @resource_errors
    def project_data_alias(project_id: str) -> str:
        return project_data_data(resolve_project(project_id))

    @server.resource("paleoast://project/runs")
    @resource_errors
    def project_runs() -> str:
        return project_runs_data(resolve_project())

    @server.resource("paleoast://projects/{project_id}/project/runs")
    @resource_errors
    def project_runs_alias(project_id: str) -> str:
        return project_runs_data(resolve_project(project_id))

    @server.resource("paleoast://snapshot/{snapshot_id}/results")
    @resource_errors
    def snapshot_results(snapshot_id: str) -> str:
        return snapshot_results_data(resolve_project(), snapshot_id)

    @server.resource("paleoast://projects/{project_id}/snapshot/{snapshot_id}/results")
    @resource_errors
    def snapshot_results_alias(project_id: str, snapshot_id: str) -> str:
        return snapshot_results_data(resolve_project(project_id), snapshot_id)

    @server.resource("paleoast://snapshot/{snapshot_id}/result/{run_id}")
    @resource_errors
    def snapshot_result(snapshot_id: str, run_id: str) -> str:
        return snapshot_result_data(resolve_project(), snapshot_id, run_id)

    @server.resource("paleoast://projects/{project_id}/snapshot/{snapshot_id}/result/{run_id}")
    @resource_errors
    def snapshot_result_alias(project_id: str, snapshot_id: str, run_id: str) -> str:
        return snapshot_result_data(resolve_project(project_id), snapshot_id, run_id)

    @server.resource("paleoast://snapshot/{snapshot_id}/artifact/{artifact_path}")
    @resource_errors
    def snapshot_artifact(snapshot_id: str, artifact_path: str) -> bytes:
        return snapshot_artifact_data(resolve_project(), snapshot_id, artifact_path)

    @server.resource("paleoast://projects/{project_id}/snapshot/{snapshot_id}/artifact/{artifact_path}")
    @resource_errors
    def snapshot_artifact_alias(project_id: str, snapshot_id: str, artifact_path: str) -> bytes:
        return snapshot_artifact_data(resolve_project(project_id), snapshot_id, artifact_path)

    if protocol_extras:
        from .protocol_extras import register_protocol_extras

        register_protocol_extras(server, catalog_service, jobs, lambda: resolve_project())

    _install_project_aware_tools(server, tool_scopes)
    if profile != "full":
        allowed = PROFILE_TOOLS[profile]
        for name in tuple(server._tool_manager._tools):
            if name not in allowed:
                server._tool_manager._tools.pop(name, None)
    if read_only:
        for name, tool in tuple(server._tool_manager._tools.items()):
            annotations = tool.annotations
            if annotations is None or not annotations.readOnlyHint:
                server._tool_manager._tools.pop(name, None)
    server._paleoast_jobs = jobs
    server._paleoast_project_resolver = resolve_project
    server._paleoast_tool_scopes = tool_scopes
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paleoast-agent-mcp", description="PaleoAST MCP adapter")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project", type=Path, help="Single project root")
    source.add_argument("--registry", type=Path, help="Project registry JSON file")
    parser.add_argument("--default-project", help="Default project identifier when using --registry")
    parser.add_argument("--allow-create", action="store_true", help="Allow project_create in an empty project root")
    parser.add_argument("--transport", choices=("stdio", "streamable-http", "sse"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP listen host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP listen port")
    parser.add_argument(
        "--auth-token", default=os.environ.get("PALEOAST_MCP_TOKEN"), help="Bearer token for HTTP transports"
    )
    parser.add_argument("--allowed-host", action="append", default=[], help="Allowed Host header value; repeatable")
    parser.add_argument("--allowed-origin", action="append", default=[], help="Allowed Origin header value; repeatable")
    parser.add_argument("--public-url", help="Public HTTP(S) URL clients use to reach this MCP server")
    parser.add_argument("--trusted-proxy", action="append", default=[], help="Trusted proxy IP or CIDR; repeatable")
    parser.add_argument("--oidc-issuer", help="OIDC issuer URL for HTTP transports")
    parser.add_argument("--oidc-audience", help="Expected OIDC audience for HTTP transports")
    parser.add_argument("--oidc-scope", action="append", default=[], help="Required OIDC scope; repeatable")
    parser.add_argument("--tls-cert", type=Path, help="TLS certificate file for HTTP transports")
    parser.add_argument("--tls-key", type=Path, help="TLS private key file for HTTP transports")
    parser.add_argument("--rate-limit", type=int, help="HTTP requests per minute per client IP")
    parser.add_argument("--rate-limit-burst", type=int, help="HTTP token bucket burst size")
    parser.add_argument("--metrics-path", default="/metrics", help="HTTP metrics route")
    parser.add_argument("--read-only", action="store_true", help="Expose only read-only tools")
    parser.add_argument(
        "--profile",
        default="full",
        help="Tool profile to expose: core, analysis, or full (default: full)",
    )
    args = parser.parse_args(argv)
    if args.default_project is not None and args.registry is None:
        parser.error("--default-project requires --registry")

    root = args.project or Path.cwd()
    project_resolver = None
    project_lister = None
    if args.registry is not None:
        registry = ProjectRegistry(args.registry)

        def resolve_registered_project(project_id: str | None = None) -> Path:
            selected = project_id or args.default_project
            if selected is None:
                raise AgentError("project_required", "project_id is required unless --default-project is set")
            return registry.resolve(selected)

        if args.default_project is not None:
            registry.resolve(args.default_project)
        project_resolver = resolve_registered_project
        project_lister = registry.list
    elif (root.exists() and any(root.iterdir())) or not args.allow_create:
        ProjectStore(root).load()

    http_config = None
    if args.transport != "stdio":
        http_options: dict[str, Any] = {
            "host": args.host,
            "port": args.port,
            "token": args.auth_token,
            "allowed_hosts": tuple(args.allowed_host),
            "allowed_origins": tuple(args.allowed_origin),
            "public_url": args.public_url,
            "tls_cert": args.tls_cert,
            "tls_key": args.tls_key,
            "oidc_issuer": args.oidc_issuer,
            "oidc_audience": args.oidc_audience,
            "oidc_scopes": tuple(args.oidc_scope),
            "rate_limit_per_minute": args.rate_limit,
            "rate_limit_burst": args.rate_limit_burst,
            "metrics_path": args.metrics_path,
        }
        if args.trusted_proxy:
            http_options["trusted_proxies"] = tuple(args.trusted_proxy)
        http_config = HttpTransportConfig(**http_options)
        try:
            http_config.validate()
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    build_options: dict[str, Any] = {
        "allow_create": args.allow_create,
        "http_config": http_config,
        "read_only": args.read_only,
        "profile": args.profile,
    }
    if project_resolver is not None:
        build_options["project_resolver"] = project_resolver
        build_options["project_lister"] = project_lister
    try:
        server = build_server(root, **build_options)
    except ModuleNotFoundError as exc:
        if exc.name == "mcp" or (exc.name is not None and exc.name.startswith("mcp.")):
            print(
                "MCP support requires the optional agent extra; install paleoast[agent].",
                file=sys.stderr,
            )
            return 2
        raise
    except AgentError as exc:
        if exc.code == "invalid_profile":
            print(dumps_canonical(exc.to_dict()), file=sys.stderr)
            return 2
        raise
    try:
        http_app_method = "streamable_http_app" if args.transport == "streamable-http" else "sse_app"
        if args.transport == "stdio" or not callable(getattr(server, http_app_method, None)):
            server.run(transport=args.transport)
        else:
            from .http_runtime import run_http_server

            run_http_server(server, args.transport, http_config)
    finally:
        server._paleoast_jobs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
