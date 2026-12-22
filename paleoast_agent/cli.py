from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .analysis import AnalysisService
from .audit import audited_call
from .bridge_client import BridgeClient
from .catalog import CatalogService
from .errors import AgentError
from .harness import (
    CLIENT_IDS,
    DEFAULT_CLIENTS,
    PROJECT_SCOPE_CLIENTS,
    detect_clients,
    doctor,
    install,
    print_config,
    verify_client,
    verify_client_config,
)
from .job_store import JobStore
from .jobs import JobManager, _validated_seed
from .jsoncodec import loads_strict
from .matrix_codec import decode_matrix
from .patches import PatchService
from .paths import checked_project_path, safe_relative_path
from .project import ProjectStore
from .registry import ProjectRegistry
from .repro_verify import verify_run
from .reproducibility import export_environment_lock
from .snapshots import SnapshotService, checked_identifier

_ARGUMENT_ERROR_CODES = {
    "invalid_arguments",
    "invalid_json",
    "invalid_project",
    "unsupported_project_version",
    "invalid_parameters",
    "invalid_seed",
    "invalid_identifier",
    "invalid_workflow",
    "path_escape",
    "project_exists",
    "snapshot_exists",
    "analysis_not_found",
    "invalid_matrix",
    "invalid_timeout",
    "invalid_limit",
    "invalid_offset",
    "invalid_project_root",
    "invalid_project_name",
    "invalid_registry",
    "invalid_registry_path",
    "duplicate_project_root",
    "invalid_tolerance",
    "invalid_run_id",
    "invalid_manifest",
    "invalid_result",
    "invalid_job_record",
    "invalid_client",
    "invalid_scope",
    "invalid_config",
}


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise AgentError("invalid_arguments", message)


def build_parser() -> argparse.ArgumentParser:
    parser = JsonArgumentParser(prog="paleoast-agent", description="PaleoAST Agent CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    project = subparsers.add_parser("project", help="Create, import, inspect, or validate a project")
    project_sub = project.add_subparsers(dest="action", required=True)
    inspect_parser = project_sub.add_parser("inspect", help="Print a compact project summary")
    inspect_parser.add_argument("--root", type=Path, help="Project root directory")
    create_parser = project_sub.add_parser("create", help="Create a project from a PaleoAST matrix JSON file")
    create_parser.add_argument("--root", type=Path, help="New project root directory")
    create_parser.add_argument("--name", required=True, help="Project name")
    create_parser.add_argument("--matrix", type=Path, required=True, help="PaleoAST matrix JSON file")
    import_parser = project_sub.add_parser(
        "import", help="Alias for project create; name defaults to the directory name"
    )
    import_parser.add_argument("--root", type=Path, help="New project root directory")
    import_parser.add_argument("--name", default=None, help="Project name (default: root directory name)")
    import_parser.add_argument("--matrix", type=Path, required=True, help="PaleoAST matrix JSON file")
    validate_parser = project_sub.add_parser("validate", help="Validate a project and print its content hash")
    validate_parser.add_argument("--root", type=Path, help="Project root directory")

    snapshot = subparsers.add_parser("snapshot", help="Create immutable or working snapshots")
    snapshot_sub = snapshot.add_subparsers(dest="action", required=True)
    create = snapshot_sub.add_parser("create", help="Create an immutable base snapshot")
    create.add_argument("--root", type=Path, help="Project root directory")
    create.add_argument("--id", required=True, help="Snapshot identifier")
    work = snapshot_sub.add_parser("work", help="Create a working copy of a base snapshot")
    work.add_argument("--root", type=Path, help="Project root directory")
    work.add_argument("--base", required=True, help="Base snapshot identifier")
    work.add_argument("--id", required=True, help="Working snapshot identifier")

    catalog = subparsers.add_parser("catalog", help="List or describe available analyses")
    catalog_sub = catalog.add_subparsers(dest="action", required=True)
    catalog_sub.add_parser("list", help="List analysis names and categories")
    catalog_describe = catalog_sub.add_parser("describe", help="Describe an analysis and its parameter schema")
    catalog_describe.add_argument("--name", required=True, help="Analysis name")

    analysis = subparsers.add_parser("analysis", help="Run a typed analysis")
    analysis_sub = analysis.add_subparsers(dest="action", required=True)
    run = analysis_sub.add_parser("run", help="Run one analysis synchronously")
    run.add_argument("--root", type=Path, help="Project root directory")
    run.add_argument("--work", required=True, help="Working snapshot identifier")
    run.add_argument("--analysis", required=True, help="Analysis name")
    params_source = run.add_mutually_exclusive_group()
    params_source.add_argument(
        "--params", default=None, help="JSON object of analysis parameters, or '-' to read stdin"
    )
    params_source.add_argument("--params-file", type=Path, default=None, help="File holding the JSON parameters object")
    run.add_argument("--seed", type=int, default=None, help="Optional random seed")
    run.add_argument("--timeout", type=float, default=None, help="Optional positive timeout in seconds")
    run.add_argument("--compact", action="store_true", help="Return only run_id/analysis/status/summary/warnings/error")

    workflow = subparsers.add_parser("workflow", help="Run a data-only workflow recipe")
    workflow_sub = workflow.add_subparsers(dest="action", required=True)
    workflow_run = workflow_sub.add_parser("run", help="Run a workflow recipe synchronously")
    workflow_run.add_argument("--root", type=Path, help="Project root directory")
    workflow_run.add_argument("--work", required=True, help="Working snapshot identifier")
    workflow_run.add_argument("--recipe", type=Path, required=True, help="Project-relative recipe JSON path")
    workflow_run.add_argument("--seed", type=int, default=None, help="Optional random seed")
    workflow_run.add_argument("--timeout", type=float, default=None, help="Optional positive timeout in seconds")
    workflow_run.add_argument(
        "--compact", action="store_true", help="Return only run_id/analysis/status/summary/warnings/error"
    )

    job = subparsers.add_parser("job", help="Inspect or control persisted analysis jobs")
    job_sub = job.add_subparsers(dest="action", required=True)
    job_list = job_sub.add_parser("list", help="List persisted jobs with pagination")
    job_list.add_argument("--root", type=Path, help="Project root directory")
    job_list.add_argument("--limit", type=int, default=20, help="Page size (1-100)")
    job_list.add_argument("--offset", type=int, default=0, help="Page offset")
    job_status = job_sub.add_parser("status", help="Read one persisted job status")
    job_status.add_argument("--root", type=Path, help="Project root directory")
    job_status.add_argument("--id", required=True, help="Job identifier")
    job_cancel = job_sub.add_parser("cancel", help="Write a cancellation marker for a running job")
    job_cancel.add_argument("--root", type=Path, help="Project root directory")
    job_cancel.add_argument("--id", required=True, help="Job identifier")
    job_wait = job_sub.add_parser("wait", help="Wait for a persisted job to reach a terminal state")
    job_wait.add_argument("--root", type=Path, help="Project root directory")
    job_wait.add_argument("--id", required=True, help="Job identifier")
    job_wait.add_argument("--timeout", type=float, default=None, help="Optional positive wait timeout in seconds")

    patch = subparsers.add_parser("patch", help="Create, preview, or request approval for a patch")
    patch_sub = patch.add_subparsers(dest="action", required=True)
    patch_create = patch_sub.add_parser("create", help="Create a patch from two snapshots")
    patch_create.add_argument("--root", type=Path, help="Project root directory")
    patch_create.add_argument("--base", required=True, help="Base snapshot identifier")
    patch_create.add_argument("--work", required=True, help="Working snapshot identifier")
    patch_create.add_argument("--id", required=True, help="Patch identifier")
    patch_preview = patch_sub.add_parser("preview", help="Preview patch operations and run summaries")
    patch_preview.add_argument("--root", type=Path, help="Project root directory")
    patch_preview.add_argument("--id", required=True, help="Patch identifier")
    patch_apply = patch_sub.add_parser("request-apply", help="Ask the running GUI to approve applying a patch")
    patch_apply.add_argument("--root", type=Path, help="Project root directory")
    patch_apply.add_argument("--id", required=True, help="Patch identifier")
    patch_rollback = patch_sub.add_parser(
        "request-rollback", help="Ask the running GUI to approve rolling back a patch"
    )
    patch_rollback.add_argument("--root", type=Path, help="Project root directory")
    patch_rollback.add_argument("--id", required=True, help="Patch identifier")

    approval = subparsers.add_parser("approval", help="Query a GUI approval request")
    approval_sub = approval.add_subparsers(dest="action", required=True)
    approval_status = approval_sub.add_parser("status", help="Print the current approval status")
    approval_status.add_argument("--root", type=Path, help="Project root directory")
    approval_status.add_argument("--id", required=True, help="Approval identifier")
    approval_wait = approval_sub.add_parser("wait", help="Wait for a GUI approval decision")
    approval_wait.add_argument("--root", type=Path, help="Project root directory")
    approval_wait.add_argument("--id", required=True, help="Approval identifier")
    approval_wait.add_argument("--timeout", type=float, default=None, help="Optional positive wait timeout in seconds")

    run = subparsers.add_parser("run", help="List or read stored run records")
    run_sub = run.add_subparsers(dest="action", required=True)
    run_list = run_sub.add_parser("list", help="List run records with pagination")
    run_list.add_argument("--root", type=Path, help="Project root directory")
    run_list.add_argument("--limit", type=int, default=20, help="Page size (1-100)")
    run_list.add_argument("--offset", type=int, default=0, help="Page offset")
    run_read = run_sub.add_parser("read", help="Read one full run record")
    run_read.add_argument("--root", type=Path, help="Project root directory")
    run_read.add_argument("--run", required=True, help="Run identifier")
    run_read.add_argument(
        "--compact", action="store_true", help="Return only run_id/analysis/status/summary/warnings/error"
    )

    artifact = subparsers.add_parser("artifact", help="Read an artifact descriptor from a working snapshot")
    artifact_sub = artifact.add_subparsers(dest="action", required=True)
    artifact_read = artifact_sub.add_parser("read", help="Return artifact path, sha256, and resource URI")
    artifact_read.add_argument("--root", type=Path, help="Project root directory")
    artifact_read.add_argument("--work", required=True, help="Working snapshot identifier")
    artifact_read.add_argument("--path", required=True, help="Project-relative artifact path")

    registry = subparsers.add_parser("registry", help="Manage the standalone multi-project registry")
    registry_sub = registry.add_subparsers(dest="action", required=True)
    registry_add = registry_sub.add_parser("add", help="Register an existing project root")
    registry_add.add_argument("--registry", type=Path, required=True, help="Registry JSON file")
    registry_add.add_argument("--id", required=True, help="Project identifier")
    registry_add.add_argument("--root", type=Path, help="Existing project root")
    registry_add.add_argument("--name", default=None, help="Display name (default: project id)")
    registry_remove = registry_sub.add_parser("remove", help="Remove a project from the registry")
    registry_remove.add_argument("--registry", type=Path, required=True, help="Registry JSON file")
    registry_remove.add_argument("--id", required=True, help="Project identifier")
    registry_list = registry_sub.add_parser("list", help="List registered projects")
    registry_list.add_argument("--registry", type=Path, required=True, help="Registry JSON file")
    registry_resolve = registry_sub.add_parser("resolve", help="Resolve a registered project root")
    registry_resolve.add_argument("--registry", type=Path, required=True, help="Registry JSON file")
    registry_resolve.add_argument("--id", required=True, help="Project identifier")

    repro = subparsers.add_parser("repro", help="Verify reproducibility or export an environment lock")
    repro_sub = repro.add_subparsers(dest="action", required=True)
    repro_verify = repro_sub.add_parser("verify", help="Compare a run with a baseline run")
    repro_verify.add_argument("--root", type=Path, help="Project root directory")
    repro_verify.add_argument("--run", required=True, help="Run identifier to verify")
    repro_verify.add_argument("--baseline", required=True, help="Baseline run identifier")
    repro_verify.add_argument("--rtol", type=float, default=1e-7, help="Relative numeric tolerance")
    repro_verify.add_argument("--atol", type=float, default=1e-12, help="Absolute numeric tolerance")
    repro_lock = repro_sub.add_parser("export-lock", help="Export exact installed distribution versions")
    repro_lock.add_argument("--output", type=Path, required=True, help="Destination JSON lock file")

    setup = subparsers.add_parser("setup", help="Write MCP client configuration for a project")
    setup.add_argument("--project", type=Path, required=True, help="Existing PaleoAST project root")
    mode = setup.add_mutually_exclusive_group()
    mode.add_argument(
        "--client", action="append", choices=CLIENT_IDS, default=[], help="Client to configure; repeatable"
    )
    mode.add_argument(
        "--detect",
        action="store_true",
        help="Configure the clients detected on this machine (default when no client is named)",
    )
    mode.add_argument("--all", action="store_true", help="Configure every supported client")
    setup.add_argument("--scope", choices=("user", "project"), default="user", help="Config scope")
    setup.add_argument("--mcp-command", default=None, help="Explicit MCP server executable")
    setup.add_argument("--dry-run", action="store_true", help="Print the result without writing")
    setup.add_argument("--print", dest="print_only", action="store_true", help="Print config text only")
    setup.add_argument("--verify", action="store_true", help="Verify the MCP handshake after writing the config")
    setup.add_argument("--human", action="store_true", help="Print one summary line per client instead of JSON")
    setup.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Write this config file instead of the detected one",
    )

    doctor_parser = subparsers.add_parser("doctor", help="Check the Agent/MCP installation and client configs")
    doctor_parser.add_argument("--project", type=Path, help="Optional project root to validate")
    doctor_parser.add_argument("--client", action="append", choices=CLIENT_IDS, help="Limit client checks")
    doctor_parser.add_argument("--strict", action="store_true", help="Exit non-zero when a configuration check fails")
    doctor_parser.add_argument("--human", action="store_true", help="Print one line per check instead of JSON")
    doctor_parser.add_argument("--verify", action="store_true", help="Perform live MCP and Bridge checks")
    doctor_parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Check this config file instead of the detected one",
    )

    verify_client_parser = subparsers.add_parser(
        "verify-client", help="Read a client config and verify the MCP handshake"
    )
    verify_client_parser.add_argument("--client", required=True, choices=CLIENT_IDS, help="Client whose config to read")
    verify_client_parser.add_argument("--project", type=Path, required=True, help="PaleoAST project root")
    verify_client_parser.add_argument("--scope", choices=("user", "project"), default="user", help="Config scope")
    verify_client_parser.add_argument("--human", action="store_true", help="Print one summary line instead of JSON")
    return parser


def _working_snapshot(root: Path, working_id: str) -> Path:
    identifier = checked_identifier(working_id)
    return checked_project_path(ProjectStore(root).root, Path("snapshots") / identifier)


def _package_version() -> str:
    try:
        return version("paleoast")
    except PackageNotFoundError:
        return "unknown"


def _create_project(root: Path, name: str | None, matrix_path: Path) -> dict[str, Any]:
    try:
        payload = loads_strict(matrix_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AgentError("invalid_matrix", f"Matrix file does not exist: {matrix_path}") from exc
    except (OSError, UnicodeError) as exc:
        raise AgentError("invalid_matrix", f"Matrix file cannot be read: {matrix_path}") from exc
    except AgentError as exc:
        if exc.code == "invalid_json":
            raise AgentError("invalid_matrix", f"Matrix file is not valid JSON: {matrix_path}") from exc
        raise
    matrix = decode_matrix(payload)
    store = ProjectStore(root)
    store.create(name or root.name, matrix)
    return {**store.summary(), "hash": store.hash()}


_TERMINAL_JOB_STATES = ("succeeded", "failed", "cancelled")
# Exponential backoff for job/approval polling: 0.05, 0.1, 0.2, 0.4, 0.8, then 1.0
# forever. A fixed 50 Hz loop burned CPU while a long job ran.
_BACKOFF_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.8)
_MAX_BACKOFF_DELAY = 1.0
# Terminal GUI approval decisions. "rolled_back" is the success state for a
# rollback approval (views/agent_bridge.py), so it ends the wait too.
_TERMINAL_APPROVAL_STATES = ("applied", "rolled_back", "rejected", "failed")


def _backoff_delay(index: int) -> float:
    if index < len(_BACKOFF_DELAYS):
        return _BACKOFF_DELAYS[index]
    return _MAX_BACKOFF_DELAY


def _sleep_before_next_poll(delay: float, deadline: float | None) -> None:
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        delay = min(delay, remaining)
    time.sleep(delay)


def _wait_for_stored_job(store: JobStore, job_id: str, timeout_s: float | None) -> dict[str, Any]:
    timeout_s = JobManager._validated_timeout(timeout_s)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    index = 0
    while True:
        status = store.get(job_id)
        if status.get("status") in _TERMINAL_JOB_STATES:
            return status
        if deadline is not None and time.monotonic() >= deadline:
            raise AgentError(
                "job_wait_timeout",
                f"Job did not finish within {timeout_s} seconds",
                {"job_id": job_id, "timeout_s": timeout_s},
                retryable=True,
            )
        _sleep_before_next_poll(_backoff_delay(index), deadline)
        index += 1


def _job_result(status: dict[str, Any]) -> dict[str, Any]:
    if status.get("status") == "failed":
        error = status.get("error") or {"code": "job_failed", "message": "Job failed"}
        raise AgentError(
            str(error.get("code", "job_failed")),
            str(error.get("message", "Job failed")),
            error.get("details") if isinstance(error.get("details"), dict) else {},
            retryable=bool(error.get("retryable", False)),
            traceback=error.get("traceback") if isinstance(error.get("traceback"), str) else None,
        )
    if status.get("status") == "cancelled":
        raise AgentError("job_cancelled", "Job was cancelled")
    return status


_PROJECT_ROOT_ENV = "PALEOAST_PROJECT_ROOT"


def _resolve_root(args: argparse.Namespace) -> Path:
    """Return the project root: --root wins, then PALEOAST_PROJECT_ROOT."""
    root = getattr(args, "root", None)
    if root is None:
        configured = os.environ.get(_PROJECT_ROOT_ENV)
        if configured:
            root = Path(configured)
    if root is None:
        raise AgentError(
            "project_not_found",
            f"A project root is required: pass --root or set {_PROJECT_ROOT_ENV}",
        )
    return root


def _read_params(args: argparse.Namespace) -> str:
    """Return the raw JSON parameters text from --params, --params-file, or stdin."""
    if args.params_file is not None:
        try:
            return args.params_file.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AgentError("invalid_arguments", f"Parameters file does not exist: {args.params_file}") from exc
        except (OSError, UnicodeError) as exc:
            raise AgentError("invalid_arguments", f"Parameters file cannot be read: {args.params_file}") from exc
    if args.params == "-":
        return sys.stdin.read()
    if args.params is not None:
        return args.params
    return "{}"


def _compact_record(record: dict[str, Any]) -> dict[str, Any]:
    from .mcp import _result_summary

    return _result_summary(record)


def _run_list(root: Path, limit: int, offset: int) -> dict[str, Any]:
    from .mcp import _checked_run_result_path, _pagination, _result_record

    limit, offset = _pagination(limit, offset)
    paths = sorted((root / "results").glob("*.json"))
    items: list[dict[str, Any]] = []
    for path in paths[offset : offset + limit]:
        target = _checked_run_result_path(root, path)
        try:
            record = _result_record(target)
        except FileNotFoundError as exc:
            raise AgentError("invalid_run_record", f"Run result could not be read: {path.name}") from exc
        except AgentError as exc:
            if exc.code == "resource_io_error":
                raise AgentError("invalid_run_record", f"Run result could not be read: {path.name}") from exc
            raise
        if isinstance(record, dict):
            items.append(_compact_record(record))
        else:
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
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "next_offset": offset + limit if offset + limit < total else None,
    }


def _run_read(root: Path, run_id: str) -> dict[str, Any]:
    from .mcp import _read_result

    try:
        return _read_result(root, run_id)
    except FileNotFoundError as exc:
        # The results directory itself may not exist yet.
        raise AgentError("run_not_found", f"Unknown run: {run_id}") from exc
    except AgentError as exc:
        if exc.code == "result_not_found":
            raise AgentError("run_not_found", str(exc.message)) from exc
        raise


def _artifact_read(root: Path, working_id: str, path: str) -> dict[str, Any]:
    from .mcp import _checked_file_hash, _checked_project_file, _snapshot_root

    snapshot_root = _snapshot_root(root, working_id)
    relative = safe_relative_path(path)
    target = _checked_project_file(snapshot_root, relative)
    if not target.is_file():
        raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}")
    return {
        "path": relative.as_posix(),
        "sha256": _checked_file_hash(target),
        "resource": f"paleoast://snapshot/{working_id}/artifact/{quote(relative.as_posix(), safe='')}",
    }


def _approval_wait(root: Path, approval_id: str, timeout_s: float | None) -> dict[str, Any]:
    timeout_s = JobManager._validated_timeout(timeout_s)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    client = BridgeClient(root)
    index = 0
    while True:
        status = client.request("approval_status", {"approval_id": approval_id})
        if status.get("status") in _TERMINAL_APPROVAL_STATES:
            return status
        if deadline is not None and time.monotonic() >= deadline:
            raise AgentError(
                "approval_wait_timeout",
                f"Approval did not complete within {timeout_s} seconds",
                {"approval_id": approval_id, "timeout_s": timeout_s},
                retryable=True,
            )
        _sleep_before_next_poll(_backoff_delay(index), deadline)
        index += 1


def _setup_clients(args: argparse.Namespace) -> list[str]:
    if args.client:
        clients = list(args.client)
    elif args.all:
        clients = list(CLIENT_IDS)
    else:
        clients = detect_clients()
        if not clients:
            _emit_notice(
                {
                    "code": "no_clients_detected",
                    "message": (
                        "No MCP clients were detected; falling back to the default set: " + ", ".join(DEFAULT_CLIENTS)
                    ),
                    "details": {"fallback_clients": list(DEFAULT_CLIENTS)},
                    "retryable": False,
                    "traceback": None,
                },
                args,
            )
            clients = list(DEFAULT_CLIENTS)
    if args.scope == "project":
        skipped = [client for client in clients if client not in PROJECT_SCOPE_CLIENTS]
        if skipped:
            _emit_notice(
                {
                    "code": "scope_skipped",
                    "message": "These clients do not support project scope and were skipped: " + ", ".join(skipped),
                    "details": {"clients": skipped},
                    "retryable": False,
                    "traceback": None,
                },
                args,
            )
        clients = [client for client in clients if client in PROJECT_SCOPE_CLIENTS]
        if not clients:
            raise AgentError("invalid_scope", "No selected client supports project scope")
    return clients


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "project" and args.action == "inspect":
        return ProjectStore(args.root).summary()
    if args.command == "project" and args.action in {"create", "import"}:
        return _create_project(args.root, args.name, args.matrix)
    if args.command == "project" and args.action == "validate":
        store = ProjectStore(args.root)
        return {"valid": True, "hash": store.hash(), "summary": store.summary()}
    if args.command == "snapshot" and args.action == "create":
        return SnapshotService(ProjectStore(args.root)).create(args.id)
    if args.command == "snapshot" and args.action == "work":
        path = SnapshotService(ProjectStore(args.root)).create_working_copy(args.base, args.id)
        return {"working_snapshot_id": args.id, "path": str(path)}
    if args.command == "catalog" and args.action == "list":
        return CatalogService().list()
    if args.command == "catalog" and args.action == "describe":
        return CatalogService().describe(args.name)
    if args.command == "analysis" and args.action == "run":
        params = loads_strict(_read_params(args))
        seed = _validated_seed(args.seed)
        working = _working_snapshot(args.root, args.work)
        if args.timeout is None:
            result = AnalysisService().run(working, args.analysis, params, seed).to_dict()
            return _compact_record(result) if args.compact else result
        with JobManager(args.root, recover_interrupted=False) as manager:
            job_id = manager.submit(args.work, args.analysis, params, seed, timeout_s=args.timeout)
            status = _job_result(manager.wait(job_id))
        record = status["record"]
        return _compact_record(record) if args.compact else record
    if args.command == "workflow" and args.action == "run":
        working = _working_snapshot(args.root, args.work)
        recipe_path = checked_project_path(working, args.recipe)
        try:
            recipe_text = recipe_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AgentError("invalid_workflow", f"Workflow recipe cannot be read: {args.recipe}") from exc
        except OSError as exc:
            raise AgentError("workflow_io_error", f"Workflow recipe cannot be read: {args.recipe}") from exc
        recipe = loads_strict(recipe_text)
        if not isinstance(recipe, dict) or not isinstance(recipe.get("steps"), list):
            raise AgentError("invalid_workflow", "Workflow recipe must be an object with a list of steps")
        # A replay has to reproduce the original run.  ``--seed`` still wins,
        # but when it is omitted the seed recorded in the recipe is the only
        # thing that can make the numbers come out the same again.
        recorded_seed = recipe.get("seed")
        seed = _validated_seed(args.seed if args.seed is not None else recorded_seed)
        if args.timeout is None:
            results = [record.to_dict() for record in AnalysisService().run_workflow(working, recipe["steps"], seed)]
            return [_compact_record(item) for item in results] if args.compact else results
        with JobManager(args.root, recover_interrupted=False) as manager:
            job_id = manager.submit_workflow(args.work, recipe["steps"], seed, timeout_s=args.timeout)
            status = _job_result(manager.wait(job_id))
        records = status["records"]
        return [_compact_record(item) for item in records] if args.compact else records
    if args.command == "job":
        store = JobStore(args.root)
        if args.action == "list":
            return store.list(limit=args.limit, offset=args.offset)
        if args.action == "status":
            return store.get(args.id)
        if args.action == "cancel":
            stored = store.get(args.id)
            if stored.get("status") not in {"succeeded", "failed", "cancelled"}:
                store.request_cancel(args.id)
            return store.get(args.id)
        if args.action == "wait":
            return _wait_for_stored_job(store, args.id, args.timeout)
    if args.command == "patch" and args.action == "create":
        return PatchService.create(args.root, args.base, args.work, args.id)
    if args.command == "patch" and args.action == "preview":
        return PatchService.preview(args.root, args.id)
    if args.command == "patch" and args.action == "request-apply":
        return BridgeClient(args.root).request("request_apply_patch", {"patch_id": args.id})
    if args.command == "patch" and args.action == "request-rollback":
        return BridgeClient(args.root).request("request_rollback_patch", {"patch_id": args.id})
    if args.command == "approval" and args.action == "status":
        return BridgeClient(args.root).request("approval_status", {"approval_id": args.id})
    if args.command == "approval" and args.action == "wait":
        return _approval_wait(args.root, args.id, args.timeout)
    if args.command == "run" and args.action == "list":
        return _run_list(args.root, args.limit, args.offset)
    if args.command == "run" and args.action == "read":
        record = _run_read(args.root, args.run)
        return _compact_record(record) if args.compact else record
    if args.command == "artifact" and args.action == "read":
        return _artifact_read(args.root, args.work, args.path)
    if args.command == "repro":
        if args.action == "verify":
            return verify_run(args.root, args.run, args.baseline, rtol=args.rtol, atol=args.atol)
        if args.action == "export-lock":
            return export_environment_lock(args.output)
    if args.command == "registry":
        registry = ProjectRegistry(args.registry)
        if args.action == "add":
            return registry.add(args.id, args.root, args.name)
        if args.action == "remove":
            return registry.remove(args.id)
        if args.action == "list":
            return registry.list()
        if args.action == "resolve":
            return {"project_id": args.id, "root": registry.resolve(args.id).as_posix()}
    if args.command == "verify-client":
        return verify_client_config(args.client, args.project, scope=args.scope)
    if args.command == "setup":
        command = [args.mcp_command] if args.mcp_command else None
        clients = _setup_clients(args)
        results = []
        for client in clients:
            if args.print_only:
                results.append(
                    {
                        "client": client,
                        "content": print_config(client, args.project, command=command),
                    }
                )
            else:
                installed = install(
                    client,
                    args.project,
                    scope=args.scope,
                    command=command,
                    dry_run=args.dry_run,
                    config_path_override=args.config_path,
                )
                if args.verify and not args.dry_run:
                    installed["verify"] = verify_client(client, args.project, command=command)
                results.append(installed)
        return results[0] if len(results) == 1 else {"results": results}
    if args.command == "doctor":
        return doctor(
            args.project,
            clients=tuple(args.client or CLIENT_IDS),
            verify=args.verify,
            config_path_override=args.config_path,
        )
    raise AgentError("invalid_command", "Unsupported command")


def _is_argument_error(code: str) -> bool:
    return code in _ARGUMENT_ERROR_CODES or code.endswith("_not_found")


def _emit_error(error: dict[str, Any], *, human: bool = False) -> None:
    if human:
        print(f"error: {error.get('code', 'error')}: {error.get('message', '')}", file=sys.stderr)
        return
    print(json.dumps(error, ensure_ascii=False, sort_keys=True, allow_nan=False), file=sys.stderr)


def _emit_notice(payload: dict[str, Any], args: argparse.Namespace) -> None:
    if getattr(args, "human", False):
        print(str(payload.get("message", payload.get("code", ""))), file=sys.stderr)
        return
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False), file=sys.stderr)


def _require_existing_project_root(args: argparse.Namespace) -> None:
    if args.command in {"catalog", "registry", "setup", "doctor", "verify-client"}:
        return
    if args.command == "project" and args.action in {"create", "import"}:
        return
    if args.command == "repro" and args.action == "export-lock":
        return
    root = getattr(args, "root", None)
    if root is not None and not root.is_dir():
        raise AgentError("project_not_found", f"Project root does not exist: {root}")


def _human_setup(result: Any) -> list[str]:
    items = result.get("results") if isinstance(result, dict) and "results" in result else [result]
    lines: list[str] = []
    for item in items:
        # --print returns the rendered config instead of a written path.
        if "content" in item:
            lines.append(f"config {item.get('client')}:")
            lines.extend(f"  {line}" for line in str(item["content"]).splitlines())
            continue
        action = "wrote" if item.get("written") else "unchanged"
        lines.append(f"{action} {item.get('client')} -> {item.get('path')}")
    return lines


def _human_doctor(result: Any) -> list[str]:
    lines = [
        f"{'ok  ' if check.get('ok') else 'FAIL'} {check.get('name')}: {check.get('detail', '')}"
        for check in result.get("checks", [])
    ]
    lines.append("healthy: " + ("yes" if result.get("healthy") else "no"))
    return lines


def _human_verify(result: Any) -> list[str]:
    client = result["client"]
    if result.get("verified"):
        tools = result.get("tools") or []
        return [f"verified {client}: {len(tools)} tools (server {result.get('server_version')})"]
    error = result.get("error")
    if isinstance(error, dict):
        error = f"{error.get('code', 'error')}: {error.get('message', '')}"
    return [f"failed {client}: {error}"]


# Every command that accepts --human must register a renderer here. A missing
# entry fails loudly instead of printing a raw dict; the contract test asserts
# the registry matches the parsers.
HUMAN_RENDERERS: dict[str, Callable[[Any], list[str]]] = {
    "setup": _human_setup,
    "doctor": _human_doctor,
    "verify-client": _human_verify,
}


def _human_summary(args: argparse.Namespace, result: Any) -> str:
    renderer = HUMAN_RENDERERS.get(args.command)
    if renderer is None:
        raise KeyError(f"no human renderer registered for command: {args.command}")
    return "\n".join(renderer(result))


def _print_result(args: argparse.Namespace, result: Any) -> None:
    if getattr(args, "human", False):
        print(_human_summary(args, result))
        return
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    args: argparse.Namespace | None = None
    try:
        arguments = list(sys.argv[1:] if argv is None else argv)
        if arguments in (["--version"], ["-V"]):
            print(json.dumps({"name": "paleoast-agent", "version": _package_version()}, sort_keys=True))
            return 0
        args = build_parser().parse_args(arguments)
        if hasattr(args, "root"):
            args.root = _resolve_root(args)
        _require_existing_project_root(args)
        if args.command in {"catalog", "registry", "setup", "doctor", "verify-client"} or (
            args.command == "repro" and args.action == "export-lock"
        ):
            result = _dispatch(args)
        else:
            result = audited_call(
                args.root,
                f"{args.command}_{args.action}",
                "cli",
                _dispatch,
                args,
                audit_details=vars(args),
            )
        if (
            args.command == "doctor"
            and args.strict
            and not all(item.get("ok", False) for item in result.get("checks", []) if not item.get("readiness", False))
        ):
            _print_result(args, result)
            return 1
        _print_result(args, result)
        return 0
    except AgentError as exc:
        _emit_error(exc.to_dict(), human=bool(args is not None and getattr(args, "human", False)))
        return 2 if _is_argument_error(exc.code) else 1
    except ValueError as exc:
        _emit_error(
            {"code": "invalid_arguments", "message": str(exc), "details": {}, "retryable": False, "traceback": None},
            human=bool(args is not None and getattr(args, "human", False)),
        )
        return 2
    except Exception as exc:
        _emit_error(
            {"code": "tool_error", "message": str(exc), "details": {}, "retryable": False, "traceback": None},
            human=bool(args is not None and getattr(args, "human", False)),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
