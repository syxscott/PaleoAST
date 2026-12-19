from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .analysis import AnalysisService
from .audit import audited_call
from .bridge_client import BridgeClient
from .catalog import CatalogService
from .errors import AgentError
from .harness import CLIENT_IDS, doctor, install, print_config, verify_client, verify_client_config
from .job_store import JobStore
from .jobs import JobManager, _validated_seed
from .jsoncodec import loads_strict
from .matrix_codec import decode_matrix
from .patches import PatchService
from .paths import checked_project_path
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
    inspect_parser.add_argument("--root", type=Path, required=True, help="Project root directory")
    create_parser = project_sub.add_parser("create", help="Create a project from a PaleoAST matrix JSON file")
    create_parser.add_argument("--root", type=Path, required=True, help="New project root directory")
    create_parser.add_argument("--name", required=True, help="Project name")
    create_parser.add_argument("--matrix", type=Path, required=True, help="PaleoAST matrix JSON file")
    import_parser = project_sub.add_parser(
        "import", help="Alias for project create; name defaults to the directory name"
    )
    import_parser.add_argument("--root", type=Path, required=True, help="New project root directory")
    import_parser.add_argument("--name", default=None, help="Project name (default: root directory name)")
    import_parser.add_argument("--matrix", type=Path, required=True, help="PaleoAST matrix JSON file")
    validate_parser = project_sub.add_parser("validate", help="Validate a project and print its content hash")
    validate_parser.add_argument("--root", type=Path, required=True, help="Project root directory")

    snapshot = subparsers.add_parser("snapshot", help="Create immutable or working snapshots")
    snapshot_sub = snapshot.add_subparsers(dest="action", required=True)
    create = snapshot_sub.add_parser("create", help="Create an immutable base snapshot")
    create.add_argument("--root", type=Path, required=True, help="Project root directory")
    create.add_argument("--id", required=True, help="Snapshot identifier")
    work = snapshot_sub.add_parser("work", help="Create a working copy of a base snapshot")
    work.add_argument("--root", type=Path, required=True, help="Project root directory")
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
    run.add_argument("--root", type=Path, required=True, help="Project root directory")
    run.add_argument("--work", required=True, help="Working snapshot identifier")
    run.add_argument("--analysis", required=True, help="Analysis name")
    run.add_argument("--params", default="{}", help="JSON object of analysis parameters")
    run.add_argument("--seed", type=int, default=None, help="Optional random seed")
    run.add_argument("--timeout", type=float, default=None, help="Optional positive timeout in seconds")

    workflow = subparsers.add_parser("workflow", help="Run a data-only workflow recipe")
    workflow_sub = workflow.add_subparsers(dest="action", required=True)
    workflow_run = workflow_sub.add_parser("run", help="Run a workflow recipe synchronously")
    workflow_run.add_argument("--root", type=Path, required=True, help="Project root directory")
    workflow_run.add_argument("--work", required=True, help="Working snapshot identifier")
    workflow_run.add_argument("--recipe", type=Path, required=True, help="Project-relative recipe JSON path")
    workflow_run.add_argument("--seed", type=int, default=None, help="Optional random seed")
    workflow_run.add_argument("--timeout", type=float, default=None, help="Optional positive timeout in seconds")

    job = subparsers.add_parser("job", help="Inspect or control persisted analysis jobs")
    job_sub = job.add_subparsers(dest="action", required=True)
    job_list = job_sub.add_parser("list", help="List persisted jobs with pagination")
    job_list.add_argument("--root", type=Path, required=True, help="Project root directory")
    job_list.add_argument("--limit", type=int, default=20, help="Page size (1-100)")
    job_list.add_argument("--offset", type=int, default=0, help="Page offset")
    job_status = job_sub.add_parser("status", help="Read one persisted job status")
    job_status.add_argument("--root", type=Path, required=True, help="Project root directory")
    job_status.add_argument("--id", required=True, help="Job identifier")
    job_cancel = job_sub.add_parser("cancel", help="Write a cancellation marker for a running job")
    job_cancel.add_argument("--root", type=Path, required=True, help="Project root directory")
    job_cancel.add_argument("--id", required=True, help="Job identifier")
    job_wait = job_sub.add_parser("wait", help="Wait for a persisted job to reach a terminal state")
    job_wait.add_argument("--root", type=Path, required=True, help="Project root directory")
    job_wait.add_argument("--id", required=True, help="Job identifier")
    job_wait.add_argument("--timeout", type=float, default=None, help="Optional positive wait timeout in seconds")

    patch = subparsers.add_parser("patch", help="Create, preview, or request approval for a patch")
    patch_sub = patch.add_subparsers(dest="action", required=True)
    patch_create = patch_sub.add_parser("create", help="Create a patch from two snapshots")
    patch_create.add_argument("--root", type=Path, required=True, help="Project root directory")
    patch_create.add_argument("--base", required=True, help="Base snapshot identifier")
    patch_create.add_argument("--work", required=True, help="Working snapshot identifier")
    patch_create.add_argument("--id", required=True, help="Patch identifier")
    patch_preview = patch_sub.add_parser("preview", help="Preview patch operations and run summaries")
    patch_preview.add_argument("--root", type=Path, required=True, help="Project root directory")
    patch_preview.add_argument("--id", required=True, help="Patch identifier")
    patch_apply = patch_sub.add_parser("request-apply", help="Ask the running GUI to approve applying a patch")
    patch_apply.add_argument("--root", type=Path, required=True, help="Project root directory")
    patch_apply.add_argument("--id", required=True, help="Patch identifier")
    patch_rollback = patch_sub.add_parser(
        "request-rollback", help="Ask the running GUI to approve rolling back a patch"
    )
    patch_rollback.add_argument("--root", type=Path, required=True, help="Project root directory")
    patch_rollback.add_argument("--id", required=True, help="Patch identifier")

    approval = subparsers.add_parser("approval", help="Query a GUI approval request")
    approval_sub = approval.add_subparsers(dest="action", required=True)
    approval_status = approval_sub.add_parser("status", help="Print the current approval status")
    approval_status.add_argument("--root", type=Path, required=True, help="Project root directory")
    approval_status.add_argument("--id", required=True, help="Approval identifier")

    registry = subparsers.add_parser("registry", help="Manage the standalone multi-project registry")
    registry_sub = registry.add_subparsers(dest="action", required=True)
    registry_add = registry_sub.add_parser("add", help="Register an existing project root")
    registry_add.add_argument("--registry", type=Path, required=True, help="Registry JSON file")
    registry_add.add_argument("--id", required=True, help="Project identifier")
    registry_add.add_argument("--root", type=Path, required=True, help="Existing project root")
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
    repro_verify.add_argument("--root", type=Path, required=True, help="Project root directory")
    repro_verify.add_argument("--run", required=True, help="Run identifier to verify")
    repro_verify.add_argument("--baseline", required=True, help="Baseline run identifier")
    repro_verify.add_argument("--rtol", type=float, default=1e-7, help="Relative numeric tolerance")
    repro_verify.add_argument("--atol", type=float, default=1e-12, help="Absolute numeric tolerance")
    repro_lock = repro_sub.add_parser("export-lock", help="Export exact installed distribution versions")
    repro_lock.add_argument("--output", type=Path, required=True, help="Destination JSON lock file")

    setup = subparsers.add_parser("setup", help="Write MCP client configuration for a project")
    setup.add_argument("--project", type=Path, required=True, help="Existing PaleoAST project root")
    setup.add_argument(
        "--client", action="append", choices=CLIENT_IDS, default=[], help="Client to configure; repeatable"
    )
    setup.add_argument("--scope", choices=("user", "project"), default="user", help="Config scope")
    setup.add_argument("--mcp-command", default=None, help="Explicit MCP server executable")
    setup.add_argument("--dry-run", action="store_true", help="Print the result without writing")
    setup.add_argument("--print", dest="print_only", action="store_true", help="Print config text only")
    setup.add_argument("--verify", action="store_true", help="Verify the MCP handshake after writing the config")

    doctor_parser = subparsers.add_parser("doctor", help="Check the Agent/MCP installation and client configs")
    doctor_parser.add_argument("--project", type=Path, help="Optional project root to validate")
    doctor_parser.add_argument("--client", action="append", choices=CLIENT_IDS, help="Limit client checks")
    doctor_parser.add_argument("--strict", action="store_true", help="Exit non-zero when a configuration check fails")
    doctor_parser.add_argument("--verify", action="store_true", help="Perform live MCP and Bridge checks")

    verify_client_parser = subparsers.add_parser(
        "verify-client", help="Read a client config and verify the MCP handshake"
    )
    verify_client_parser.add_argument("--client", required=True, choices=CLIENT_IDS, help="Client whose config to read")
    verify_client_parser.add_argument("--project", type=Path, required=True, help="PaleoAST project root")
    verify_client_parser.add_argument("--scope", choices=("user", "project"), default="user", help="Config scope")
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


def _wait_for_stored_job(store: JobStore, job_id: str, timeout_s: float | None) -> dict[str, Any]:
    timeout_s = JobManager._validated_timeout(timeout_s)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        status = store.get(job_id)
        if status.get("status") in {"succeeded", "failed", "cancelled"}:
            return status
        if deadline is not None and time.monotonic() >= deadline:
            raise AgentError(
                "job_wait_timeout",
                f"Job did not finish within {timeout_s} seconds",
                {"job_id": job_id, "timeout_s": timeout_s},
                retryable=True,
            )
        time.sleep(0.02)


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
        params = loads_strict(args.params)
        seed = _validated_seed(args.seed)
        working = _working_snapshot(args.root, args.work)
        if args.timeout is None:
            record = AnalysisService().run(working, args.analysis, params, seed)
            return record.to_dict()
        with JobManager(args.root, recover_interrupted=False) as manager:
            job_id = manager.submit(args.work, args.analysis, params, seed, timeout_s=args.timeout)
            status = _job_result(manager.wait(job_id))
        return status["record"]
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
            records = AnalysisService().run_workflow(working, recipe["steps"], seed)
            return [record.to_dict() for record in records]
        with JobManager(args.root, recover_interrupted=False) as manager:
            job_id = manager.submit_workflow(args.work, recipe["steps"], seed, timeout_s=args.timeout)
            status = _job_result(manager.wait(job_id))
        return status["records"]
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
        clients = args.client or list(CLIENT_IDS)
        command = [args.mcp_command] if args.mcp_command else None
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
                installed = install(client, args.project, scope=args.scope, command=command, dry_run=args.dry_run)
                if args.verify and not args.dry_run:
                    installed["verify"] = verify_client(client, args.project, command=command)
                results.append(installed)
        return results[0] if len(results) == 1 else {"results": results}
    if args.command == "doctor":
        return doctor(args.project, clients=tuple(args.client or CLIENT_IDS), verify=args.verify)
    raise AgentError("invalid_command", "Unsupported command")


def _is_argument_error(code: str) -> bool:
    return code in _ARGUMENT_ERROR_CODES or code.endswith("_not_found")


def _emit_error(error: dict[str, Any]) -> None:
    print(json.dumps(error, ensure_ascii=False, sort_keys=True, allow_nan=False), file=sys.stderr)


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


def main(argv: list[str] | None = None) -> int:
    try:
        arguments = list(sys.argv[1:] if argv is None else argv)
        if arguments in (["--version"], ["-V"]):
            print(json.dumps({"name": "paleoast-agent", "version": _package_version()}, sort_keys=True))
            return 0
        args = build_parser().parse_args(arguments)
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
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 1
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except AgentError as exc:
        _emit_error(exc.to_dict())
        return 2 if _is_argument_error(exc.code) else 1
    except ValueError as exc:
        _emit_error(
            {"code": "invalid_arguments", "message": str(exc), "details": {}, "retryable": False, "traceback": None}
        )
        return 2
    except Exception as exc:
        _emit_error({"code": "tool_error", "message": str(exc), "details": {}, "retryable": False, "traceback": None})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
