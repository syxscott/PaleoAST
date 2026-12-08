from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .analysis import AnalysisService
from .audit import audited_call
from .bridge_client import BridgeClient
from .catalog import CatalogService
from .errors import AgentError
from .jsoncodec import loads_strict
from .patches import PatchService
from .paths import checked_project_path
from .project import ProjectStore
from .snapshots import SnapshotService, checked_identifier

_ARGUMENT_ERROR_CODES = {
    "invalid_arguments",
    "invalid_json",
    "invalid_project",
    "unsupported_project_version",
    "invalid_parameters",
    "invalid_identifier",
    "invalid_workflow",
    "path_escape",
    "project_exists",
    "snapshot_exists",
    "analysis_not_found",
    "invalid_matrix",
}


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise AgentError("invalid_arguments", message)


def build_parser() -> argparse.ArgumentParser:
    parser = JsonArgumentParser(prog="paleoast-agent", description="PaleoAST Agent CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    project = subparsers.add_parser("project")
    project_sub = project.add_subparsers(dest="action", required=True)
    inspect_parser = project_sub.add_parser("inspect")
    inspect_parser.add_argument("--root", type=Path, required=True)

    snapshot = subparsers.add_parser("snapshot")
    snapshot_sub = snapshot.add_subparsers(dest="action", required=True)
    create = snapshot_sub.add_parser("create")
    create.add_argument("--root", type=Path, required=True)
    create.add_argument("--id", required=True)
    work = snapshot_sub.add_parser("work")
    work.add_argument("--root", type=Path, required=True)
    work.add_argument("--base", required=True)
    work.add_argument("--id", required=True)

    catalog = subparsers.add_parser("catalog")
    catalog_sub = catalog.add_subparsers(dest="action", required=True)
    catalog_sub.add_parser("list")
    catalog_describe = catalog_sub.add_parser("describe")
    catalog_describe.add_argument("--name", required=True)

    analysis = subparsers.add_parser("analysis")
    analysis_sub = analysis.add_subparsers(dest="action", required=True)
    run = analysis_sub.add_parser("run")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--work", required=True)
    run.add_argument("--analysis", required=True)
    run.add_argument("--params", default="{}")
    run.add_argument("--seed", type=int, default=None)

    workflow = subparsers.add_parser("workflow")
    workflow_sub = workflow.add_subparsers(dest="action", required=True)
    workflow_run = workflow_sub.add_parser("run")
    workflow_run.add_argument("--root", type=Path, required=True)
    workflow_run.add_argument("--work", required=True)
    workflow_run.add_argument("--recipe", type=Path, required=True)
    workflow_run.add_argument("--seed", type=int, default=None)

    patch = subparsers.add_parser("patch")
    patch_sub = patch.add_subparsers(dest="action", required=True)
    patch_create = patch_sub.add_parser("create")
    patch_create.add_argument("--root", type=Path, required=True)
    patch_create.add_argument("--base", required=True)
    patch_create.add_argument("--work", required=True)
    patch_create.add_argument("--id", required=True)
    patch_preview = patch_sub.add_parser("preview")
    patch_preview.add_argument("--root", type=Path, required=True)
    patch_preview.add_argument("--id", required=True)
    patch_apply = patch_sub.add_parser("request-apply")
    patch_apply.add_argument("--root", type=Path, required=True)
    patch_apply.add_argument("--id", required=True)
    patch_rollback = patch_sub.add_parser("request-rollback")
    patch_rollback.add_argument("--root", type=Path, required=True)
    patch_rollback.add_argument("--id", required=True)

    approval = subparsers.add_parser("approval")
    approval_sub = approval.add_subparsers(dest="action", required=True)
    approval_status = approval_sub.add_parser("status")
    approval_status.add_argument("--root", type=Path, required=True)
    approval_status.add_argument("--id", required=True)
    return parser


def _working_snapshot(root: Path, working_id: str) -> Path:
    identifier = checked_identifier(working_id)
    return checked_project_path(ProjectStore(root).root, Path("snapshots") / identifier)


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "project" and args.action == "inspect":
        return ProjectStore(args.root).summary()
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
        working = _working_snapshot(args.root, args.work)
        record = AnalysisService().run(working, args.analysis, params, args.seed)
        return record.to_dict()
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
        records = AnalysisService().run_workflow(working, recipe["steps"], args.seed)
        return [record.to_dict() for record in records]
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
    raise AgentError("invalid_command", "Unsupported command")


def _is_argument_error(code: str) -> bool:
    return code in _ARGUMENT_ERROR_CODES or code.endswith("_not_found")


def _emit_error(error: dict[str, Any]) -> None:
    print(json.dumps(error, ensure_ascii=False, sort_keys=True, allow_nan=False), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if args.command == "catalog":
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
