from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote

from .audit import audited_call
from .bridge_client import BridgeClient
from .catalog import CatalogService
from .errors import AgentError
from .jobs import JobManager
from .jsoncodec import dumps_canonical, loads_strict
from .patches import PatchService
from .paths import checked_project_path, safe_relative_path
from .project import ProjectStore
from .snapshots import SnapshotService, checked_identifier

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

_RESULT_SUMMARY_FIELDS = ("run_id", "analysis", "status", "summary", "warnings", "error")
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _checked_run_id(value: str) -> str:
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value) or value in {".", ".."}:
        raise AgentError("invalid_identifier", "Invalid run identifier")
    return value


def _snapshot_root(project_root: Path, snapshot_id: str) -> Path:
    identifier = checked_identifier(snapshot_id)
    snapshot_root = checked_project_path(project_root, Path("snapshots") / identifier)
    if not snapshot_root.is_dir():
        raise AgentError("snapshot_not_found", f"Unknown snapshot: {identifier}")
    return snapshot_root


def _read_result(snapshot_root: Path, run_id: str) -> dict[str, Any]:
    identifier = _checked_run_id(run_id)
    target = checked_project_path(snapshot_root, Path("results") / f"{identifier}.json")
    try:
        record = loads_strict(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AgentError("result_not_found", f"Unknown run: {identifier}") from exc
    if not isinstance(record, dict) or record.get("run_id") != identifier:
        raise AgentError("result_mismatch", "Stored run identifier does not match the requested run")
    return record


def _result_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {field: record.get(field) for field in _RESULT_SUMMARY_FIELDS}


def _compact_job_status(status: dict[str, Any]) -> dict[str, Any]:
    compact = dict(status)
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


def build_server(project_root: Path) -> FastMCP:
    from mcp.server.fastmcp import FastMCP

    root = Path(project_root).resolve()
    server = FastMCP(
        "PaleoAST Agent",
        instructions=(
            "Reproducible PaleoAST project analysis through typed tools. "
            "Project data may be sent to the model provider; local stdio is not a sandbox."
        ),
    )
    jobs = JobManager(root)

    def audited(name: str):
        def decorate(func):
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return audited_call(root, name, "agent", func, *args, **kwargs)
                except AgentError as exc:
                    return {"error": exc.to_dict()}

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

    @server.tool()
    @audited("project_inspect")
    def project_inspect() -> dict[str, Any]:
        return ProjectStore(root).summary()

    @server.tool()
    @audited("data_summary")
    def data_summary() -> dict[str, Any]:
        project = ProjectStore(root).load()
        return {
            **ProjectStore(root).summary(),
            "metadata_keys": sorted(project.matrix.metadata),
            "specimen_metadata_count": sum(bool(metadata) for metadata in project.matrix.specimen_metadata),
            "column_metadata_count": project.matrix.n_variables,
        }

    @server.tool()
    @audited("catalog_list")
    def catalog_list() -> list[dict[str, Any]]:
        return CatalogService().list()

    @server.tool()
    @audited("catalog_describe")
    def catalog_describe(name: str) -> dict[str, Any]:
        return CatalogService().describe(name)

    @server.tool()
    @audited("snapshot_create")
    def snapshot_create(snapshot_id: str) -> dict[str, Any]:
        return SnapshotService(ProjectStore(root)).create(snapshot_id)

    @server.tool()
    @audited("snapshot_work")
    def snapshot_work(base_snapshot_id: str, working_snapshot_id: str) -> dict[str, Any]:
        path = SnapshotService(ProjectStore(root)).create_working_copy(base_snapshot_id, working_snapshot_id)
        return {"working_snapshot_id": working_snapshot_id, "path": str(path)}

    @server.tool()
    @audited("analysis_run")
    def analysis_run(
        working_snapshot_id: str,
        analysis: str,
        params: dict[str, Any],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return {"job_id": jobs.submit(working_snapshot_id, analysis, params, seed, timeout_s=timeout_s)}

    @server.tool()
    @audited("workflow_run")
    def workflow_run(
        working_snapshot_id: str,
        steps: list[dict[str, Any]],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return {"job_id": jobs.submit_workflow(working_snapshot_id, steps, seed, timeout_s=timeout_s)}

    @server.tool()
    @audited("job_status")
    def job_status(job_id: str) -> dict[str, Any]:
        return _compact_job_status(jobs.status(job_id))

    @server.tool()
    @audited("job_cancel")
    def job_cancel(job_id: str) -> dict[str, Any]:
        return _compact_job_status(jobs.cancel(job_id))

    @server.tool()
    @audited("artifact_read")
    def artifact_read(working_snapshot_id: str, path: str) -> dict[str, Any]:
        from .hashing import hash_file

        snapshot_root = _snapshot_root(root, working_snapshot_id)
        relative = safe_relative_path(path)
        target = checked_project_path(snapshot_root, relative)
        if not target.is_file():
            raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}")
        return {
            "path": relative.as_posix(),
            "sha256": hash_file(target),
            "resource": f"paleoast://snapshot/{working_snapshot_id}/artifact/{quote(relative.as_posix(), safe='')}",
        }

    @server.tool()
    @audited("result_read")
    def result_read(working_snapshot_id: str, run_id: str) -> dict[str, Any]:
        snapshot_root = _snapshot_root(root, working_snapshot_id)
        record = _read_result(snapshot_root, run_id)
        return {
            **_result_summary(record),
            "resource": f"paleoast://snapshot/{working_snapshot_id}/result/{run_id}",
        }

    @server.tool()
    @audited("patch_create")
    def patch_create(base_snapshot_id: str, working_snapshot_id: str, patch_id: str) -> dict[str, Any]:
        return PatchService.create(root, base_snapshot_id, working_snapshot_id, patch_id)

    @server.tool()
    @audited("patch_preview")
    def patch_preview(patch_id: str) -> dict[str, Any]:
        return PatchService.preview(root, patch_id)

    @server.tool()
    @audited("patch_request_apply")
    def patch_request_apply(patch_id: str) -> dict[str, Any]:
        return BridgeClient(root).request("request_apply_patch", {"patch_id": patch_id})

    @server.tool()
    @audited("patch_request_rollback")
    def patch_request_rollback(patch_id: str) -> dict[str, Any]:
        return BridgeClient(root).request("request_rollback_patch", {"patch_id": patch_id})

    @server.tool()
    @audited("approval_status")
    def approval_status(approval_id: str) -> dict[str, Any]:
        return BridgeClient(root).request("approval_status", {"approval_id": approval_id})

    @server.resource("paleoast://project/summary")
    @resource_errors
    def project_summary() -> str:
        return json.dumps(ProjectStore(root).summary(), ensure_ascii=False, sort_keys=True)

    @server.resource("paleoast://project/schema")
    @resource_errors
    def project_schema() -> str:
        project = ProjectStore(root).load()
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

    @server.resource("paleoast://project/data")
    @resource_errors
    def project_data() -> str:
        project = ProjectStore(root).load()
        matrix_relative = project.manifest["current_state"].get("matrix", "data/matrix.json")
        return checked_project_path(root, matrix_relative).read_text(encoding="utf-8")

    @server.resource("paleoast://project/runs")
    @resource_errors
    def project_runs() -> str:
        records = [loads_strict(path.read_text(encoding="utf-8")) for path in sorted((root / "results").glob("*.json"))]
        return json.dumps(records, ensure_ascii=False, sort_keys=True)

    @server.resource("paleoast://snapshot/{snapshot_id}/results")
    @resource_errors
    def snapshot_results(snapshot_id: str) -> str:
        snapshot_root = _snapshot_root(root, snapshot_id)
        records = []
        for path in sorted((snapshot_root / "results").glob("*.json")):
            record = loads_strict(path.read_text(encoding="utf-8"))
            records.append(_result_summary(record))
        return json.dumps(records, ensure_ascii=False, sort_keys=True)

    @server.resource("paleoast://snapshot/{snapshot_id}/result/{run_id}")
    @resource_errors
    def snapshot_result(snapshot_id: str, run_id: str) -> str:
        snapshot_root = _snapshot_root(root, snapshot_id)
        record = _read_result(snapshot_root, run_id)
        return json.dumps(record, ensure_ascii=False, sort_keys=True)

    @server.resource("paleoast://snapshot/{snapshot_id}/artifact/{artifact_path}")
    @resource_errors
    def snapshot_artifact(snapshot_id: str, artifact_path: str) -> bytes:
        snapshot_root = _snapshot_root(root, snapshot_id)
        relative = safe_relative_path(unquote(artifact_path))
        target = checked_project_path(snapshot_root, relative)
        try:
            return target.read_bytes()
        except FileNotFoundError as exc:
            raise AgentError("artifact_not_found", f"Unknown artifact: {relative.as_posix()}") from exc

    server._paleoast_jobs = jobs
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paleoast-agent-mcp", description="PaleoAST local stdio MCP adapter")
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args(argv)
    ProjectStore(args.project).load()
    try:
        server = build_server(args.project)
    except ModuleNotFoundError as exc:
        if exc.name == "mcp" or (exc.name is not None and exc.name.startswith("mcp.")):
            print(
                "MCP support requires the optional agent extra; install paleoast[agent].",
                file=sys.stderr,
            )
            return 2
        raise
    try:
        server.run(transport="stdio")
    finally:
        server._paleoast_jobs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
