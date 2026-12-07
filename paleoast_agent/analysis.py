from __future__ import annotations

import inspect
import platform
import random
import time
import traceback
import types
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import numpy as np

from plugins.base import AnalysisResult

from .artifacts import ArtifactService
from .catalog import CatalogService
from .errors import AgentError
from .hashing import hash_file, sha256_bytes
from .jsoncodec import dumps_canonical, to_jsonable
from .matrix_codec import encode_matrix
from .project import ProjectStore, utc_now
from .runs import RunRecord

try:
    APP_VERSION = version("paleoast")
except PackageNotFoundError:
    APP_VERSION = "unknown"


@contextmanager
def seeded_random(seed: int | None) -> Iterator[None]:
    if seed is None:
        yield
        return
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _matches_annotation(value: Any, annotation: Any) -> bool:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return True
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return _matches_annotation(value, arguments[0])
    if origin in (Union, types.UnionType):
        return any(_matches_annotation(value, item) for item in arguments)
    if origin is Literal:
        return any(type(value) is type(item) and value == item for item in arguments)
    if annotation is None or annotation is type(None):
        return value is None
    if annotation is bool:
        return type(value) is bool
    if annotation is int:
        return type(value) is int
    if annotation is float:
        return type(value) in (int, float)
    if annotation is str:
        return isinstance(value, str)
    if origin in (list, set, frozenset):
        if not isinstance(value, list):
            return False
        return not arguments or all(_matches_annotation(item, arguments[0]) for item in value)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            return False
        if not arguments:
            return True
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return all(_matches_annotation(item, arguments[0]) for item in value)
        return len(value) == len(arguments) and all(
            _matches_annotation(item, expected) for item, expected in zip(value, arguments, strict=True)
        )
    if origin in (dict, Mapping):
        if not isinstance(value, dict):
            return False
        if len(arguments) < 2:
            return True
        return all(
            _matches_annotation(key, arguments[0]) and _matches_annotation(item, arguments[1])
            for key, item in value.items()
        )
    if origin is Sequence:
        if not isinstance(value, (list, tuple)):
            return False
        return not arguments or all(_matches_annotation(item, arguments[0]) for item in value)
    if isinstance(annotation, type) and annotation.__module__ == "builtins":
        return isinstance(value, annotation)
    return True


class AnalysisService:
    def __init__(self) -> None:
        self.catalog = CatalogService()

    def _validate_parameters(self, plugin: Any, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise AgentError("invalid_parameters", "Analysis parameters must be a JSON object")
        signature = plugin.parameter_signature()
        try:
            signature.bind(**params)
        except TypeError as exc:
            raise AgentError("invalid_parameters", str(exc)) from exc
        try:
            normalized = to_jsonable(params)
        except AgentError as exc:
            raise AgentError("invalid_parameters", str(exc)) from exc
        for name, value in normalized.items():
            parameter = signature.parameters.get(name)
            if parameter is not None and not _matches_annotation(value, parameter.annotation):
                raise AgentError("invalid_parameters", f"Parameter {name!r} must match {parameter.annotation}")
        return normalized

    def run(
        self,
        working_root: Path,
        analysis: str,
        params: dict[str, Any],
        seed: int | None = None,
    ) -> RunRecord:
        project = ProjectStore(working_root).load()
        plugin = self.catalog.registry.get(analysis)
        if plugin is None:
            raise AgentError("analysis_not_found", f"Unknown analysis: {analysis}")
        normalized_params = self._validate_parameters(plugin, params)

        run_id = f"{utc_now().replace(':', '').replace('+', '')}_{uuid.uuid4().hex[:8]}"
        input_hash = sha256_bytes(dumps_canonical(encode_matrix(project.matrix)).encode("utf-8"))
        started_at = utc_now()
        started_clock = time.monotonic()
        try:
            with seeded_random(seed):
                outcome = plugin.analyze(project.matrix.data, **params)
            payload = outcome.data if isinstance(outcome, AnalysisResult) else outcome
            success = outcome.success if isinstance(outcome, AnalysisResult) else True
            summary = ""
            warnings: list[str] = []
            if isinstance(outcome, AnalysisResult):
                summary = str(outcome.metadata.get("summary", ""))
                raw_warnings = outcome.metadata.get("warnings", getattr(payload, "warnings", []))
                warnings = (
                    []
                    if raw_warnings is None
                    else [str(item) for item in raw_warnings]
                    if isinstance(raw_warnings, (list, tuple))
                    else [str(raw_warnings)]
                )
            if not summary:
                summary_method = getattr(payload, "summary", None)
                if callable(summary_method):
                    try:
                        summary = str(summary_method())
                    except Exception:
                        summary = ""
            data = to_jsonable(payload)
        except Exception as exc:
            record = RunRecord(
                run_id=run_id,
                analysis=analysis,
                status="failed",
                summary="",
                error={
                    "code": "analysis_failed",
                    "message": str(exc),
                    "details": {},
                    "retryable": False,
                    "traceback": None,
                },
                input_hash=input_hash,
                params=normalized_params,
                seed=seed,
                started_at=started_at,
                finished_at=utc_now(),
                duration_s=time.monotonic() - started_clock,
            )
            self._write(working_root, record, traceback.format_exc())
            raise AgentError("analysis_failed", str(exc), {"run_id": run_id}) from exc

        record = RunRecord(
            run_id=run_id,
            analysis=analysis,
            status="succeeded" if success else "failed",
            summary=summary,
            data=data,
            warnings=warnings,
            payload=payload,
            error=None
            if success
            else {
                "code": "analysis_failed",
                "message": str(outcome.error),
                "details": {},
                "retryable": False,
                "traceback": None,
            },
            input_hash=input_hash,
            params=normalized_params,
            seed=seed,
            started_at=started_at,
            finished_at=utc_now(),
            duration_s=time.monotonic() - started_clock,
        )
        self._write(working_root, record)
        if not success:
            raise AgentError("analysis_failed", str(outcome.error), {"run_id": run_id})
        ArtifactService().save(working_root, record, payload, project.matrix)
        return record

    def run_workflow(
        self,
        working_root: Path,
        steps: list[dict[str, Any]],
        seed: int | None = None,
        on_record: Callable[[RunRecord], None] | None = None,
    ) -> list[RunRecord]:
        if not isinstance(steps, list):
            raise AgentError("invalid_workflow", "Workflow steps must be a list")
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or not isinstance(step.get("analysis"), str):
                raise AgentError("invalid_workflow", f"Workflow step {index} must name an analysis")
            if not isinstance(step.get("params", {}), dict):
                raise AgentError("invalid_workflow", f"Workflow step {index} params must be an object")
            plugin = self.catalog.registry.get(step["analysis"])
            if plugin is None:
                raise AgentError("analysis_not_found", f"Unknown analysis: {step['analysis']}")
            self._validate_parameters(plugin, step.get("params", {}))
        try:
            recipe_steps = to_jsonable(steps)
        except AgentError as exc:
            raise AgentError("invalid_workflow", str(exc)) from exc
        store = ProjectStore(working_root)
        store.load()
        store.write_json(
            store.root / "workflows" / "recipe.json",
            {"format": "paleoast_recipe_v1", "steps": recipe_steps},
        )
        records: list[RunRecord] = []
        for step in steps:
            record = self.run(working_root, step["analysis"], step.get("params", {}), seed)
            records.append(record)
            if on_record is not None:
                on_record(record)
        return records

    def _write(self, working_root: Path, record: RunRecord, failure_log: str | None = None) -> None:
        store = ProjectStore(working_root)
        result_path = store.root / "results" / f"{record.run_id}.json"
        store.write_json(result_path, record.to_dict())
        artifact_paths = [("result", result_path)]
        if record.status == "failed":
            log_path = store.root / "results" / f"{record.run_id}.log"
            log_path.write_text(
                failure_log or f"{record.error['code']}: {record.error['message']}\n",
                encoding="utf-8",
            )
            artifact_paths.append(("failure_log", log_path))
        manifest = {
            "format": "paleoast_run_manifest_v1",
            "run_id": record.run_id,
            "analysis": record.analysis,
            "params": record.params,
            "input_hash": record.input_hash,
            "software": {"paleoast": APP_VERSION, "python": platform.python_version()},
            "started_at": record.started_at,
            "finished_at": record.finished_at,
            "duration_s": record.duration_s,
            "seed": record.seed,
            "seed_reason": None if record.seed is not None else "caller_did_not_supply_seed",
            "status": record.status,
            "warnings": record.warnings,
            "error": record.error,
            "artifacts": [
                {
                    "path": path.relative_to(store.root).as_posix(),
                    "kind": kind,
                    "sha256": hash_file(path),
                }
                for kind, path in artifact_paths
            ],
        }
        store.write_json(store.root / "manifests" / f"{record.run_id}.json", manifest)
        project = store.load()
        project.manifest["history"].append(
            {"run_id": record.run_id, "analysis": record.analysis, "status": record.status}
        )
        project.manifest["revision"] += 1
        store.save(project)
