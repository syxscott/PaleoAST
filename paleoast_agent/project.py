from __future__ import annotations

import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.data_matrix import DataMatrix

from .errors import AgentError
from .hashing import hash_tree
from .jsoncodec import dumps_canonical, loads_strict, to_jsonable
from .matrix_codec import decode_matrix, encode_matrix
from .paths import (
    atomic_write_text,
    checked_output_path,
    checked_project_path,
    is_protected_project_path,
    publish_files,
    safe_relative_path,
)

PROJECT_FORMAT = "paleoast_project_v1"
PROJECT_SCHEMA_VERSION = 1
GUI_RESULT_FORMAT = "paleoast_gui_result_v1"
HASH_EXCLUDES = ("snapshots", "patches", "audit.jsonl", "agent-bridge.json", ".paleoast")


@dataclass(frozen=True)
class Project:
    root: Path
    manifest: dict[str, Any]
    matrix: DataMatrix


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ProjectStore:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    def create(
        self,
        name: str,
        matrix: DataMatrix,
        initial_results: dict[str, Any] | None = None,
    ) -> Project:
        if self.root.exists() and any(self.root.iterdir()):
            raise AgentError("project_exists", f"Project directory is not empty: {self.root}")
        if not isinstance(name, str) or not name:
            raise AgentError("invalid_project", "Project name must be a non-empty string")
        if initial_results is not None and not isinstance(initial_results, dict):
            raise AgentError("invalid_parameters", "Initial results must be an object")

        matrix_payload = encode_matrix(matrix)
        dumps_canonical(matrix_payload)
        prepared_results: list[tuple[str, dict[str, Any]]] = []
        result_names: set[str] = set()
        for key, value in (initial_results or {}).items():
            if not isinstance(key, str):
                raise AgentError("invalid_parameters", "Initial result keys must be strings")
            safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:80] or "result"
            filename = f"gui_{safe_key}.json"
            normalized_filename = filename.casefold()
            if normalized_filename in result_names:
                raise AgentError(
                    "result_name_collision", f"Initial result names collide after sanitization: {filename}"
                )
            result_names.add(normalized_filename)
            payload = to_jsonable(value)
            dumps_canonical(payload)
            prepared_results.append((filename, {"format": GUI_RESULT_FORMAT, "cache_key": key, "value": payload}))

        now = utc_now()
        manifest = {
            "format": PROJECT_FORMAT,
            "schema_version": PROJECT_SCHEMA_VERSION,
            "name": name,
            "created_at": now,
            "updated_at": now,
            "revision": 1,
            "current_state": {"matrix": "data/matrix.json", "workflow": "workflows/recipe.json"},
            "history": [],
        }
        dumps_canonical(manifest)
        recipe_payload = {"format": "paleoast_recipe_v1", "steps": []}
        dumps_canonical(recipe_payload)
        project = Project(self.root, manifest, matrix)
        directories = ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast")
        root_existed = self.root.exists()
        try:
            for directory in directories:
                (self.root / directory).mkdir(parents=True, exist_ok=True)
            self.write_json_at("data/matrix.json", matrix_payload)
            self.write_json_at("workflows/recipe.json", recipe_payload)
            for filename, payload in prepared_results:
                self.write_json_at(Path("results") / filename, payload)
            self.save(project)
        except BaseException:
            self._cleanup_failed_create(root_existed, directories)
            raise
        return project

    def _cleanup_failed_create(self, root_existed: bool, directories: tuple[str, ...]) -> None:
        if not root_existed:
            shutil.rmtree(self.root, ignore_errors=True)
            return
        for directory in directories:
            shutil.rmtree(self.root / directory, ignore_errors=True)
        for filename in (
            "project.json",
            "project.json.tmp",
            "project.json.tmp.tmp",
            "agent-bridge.json",
            "audit.jsonl",
        ):
            (self.root / filename).unlink(missing_ok=True)

    @staticmethod
    def _validate_timestamp(value: Any, field: str) -> None:
        if not isinstance(value, str):
            raise AgentError("invalid_project", f"Project {field} must be an ISO timestamp")
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise AgentError("invalid_project", f"Project {field} must be an ISO timestamp") from exc

    @classmethod
    def _validate_manifest(cls, manifest: Any) -> None:
        if not isinstance(manifest, dict) or manifest.get("format") != PROJECT_FORMAT:
            raise AgentError("invalid_project", "Unsupported project format")
        schema_version = manifest.get("schema_version")
        if type(schema_version) is not int:
            raise AgentError("invalid_project", "Project schema version must be an integer")
        if schema_version != PROJECT_SCHEMA_VERSION:
            raise AgentError("unsupported_project_version", "Project schema version is not supported")
        required = {"name", "created_at", "updated_at", "revision", "current_state", "history"}
        if not required <= set(manifest):
            raise AgentError("invalid_project", "Project manifest is incomplete")
        if not isinstance(manifest["name"], str) or not manifest["name"]:
            raise AgentError("invalid_project", "Project name must be a non-empty string")
        cls._validate_timestamp(manifest["created_at"], "created_at")
        cls._validate_timestamp(manifest["updated_at"], "updated_at")
        if type(manifest["revision"]) is not int or manifest["revision"] < 1:
            raise AgentError("invalid_project", "Project revision must be a positive integer")
        if not isinstance(manifest["history"], list) or not all(
            isinstance(entry, dict) for entry in manifest["history"]
        ):
            raise AgentError("invalid_project", "Project history must be a list of objects")
        current_state = manifest["current_state"]
        if not isinstance(current_state, dict):
            raise AgentError("invalid_project", "Project current_state must be an object")
        for field in ("matrix", "workflow"):
            if field in current_state and not isinstance(current_state[field], str):
                raise AgentError("invalid_project", f"Project current_state {field} must be a path string")
        for field in ("results", "figures", "manifests"):
            if field not in current_state:
                continue
            entries = current_state[field]
            if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
                raise AgentError("invalid_project", f"Project current_state {field} must be a list of paths")
            for entry in entries:
                relative = safe_relative_path(entry)
                if is_protected_project_path(relative):
                    raise AgentError("invalid_project", "Project state cannot reference infrastructure paths")

    def load(self, root: Path | None = None) -> Project:
        base = Path(root).resolve() if root is not None else self.root
        manifest_path = checked_output_path(base, "project.json")
        try:
            manifest = loads_strict(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise AgentError("invalid_project", "Project manifest is missing") from exc
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_project", "Project manifest is not valid UTF-8") from exc
        self._validate_manifest(manifest)
        matrix_relative = manifest["current_state"].get("matrix", "data/matrix.json")
        matrix_path = checked_project_path(base, matrix_relative)
        try:
            matrix_payload = loads_strict(matrix_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise AgentError("invalid_project", "Project matrix is missing") from exc
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_matrix", "Project matrix is not valid UTF-8") from exc
        matrix = decode_matrix(matrix_payload)
        return Project(base, manifest, matrix)

    def prepare_save(
        self, project: Project, additional_paths: Iterable[str] = ()
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self._validate_manifest(project.manifest)
        matrix_relative = project.manifest["current_state"].get("matrix", "data/matrix.json")
        checked_project_path(project.root, matrix_relative)
        for directory in ("results", "figures", "manifests"):
            checked_output_path(project.root, directory)
        matrix_payload = encode_matrix(project.matrix)
        project.manifest["updated_at"] = utc_now()
        additional = list(additional_paths)
        project.manifest["current_state"]["results"] = sorted(
            {path.relative_to(project.root).as_posix() for path in (project.root / "results").glob("*.json")}
            | {path for path in additional if path.startswith("results/") and path.endswith(".json")}
        )
        project.manifest["current_state"]["figures"] = sorted(
            {path.relative_to(project.root).as_posix() for path in (project.root / "figures").glob("*.*")}
            | {path for path in additional if path.startswith("figures/")}
        )
        project.manifest["current_state"]["manifests"] = sorted(
            {path.relative_to(project.root).as_posix() for path in (project.root / "manifests").glob("*.json")}
            | {path for path in additional if path.startswith("manifests/") and path.endswith(".json")}
        )
        return project.manifest, matrix_payload

    def save(self, project: Project) -> None:
        manifest, matrix_payload = self.prepare_save(project)
        matrix_relative = project.manifest["current_state"].get("matrix", "data/matrix.json")
        publish_files(
            project.root,
            (
                ("project.json", dumps_canonical(manifest).encode("utf-8")),
                (matrix_relative, dumps_canonical(matrix_payload).encode("utf-8")),
            ),
        )

    def write_json_at(self, relative: str | Path, payload: Any) -> None:
        destination = checked_output_path(self.root, relative)
        self.write_json(destination, payload)

    def load_results(self) -> dict[str, Any]:
        project = self.load()
        checked_output_path(project.root, "results")
        restored: dict[str, Any] = {}
        for path in sorted((project.root / "results").glob("*.json")):
            relative = path.relative_to(project.root)
            checked_output_path(project.root, relative)
            payload = loads_strict(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("format") == GUI_RESULT_FORMAT:
                cache_key = payload.get("cache_key")
                if not isinstance(cache_key, str) or "value" not in payload:
                    raise AgentError("invalid_project", "Stored GUI result envelope is invalid")
                restored[cache_key] = payload["value"]
            else:
                stem = path.stem
                restored[stem[4:] if stem.startswith("gui_") else stem] = payload
        return restored

    def summary(self) -> dict[str, Any]:
        project = self.load()
        return {
            "name": project.manifest["name"],
            "revision": project.manifest["revision"],
            "shape": [project.matrix.n_samples, project.matrix.n_variables],
            "row_labels": project.matrix.row_labels[:20],
            "col_labels": project.matrix.col_labels[:20],
            "runs": len(project.manifest.get("history", [])),
        }

    def hash(self) -> str:
        return hash_tree(self.root, HASH_EXCLUDES)

    @staticmethod
    def write_json(path: Path, payload: Any) -> None:
        atomic_write_text(path, dumps_canonical(payload))
