from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.data_matrix import DataMatrix

from .errors import AgentError
from .hashing import hash_tree
from .jsoncodec import dumps_canonical, loads_strict, to_jsonable
from .matrix_codec import decode_matrix, encode_matrix
from .paths import checked_project_path

PROJECT_FORMAT = "paleoast_project_v1"
PROJECT_SCHEMA_VERSION = 1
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
        for directory in ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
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
        project = Project(self.root, manifest, matrix)
        self.write_json(self.root / "data" / "matrix.json", encode_matrix(matrix))
        self.write_json(self.root / "workflows" / "recipe.json", {"format": "paleoast_recipe_v1", "steps": []})
        for key, value in (initial_results or {}).items():
            safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))[:80] or "result"
            self.write_json(self.root / "results" / f"gui_{safe_key}.json", to_jsonable(value))
        self.save(project)
        return project

    def load(self, root: Path | None = None) -> Project:
        base = Path(root).resolve() if root is not None else self.root
        manifest = loads_strict((base / "project.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format") != PROJECT_FORMAT:
            raise AgentError("invalid_project", "Unsupported project format")
        if manifest.get("schema_version") != PROJECT_SCHEMA_VERSION:
            raise AgentError("unsupported_project_version", "Project schema version is not supported")
        required = {"name", "created_at", "updated_at", "revision", "current_state", "history"}
        if not required <= set(manifest):
            raise AgentError("invalid_project", "Project manifest is incomplete")
        if not isinstance(manifest["current_state"], dict):
            raise AgentError("invalid_project", "Project current_state must be an object")
        matrix_relative = manifest["current_state"].get("matrix", "data/matrix.json")
        matrix_path = checked_project_path(base, matrix_relative)
        matrix = decode_matrix(loads_strict(matrix_path.read_text(encoding="utf-8")))
        return Project(base, manifest, matrix)

    def save(self, project: Project) -> None:
        project.manifest["updated_at"] = utc_now()
        project.manifest["current_state"]["results"] = sorted(
            path.relative_to(project.root).as_posix() for path in (project.root / "results").glob("*.json")
        )
        project.manifest["current_state"]["figures"] = sorted(
            path.relative_to(project.root).as_posix() for path in (project.root / "figures").glob("*.*")
        )
        project.manifest["current_state"]["manifests"] = sorted(
            path.relative_to(project.root).as_posix() for path in (project.root / "manifests").glob("*.json")
        )
        self.write_json(project.root / "project.json", project.manifest)
        matrix_path = checked_project_path(
            project.root, project.manifest["current_state"].get("matrix", "data/matrix.json")
        )
        self.write_json(matrix_path, encode_matrix(project.matrix))

    def load_results(self) -> dict[str, Any]:
        project = self.load()
        return {
            path.stem: loads_strict(path.read_text(encoding="utf-8"))
            for path in sorted((project.root / "results").glob("*.json"))
        }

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
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(dumps_canonical(payload), encoding="utf-8")
        os.replace(temporary, path)
