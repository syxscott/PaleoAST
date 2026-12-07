from __future__ import annotations

import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any

from .errors import AgentError
from .hashing import hash_tree
from .paths import checked_project_path, ensure_tree_within_root
from .project import HASH_EXCLUDES, ProjectStore

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def checked_identifier(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_IDENTIFIER.fullmatch(value):
        raise AgentError("invalid_identifier", "Snapshot identifiers must be short safe path segments")
    return value


def _remove_partial_target(target: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink(missing_ok=True)
        return
    if not target.exists():
        return

    def make_writable_and_retry(function, path, exc_info):
        os.chmod(path, stat.S_IRWXU)
        function(path)

    try:
        shutil.rmtree(target, onerror=make_writable_and_retry)
    except FileNotFoundError:
        pass


class SnapshotService:
    def __init__(self, store: ProjectStore) -> None:
        self.store = store

    def _snapshot_path(self, snapshot_id: str) -> Path:
        identifier = checked_identifier(snapshot_id)
        root = self.store.root.resolve()
        snapshots_root = checked_project_path(root, "snapshots")
        target = snapshots_root / identifier
        try:
            resolved = target.resolve()
        except (OSError, RuntimeError) as exc:
            raise AgentError("path_escape", f"Snapshot path cannot be resolved safely: {identifier}") from exc
        if not resolved.is_relative_to(root):
            raise AgentError("path_escape", f"Snapshot path escapes the project root: {identifier}")
        return target

    @staticmethod
    def _ensure_available(target: Path, identifier: str) -> None:
        if target.exists() or target.is_symlink():
            raise AgentError("snapshot_exists", f"Snapshot already exists: {identifier}")

    def create(self, snapshot_id: str) -> dict[str, Any]:
        identifier = checked_identifier(snapshot_id)
        target = self._snapshot_path(identifier)
        self._ensure_available(target, identifier)
        ensure_tree_within_root(self.store.root)
        try:
            shutil.copytree(
                self.store.root,
                target,
                ignore=shutil.ignore_patterns(*HASH_EXCLUDES),
                symlinks=True,
            )
            ensure_tree_within_root(target)
            return {"snapshot_id": identifier, "hash": self.hash(identifier)}
        except Exception:
            _remove_partial_target(target)
            raise

    def create_working_copy(self, base_snapshot_id: str, working_snapshot_id: str) -> Path:
        source = self._snapshot_path(base_snapshot_id)
        target = self._snapshot_path(working_snapshot_id)
        if not source.is_dir():
            raise AgentError("snapshot_not_found", f"Unknown base snapshot: {base_snapshot_id}")
        self._ensure_available(target, working_snapshot_id)
        ensure_tree_within_root(source)
        try:
            shutil.copytree(source, target, symlinks=True)
            ensure_tree_within_root(target)
        except Exception:
            _remove_partial_target(target)
            raise
        return target

    def hash(self, snapshot_id: str) -> str:
        snapshot = self._snapshot_path(snapshot_id)
        if not snapshot.is_dir():
            raise AgentError("snapshot_not_found", f"Unknown snapshot: {snapshot_id}")
        return hash_tree(snapshot, HASH_EXCLUDES)
