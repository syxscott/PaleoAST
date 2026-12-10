from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from uuid import uuid4

from .audit import AuditLog
from .errors import AgentError
from .hashing import (
    HASH_VERSION,
    LEGACY_HASH_VERSION,
    hash_file,
    hash_path,
    hash_tree,
    is_directory_symlink,
    is_symlink_path,
)
from .job_store import JobStore
from .jsoncodec import loads_strict
from .locking import project_activity
from .paths import (
    checked_output_path,
    checked_project_path,
    ensure_tree_within_root,
    is_protected_project_path,
    normalized_path_key,
    safe_relative_path,
)
from .project import HASH_EXCLUDES, Project, ProjectStore
from .snapshots import SnapshotService, checked_identifier

PATCH_FORMAT = "paleoast_patch_v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_OPS = {"add", "modify", "delete"}
_RUN_SUMMARY_FIELDS = ("run_id", "analysis", "status", "summary", "warnings", "error")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _validate_link_target(target: str) -> None:
    windows = PureWindowsPath(target)
    if PurePosixPath(target).is_absolute() or windows.is_absolute() or windows.drive or windows.root:
        raise AgentError("invalid_patch", "Patch link targets must be relative to the snapshot root")


def _hash_version(payload: dict[str, Any]) -> int:
    version = payload.get("hash_version", LEGACY_HASH_VERSION)
    if isinstance(version, bool) or not isinstance(version, int) or version not in {LEGACY_HASH_VERSION, HASH_VERSION}:
        raise AgentError("invalid_patch", "Unsupported hash version")
    return version


def _hash_project(store: ProjectStore, version: int) -> str:
    return hash_tree(store.root, HASH_EXCLUDES, version=version)


def _hash_snapshot(store: ProjectStore, snapshot_id: str, version: int) -> str:
    identifier = checked_identifier(snapshot_id)
    snapshot = checked_project_path(store.root, Path("snapshots") / identifier)
    if not snapshot.is_dir():
        raise AgentError("snapshot_not_found", f"Unknown snapshot: {snapshot_id}")
    return hash_tree(snapshot, HASH_EXCLUDES, version=version)


class PatchService:
    @staticmethod
    def create(project_root: Path, base_snapshot_id: str, working_snapshot_id: str, patch_id: str) -> dict[str, Any]:
        if not isinstance(patch_id, str) or not _SAFE_ID.fullmatch(patch_id):
            raise AgentError("invalid_identifier", "Invalid patch identifier")
        store = ProjectStore(project_root)
        patch_path = checked_project_path(store.root, Path("patches") / f"{patch_id}.json")
        if patch_path.exists() or patch_path.is_symlink():
            raise AgentError("patch_exists", f"Patch already exists: {patch_id}")
        base_id = checked_identifier(base_snapshot_id)
        working_id = checked_identifier(working_snapshot_id)
        base = checked_project_path(store.root, Path("snapshots") / base_id)
        working = checked_project_path(store.root, Path("snapshots") / working_id)
        if not base.is_dir() or not working.is_dir():
            raise AgentError("snapshot_not_found", "Base or working snapshot is missing")
        ensure_tree_within_root(base)
        ensure_tree_within_root(working)
        base_files = {
            path.relative_to(base).as_posix(): path
            for path in base.rglob("*")
            if path.is_file() or is_symlink_path(path)
        }
        working_files = {
            path.relative_to(working).as_posix(): path
            for path in working.rglob("*")
            if path.is_file() or is_symlink_path(path)
        }

        def change_record(op: str, relative: str, source: Path, source_root: Path) -> dict[str, Any]:
            change: dict[str, Any] = {
                "op": op,
                "path": relative,
                "sha256": hash_path(source, HASH_EXCLUDES, root=source_root),
            }
            if is_symlink_path(source):
                target = os.readlink(source)
                _validate_link_target(target)
                change["link_target"] = target
                change["link_is_directory"] = is_directory_symlink(source)
            return change

        changes: list[dict[str, Any]] = []
        for relative in sorted(set(base_files) | set(working_files)):
            if is_protected_project_path(relative):
                continue
            safe_relative_path(relative)
            if relative not in working_files:
                changes.append(change_record("delete", relative, base_files[relative], base))
            elif relative not in base_files:
                changes.append(change_record("add", relative, working_files[relative], working))
            else:
                base_hash = hash_path(base_files[relative], HASH_EXCLUDES, root=base)
                working_hash = hash_path(working_files[relative], HASH_EXCLUDES, root=working)
                if base_hash != working_hash:
                    changes.append(change_record("modify", relative, working_files[relative], working))
        matrix_path = checked_project_path(working, "data/matrix.json")
        if not matrix_path.is_file():
            raise AgentError("snapshot_not_found", "Working snapshot matrix is missing")
        patch = {
            "format": PATCH_FORMAT,
            "hash_version": HASH_VERSION,
            "patch_id": patch_id,
            "base_snapshot_id": base_id,
            "working_snapshot_id": working_id,
            "base_hash": _hash_snapshot(store, base_id, HASH_VERSION),
            "input_hash": hash_file(matrix_path),
            "changes": changes,
        }
        store.write_json_at(Path("patches") / f"{patch_id}.json", patch)
        return patch

    @staticmethod
    def _patch_path(root: Path, patch_id: str) -> Path:
        if not isinstance(patch_id, str) or not _SAFE_ID.fullmatch(patch_id):
            raise AgentError("invalid_identifier", "Invalid patch identifier")
        return checked_output_path(root, Path("patches") / f"{patch_id}.json")

    @staticmethod
    def patch_hash(project_root: Path, patch_id: str) -> str:
        root = ProjectStore(project_root).root
        patch_path = PatchService._patch_path(root, patch_id)
        try:
            return hash_file(patch_path)
        except FileNotFoundError as exc:
            raise AgentError("patch_not_found", f"Unknown patch: {patch_id}") from exc

    @staticmethod
    def _verify_patch_hash(root: Path, patch_id: str, expected_hash: str | None) -> None:
        if expected_hash is None:
            return
        try:
            actual_hash = PatchService.patch_hash(root, patch_id)
        except AgentError as exc:
            if exc.code != "patch_not_found":
                raise
            actual_hash = None
        if actual_hash != expected_hash:
            raise AgentError(
                "stale_approval",
                "Patch changed after GUI approval",
                {"expected_hash": expected_hash, "actual_hash": actual_hash},
            )

    @staticmethod
    def _checked_change_path(root: Path, value: str) -> Path:
        if is_protected_project_path(value):
            raise AgentError("invalid_patch", "Patch cannot modify root infrastructure paths")
        relative = safe_relative_path(value)
        canonical = checked_project_path(root, relative)
        canonical_relative = canonical.relative_to(root.resolve())
        if is_protected_project_path(canonical_relative):
            raise AgentError("invalid_patch", "Patch cannot modify root infrastructure paths")
        return relative

    @staticmethod
    def _checked_source_path(root: Path, relative: str | Path) -> Path:
        text = relative.as_posix() if isinstance(relative, Path) else relative
        checked_project_path(root, text)
        return root.resolve() / safe_relative_path(text)

    @staticmethod
    def _ensure_no_active_jobs(store: ProjectStore) -> None:
        jobs = JobStore(store.root)
        jobs.mark_interrupted()
        offset = 0
        while True:
            page = jobs.list(limit=100, offset=offset)
            if any(item.get("status") in {"queued", "running"} for item in page["items"]):
                raise AgentError("snapshot_busy", "Project has an active job")
            next_offset = page["next_offset"]
            if next_offset is None:
                return
            offset = next_offset

    @staticmethod
    def _verify_backup_hash(
        store: ProjectStore, backup_id: str, journal: dict[str, Any], expected_hash: str | None
    ) -> None:
        recorded_hash = journal.get("backup_hash")
        if expected_hash is None and "backup_hash" not in journal:
            return
        actual_hash = _hash_snapshot(store, backup_id, _hash_version(journal))
        expected = expected_hash if expected_hash is not None else recorded_hash
        if (
            not _is_sha256(recorded_hash)
            or (expected_hash is not None and recorded_hash != expected_hash)
            or actual_hash != expected
        ):
            raise AgentError(
                "stale_approval",
                "Backup snapshot changed after GUI approval",
                {"expected_hash": expected, "actual_hash": actual_hash},
            )

    @staticmethod
    def preview(project_root: Path, patch_id: str) -> dict[str, Any]:
        store = ProjectStore(project_root)
        patch_hash = PatchService.patch_hash(store.root, patch_id)
        patch = PatchService._load(store.root, patch_id)
        runs: list[dict[str, Any]] = []
        figures: list[str] = []
        warnings: list[str] = []
        working_root = checked_project_path(store.root, Path("snapshots") / patch["working_snapshot_id"])
        if not working_root.is_dir():
            raise AgentError("snapshot_not_found", "Working snapshot is missing")
        for change in patch["changes"]:
            relative = safe_relative_path(change["path"])
            source = PatchService._checked_source_path(working_root, relative)
            if change["op"] == "delete":
                continue
            if "link_target" in change:
                if not is_symlink_path(source):
                    PatchService._raise_content_mismatch(relative.as_posix(), change["sha256"], None)
            elif not source.is_file():
                PatchService._raise_content_mismatch(relative.as_posix(), change["sha256"], None)
            if source.is_file() and change["path"].startswith("results/") and change["path"].endswith(".json"):
                run = loads_strict(source.read_text(encoding="utf-8"))
                if not isinstance(run, dict):
                    raise AgentError("invalid_patch", "Patch run result must be an object")
                run_warnings = run.get("warnings", [])
                if isinstance(run_warnings, list):
                    warnings.extend(str(item) for item in run_warnings)
                runs.append({field: run.get(field) for field in _RUN_SUMMARY_FIELDS})
            if change["path"].startswith("figures/"):
                figures.append(change["path"])
        return {
            "patch_id": patch_id,
            "base_snapshot_id": patch["base_snapshot_id"],
            "working_snapshot_id": patch["working_snapshot_id"],
            "base_hash": patch["base_hash"],
            "hash_version": _hash_version(patch),
            "patch_hash": patch_hash,
            "changes": patch["changes"],
            "runs": runs,
            "figures": figures,
            "warnings": warnings,
        }

    @staticmethod
    def validate(project_root: Path, patch_id: str, current_hash: str | None = None) -> dict[str, Any]:
        store = ProjectStore(project_root)
        patch = PatchService._load(store.root, patch_id)
        hash_version = _hash_version(patch)
        actual_base_hash = _hash_snapshot(store, patch["base_snapshot_id"], hash_version)
        if actual_base_hash != patch["base_hash"]:
            raise AgentError(
                "baseline_conflict",
                "Base snapshot differs from the patch baseline",
                {"expected_hash": patch["base_hash"], "actual_hash": actual_base_hash},
            )
        actual_hash = current_hash if current_hash is not None else _hash_project(store, hash_version)
        if actual_hash != patch["base_hash"]:
            raise AgentError(
                "baseline_conflict",
                "Current project differs from the patch baseline",
                {"expected_hash": patch["base_hash"], "actual_hash": actual_hash},
            )
        base = checked_project_path(store.root, Path("snapshots") / patch["base_snapshot_id"])
        working = checked_project_path(store.root, Path("snapshots") / patch["working_snapshot_id"])
        if not working.is_dir():
            raise AgentError("snapshot_not_found", "Working snapshot is missing")
        matrix_path = checked_project_path(working, "data/matrix.json")
        PatchService._verify_hash(matrix_path, patch["input_hash"], "data/matrix.json")
        for change in patch["changes"]:
            relative = safe_relative_path(change["path"])
            source_root = base if change["op"] == "delete" else working
            source = PatchService._checked_source_path(source_root, relative)
            PatchService._verify_hash(
                source,
                change["sha256"],
                relative.as_posix(),
                change,
                root=source_root,
                hash_version=hash_version,
            )
        return {"valid": True, "patch_id": patch_id, "current_hash": actual_hash}

    @staticmethod
    def apply(
        project_root: Path,
        patch_id: str,
        approval_id: str,
        expected_patch_hash: str | None = None,
    ) -> dict[str, Any]:
        with project_activity(project_root, exclusive=True):
            PatchService._ensure_no_active_jobs(ProjectStore(project_root))
            return PatchService._apply(project_root, patch_id, approval_id, expected_patch_hash)

    @staticmethod
    def _apply(
        project_root: Path,
        patch_id: str,
        approval_id: str,
        expected_patch_hash: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(approval_id, str) or not approval_id.strip():
            raise AgentError("approval_required", "GUI approval is required before applying a patch")
        store = ProjectStore(project_root)
        PatchService._verify_patch_hash(store.root, patch_id, expected_patch_hash)
        patch = PatchService._load(store.root, patch_id)
        hash_version = _hash_version(patch)
        PatchService.validate(store.root, patch_id)
        transaction = Path(tempfile.mkdtemp(prefix=f".{store.root.name}-agent-", dir=store.root.parent))
        staging = transaction / "staging"
        old_root = transaction / "old-root"
        backup_id = f"before_apply_{patch_id[:32]}_{uuid4().hex[:8]}"
        preserve_transaction = False
        committed = False
        backup_created = False
        try:
            backup = SnapshotService(store).create(backup_id)
            backup_created = True
            backup_hash = backup["hash"]
            shutil.copytree(store.root, staging, symlinks=True)
            ensure_tree_within_root(staging)
            working = checked_project_path(store.root, Path("snapshots") / patch["working_snapshot_id"])
            PatchService._apply_changes(staging, working, patch["changes"], hash_version=hash_version)
            project = ProjectStore(staging).load()
            PatchService._materialize_managed_matrix(staging, project)
            project.manifest["revision"] += 1
            project.manifest["history"].append({"patch_id": patch_id, "approval_id": approval_id, "status": "applied"})
            ProjectStore(staging).save(project)
            post_apply_hash = _hash_project(ProjectStore(staging), HASH_VERSION)
            journal = {
                "hash_version": HASH_VERSION,
                "patch_id": patch_id,
                "approval_id": approval_id,
                "backup_snapshot": backup_id,
                "backup_hash": backup_hash,
                "post_apply_hash": post_apply_hash,
                "status": "applying",
            }
            ProjectStore(staging).write_json_at(".paleoast/apply-journal.json", journal)
            PatchService.validate(store.root, patch_id)
            PatchService._verify_patch_hash(store.root, patch_id, expected_patch_hash)
            PatchService._swap(store.root, staging, old_root)
            journal["status"] = "applied"
            ProjectStore(store.root).write_json_at(".paleoast/apply-journal.json", journal)
            AuditLog(store.root).record("patch_apply", "gui", "succeeded", {"patch_id": patch_id}, approval_id)
            committed = True
            return {"status": "applied", "patch_id": patch_id, "revision": project.manifest["revision"]}
        except BaseException as exc:
            if old_root.exists():
                try:
                    PatchService._restore_root(store.root, old_root, transaction)
                except BaseException as restore_exc:
                    preserve_transaction = True
                    if isinstance(exc, Exception):
                        raise AgentError(
                            "transaction_recovery_required",
                            "Apply restoration failed; transaction evidence was preserved",
                            {"transaction": str(transaction)},
                        ) from restore_exc
                    raise exc
            elif not store.root.exists():
                preserve_transaction = True
                if isinstance(exc, Exception):
                    raise AgentError(
                        "transaction_recovery_required",
                        "Apply left the project root unavailable; transaction evidence was preserved",
                        {"transaction": str(transaction)},
                    ) from exc
                raise
            if backup_created:
                PatchService._discard_apply_backup(store, backup_id)
            raise
        finally:
            if PatchService._can_cleanup_transaction(store.root, transaction, preserve_transaction, committed):
                shutil.rmtree(transaction, ignore_errors=True)

    @staticmethod
    def _apply_changes(
        staging: Path,
        working: Path,
        changes: list[dict[str, Any]],
        *,
        hash_version: int = HASH_VERSION,
    ) -> None:
        ordered_changes = sorted(
            (change for change in changes if change["op"] == "delete"),
            key=lambda change: change["path"],
        ) + sorted(
            (change for change in changes if change["op"] != "delete"),
            key=lambda change: change["path"],
        )
        link_changes: list[tuple[Path, dict[str, Any], Path]] = []
        for change in ordered_changes:
            relative = PatchService._checked_change_path(staging, change["path"])
            destination = PatchService._transaction_destination(staging, relative)
            if change["op"] == "delete":
                PatchService._remove_path(destination)
                if destination.exists() or destination.is_symlink():
                    raise AgentError("patch_apply_failed", f"Deleted path still exists: {relative.as_posix()}")
                continue
            source = PatchService._checked_source_path(working, relative)
            if "link_target" in change:
                if not is_symlink_path(source):
                    PatchService._raise_content_mismatch(relative.as_posix(), change["sha256"], None)
            elif not source.is_file():
                PatchService._raise_content_mismatch(relative.as_posix(), change["sha256"], None)
            PatchService._prepare_parent(staging, relative)
            PatchService._remove_path(destination)
            if "link_target" in change:
                os.symlink(
                    change["link_target"],
                    destination,
                    target_is_directory=change["link_is_directory"],
                )
                checked_project_path(staging, relative)
                link_changes.append((destination, change, relative))
            else:
                shutil.copy2(source, destination)
                PatchService._verify_hash(
                    destination,
                    change["sha256"],
                    relative.as_posix(),
                    change,
                    root=staging,
                    hash_version=hash_version,
                )
        for destination, change, relative in link_changes:
            PatchService._verify_hash(
                destination,
                change["sha256"],
                relative.as_posix(),
                change,
                root=staging,
                hash_version=hash_version,
            )
        ensure_tree_within_root(staging)

    @staticmethod
    def _materialize_managed_matrix(staging: Path, project: Project) -> None:
        matrix_relative = project.manifest["current_state"].get("matrix", "data/matrix.json")
        matrix_destination = staging / safe_relative_path(matrix_relative)
        if is_symlink_path(matrix_destination):
            matrix_destination.unlink()

    @staticmethod
    def _legacy_post_apply_hash(store: ProjectStore, journal: dict[str, Any], patch_id: str) -> str:
        hash_version = _hash_version(journal)
        patch = PatchService._load(store.root, patch_id)
        backup_id = checked_identifier(journal.get("backup_snapshot"))
        backup = checked_project_path(store.root, Path("snapshots") / backup_id)
        working = checked_project_path(store.root, Path("snapshots") / patch["working_snapshot_id"])
        if not backup.is_dir():
            raise AgentError("backup_missing", "Rollback snapshot is missing")
        if not working.is_dir():
            raise AgentError("snapshot_not_found", "Working snapshot is missing")
        backup_hash = _hash_snapshot(store, backup_id, hash_version)
        recorded_backup_hash = journal.get("backup_hash")
        if _is_sha256(recorded_backup_hash) and recorded_backup_hash != backup_hash:
            raise AgentError("stale_approval", "Backup snapshot changed after GUI approval")
        if patch["base_hash"] != backup_hash:
            raise AgentError("baseline_conflict", "Legacy patch baseline no longer matches its backup snapshot")
        approval_id = journal.get("approval_id")
        if not isinstance(approval_id, str) or not approval_id:
            raise AgentError("invalid_patch", "Legacy apply journal is missing its approval identifier")
        current_project = store.load()
        transaction = Path(tempfile.mkdtemp(prefix=f".{store.root.name}-legacy-", dir=store.root.parent))
        staging = transaction / "staging"
        try:
            shutil.copytree(backup, staging, symlinks=True)
            PatchService._apply_changes(staging, working, patch["changes"], hash_version=hash_version)
            project = ProjectStore(staging).load()
            PatchService._materialize_managed_matrix(staging, project)
            project.manifest["revision"] += 1
            project.manifest["history"].append({"patch_id": patch_id, "approval_id": approval_id, "status": "applied"})
            ProjectStore(staging).save(project)
            manifest_path = staging / "project.json"
            manifest = loads_strict(manifest_path.read_text(encoding="utf-8"))
            manifest["updated_at"] = current_project.manifest["updated_at"]
            ProjectStore.write_json(manifest_path, manifest)
            return _hash_project(ProjectStore(staging), hash_version)
        finally:
            shutil.rmtree(transaction, ignore_errors=True)

    @staticmethod
    def _discard_apply_backup(store: ProjectStore, backup_id: str) -> None:
        try:
            backup = checked_project_path(store.root, Path("snapshots") / backup_id)
            if backup.is_symlink() or backup.is_file():
                backup.unlink(missing_ok=True)
            elif backup.exists():
                shutil.rmtree(backup)
        except BaseException:
            pass

    @staticmethod
    def _can_cleanup_transaction(root: Path, transaction: Path, preserve_transaction: bool, committed: bool) -> bool:
        if preserve_transaction or not root.exists():
            return False
        if committed:
            return True
        return not (transaction / "old-root").exists() and not (transaction / "failed-root").exists()

    @staticmethod
    def _swap(root: Path, staging: Path, old_root: Path) -> None:
        root.rename(old_root)
        try:
            staging.rename(root)
        except BaseException:
            old_root.rename(root)
            raise

    @staticmethod
    def _restore_root(root: Path, old_root: Path, transaction: Path) -> None:
        failed_root = transaction / "failed-root"
        if root.exists():
            if failed_root.exists():
                raise RuntimeError("Failed-root recovery path already exists")
            root.rename(failed_root)
        old_root.rename(root)
        ensure_tree_within_root(root)
        ProjectStore(root).load()
        if failed_root.exists():
            shutil.rmtree(failed_root)

    @staticmethod
    def rollback(
        project_root: Path,
        patch_id: str,
        approval_id: str,
        expected_backup_hash: str | None = None,
    ) -> dict[str, Any]:
        with project_activity(project_root, exclusive=True):
            PatchService._ensure_no_active_jobs(ProjectStore(project_root))
            return PatchService._rollback(project_root, patch_id, approval_id, expected_backup_hash)

    @staticmethod
    def _rollback(
        project_root: Path,
        patch_id: str,
        approval_id: str,
        expected_backup_hash: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(approval_id, str) or not approval_id.strip():
            raise AgentError("approval_required", "GUI approval is required before rollback")
        store = ProjectStore(project_root)
        journal_path = checked_output_path(store.root, ".paleoast/apply-journal.json")
        try:
            journal = loads_strict(journal_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise AgentError("patch_not_applied", "The requested patch is not the active transaction") from exc
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_patch", "Apply journal is not valid UTF-8") from exc
        except AgentError as exc:
            if exc.code == "invalid_json":
                raise AgentError("invalid_patch", "Apply journal is not valid JSON") from exc
            raise
        if not isinstance(journal, dict) or journal.get("patch_id") != patch_id:
            raise AgentError("patch_not_applied", "The requested patch is not the active transaction")
        if journal.get("status") == "rolled_back":
            raise AgentError("already_rolled_back", "The requested patch has already been rolled back")
        if journal.get("status") != "applied":
            raise AgentError("patch_not_applied", "The requested patch is not the active transaction")
        hash_version = _hash_version(journal)
        if "post_apply_hash" not in journal:
            expected_post_apply_hash = PatchService._legacy_post_apply_hash(store, journal, patch_id)
        else:
            expected_post_apply_hash = journal.get("post_apply_hash")
        actual_post_apply_hash = _hash_project(store, hash_version)
        if not _is_sha256(expected_post_apply_hash) or actual_post_apply_hash != expected_post_apply_hash:
            raise AgentError(
                "baseline_conflict",
                "Project changed after the patch was applied",
                {"expected_hash": expected_post_apply_hash, "actual_hash": actual_post_apply_hash},
            )
        backup_id = checked_identifier(journal.get("backup_snapshot"))
        backup = checked_project_path(store.root, Path("snapshots") / backup_id)
        if not backup.is_dir():
            raise AgentError("backup_missing", "Rollback snapshot is missing")
        PatchService._verify_backup_hash(store, backup_id, journal, expected_backup_hash)
        ensure_tree_within_root(store.root)
        current_project = store.load()
        transaction = Path(tempfile.mkdtemp(prefix=f".{store.root.name}-rollback-", dir=store.root.parent))
        staging = transaction / "staging"
        old_root = transaction / "old-root"
        preserve_transaction = False
        committed = False
        try:
            shutil.copytree(backup, staging, symlinks=True)
            for runtime_name in ("audit.jsonl", "agent-bridge.json"):
                runtime_path = checked_project_path(store.root, runtime_name)
                if runtime_path.exists():
                    shutil.copy2(runtime_path, staging / runtime_name)
            for history_name in ("snapshots", "patches"):
                history_path = checked_project_path(store.root, history_name)
                if history_path.exists():
                    shutil.copytree(history_path, staging / history_name, symlinks=True)
            jobs_path = checked_project_path(store.root, ".paleoast/jobs")
            if jobs_path.exists():

                def ignore_job_runtime_locks(directory: str, names: list[str]) -> set[str]:
                    relative = Path(directory).relative_to(jobs_path)
                    if relative == Path("."):
                        return {name for name in names if name in {"owners", ".store.lock"}}
                    return set()

                shutil.copytree(
                    jobs_path,
                    staging / ".paleoast" / "jobs",
                    symlinks=True,
                    ignore=ignore_job_runtime_locks,
                )
            ensure_tree_within_root(staging)
            project = ProjectStore(staging).load()
            project.manifest["revision"] = current_project.manifest["revision"] + 1
            project.manifest["history"] = list(current_project.manifest.get("history", []))
            project.manifest["history"].append(
                {"patch_id": patch_id, "approval_id": approval_id, "status": "rolled_back"}
            )
            ProjectStore(staging).save(project)
            journal["rollback_approval_id"] = approval_id
            journal["status"] = "rolled_back"
            ProjectStore(staging).write_json_at(".paleoast/apply-journal.json", journal)
            PatchService._verify_backup_hash(store, backup_id, journal, expected_backup_hash)
            PatchService._swap(store.root, staging, old_root)
            AuditLog(store.root).record("patch_rollback", "gui", "succeeded", {"patch_id": patch_id}, approval_id)
            committed = True
            return {"status": "rolled_back", "patch_id": patch_id}
        except BaseException as exc:
            if old_root.exists():
                try:
                    PatchService._restore_root(store.root, old_root, transaction)
                except BaseException as restore_exc:
                    preserve_transaction = True
                    if isinstance(exc, Exception):
                        raise AgentError(
                            "transaction_recovery_required",
                            "Rollback restoration failed; transaction evidence was preserved",
                            {"transaction": str(transaction)},
                        ) from restore_exc
                    raise exc
            elif not store.root.exists():
                preserve_transaction = True
                if isinstance(exc, Exception):
                    raise AgentError(
                        "transaction_recovery_required",
                        "Rollback left the project root unavailable; transaction evidence was preserved",
                        {"transaction": str(transaction)},
                    ) from exc
                raise
            raise
        finally:
            if PatchService._can_cleanup_transaction(store.root, transaction, preserve_transaction, committed):
                shutil.rmtree(transaction, ignore_errors=True)

    @staticmethod
    def _transaction_destination(root: Path, relative: Path) -> Path:
        checked_output_path(root, relative.parent / f".{relative.name}.check")
        return root / relative

    @staticmethod
    def _prepare_parent(root: Path, relative: Path) -> None:
        current = root
        for part in relative.parent.parts:
            if part == ".":
                continue
            current = current / part
            if current.exists() and not current.is_dir():
                current.unlink()
            current.mkdir(exist_ok=True)

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.exists():
            shutil.rmtree(path)

    @staticmethod
    def _verify_hash(
        source: Path,
        expected_hash: str,
        relative: str,
        change: dict[str, Any] | None = None,
        *,
        root: Path | None = None,
        hash_version: int = HASH_VERSION,
    ) -> None:
        if hash_version == LEGACY_HASH_VERSION:
            actual_hash = hash_file(source) if source.is_file() else None
        elif change is not None and "link_target" in change:
            actual_hash = hash_path(source, HASH_EXCLUDES, root=root) if is_symlink_path(source) else None
        else:
            actual_hash = hash_file(source) if source.is_file() else None
        if actual_hash != expected_hash:
            PatchService._raise_content_mismatch(relative, expected_hash, actual_hash)

    @staticmethod
    def _raise_content_mismatch(relative: str, expected_hash: str, actual_hash: str | None) -> None:
        raise AgentError(
            "patch_content_mismatch",
            f"Patch content hash mismatch: {relative}",
            {"path": relative, "expected_hash": expected_hash, "actual_hash": actual_hash},
        )

    @staticmethod
    def _load(root: Path, patch_id: str) -> dict[str, Any]:
        if not isinstance(patch_id, str) or not _SAFE_ID.fullmatch(patch_id):
            raise AgentError("invalid_identifier", "Invalid patch identifier")
        patch_path = PatchService._patch_path(root, patch_id)
        try:
            text = patch_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AgentError("patch_not_found", f"Unknown patch: {patch_id}") from exc
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_patch", "Patch file is not valid UTF-8") from exc
        try:
            patch = loads_strict(text)
        except AgentError as exc:
            if exc.code == "invalid_json":
                raise AgentError("invalid_patch", "Patch file is not valid JSON") from exc
            raise
        if not isinstance(patch, dict):
            raise AgentError("invalid_patch", "Patch payload must be an object")
        if patch.get("format") != PATCH_FORMAT:
            raise AgentError("invalid_patch", "Unsupported patch format")
        _hash_version(patch)
        required = {"patch_id", "base_snapshot_id", "working_snapshot_id", "base_hash", "input_hash", "changes"}
        if not required <= set(patch):
            raise AgentError("invalid_patch", "Patch payload is incomplete")
        if patch["patch_id"] != patch_id:
            raise AgentError("invalid_patch", "Patch identifier does not match the requested identifier")
        checked_identifier(patch["base_snapshot_id"])
        checked_identifier(patch["working_snapshot_id"])
        if not _is_sha256(patch["base_hash"]) or not _is_sha256(patch["input_hash"]):
            raise AgentError("invalid_patch", "Patch hashes must be lowercase SHA-256 hex digests")
        if not isinstance(patch["changes"], list):
            raise AgentError("invalid_patch", "Patch changes must be a list")
        seen_paths: list[tuple[str, str, str]] = []
        for change in patch["changes"]:
            if not isinstance(change, dict) or not {"op", "path", "sha256"} <= set(change):
                raise AgentError("invalid_patch", "Each patch change must include op, path, and sha256")
            if not isinstance(change["op"], str) or change["op"] not in _ALLOWED_OPS:
                raise AgentError("invalid_patch", "Patch change operation is not supported")
            relative = PatchService._checked_change_path(root, change["path"])
            path_key = normalized_path_key(relative.as_posix())
            for existing_key, existing_op, existing_path in seen_paths:
                if path_key == existing_key:
                    safe_case_rename = (
                        os.name == "nt"
                        and change["path"] != existing_path
                        and {change["op"], existing_op} == {"add", "delete"}
                        and sum(existing[0] == path_key for existing in seen_paths) == 1
                    )
                    if not safe_case_rename:
                        raise AgentError("invalid_patch", "Patch change paths must be unique")
                if (
                    change["op"] != "delete"
                    and existing_op != "delete"
                    and (path_key.startswith(existing_key + "/") or existing_key.startswith(path_key + "/"))
                ):
                    raise AgentError("invalid_patch", "Patch file paths cannot conflict as file and directory")
            seen_paths.append((path_key, change["op"], change["path"]))
            if not _is_sha256(change["sha256"]):
                raise AgentError("invalid_patch", "Patch change hashes must be lowercase SHA-256 hex digests")
            if "link_target" in change or "link_is_directory" in change:
                if (
                    not isinstance(change.get("link_target"), str)
                    or not change["link_target"]
                    or chr(0) in change["link_target"]
                    or not isinstance(change.get("link_is_directory"), bool)
                ):
                    raise AgentError("invalid_patch", "Patch link changes must describe their target")
                _validate_link_target(change["link_target"])
        return patch
