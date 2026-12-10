from __future__ import annotations

import math
import os
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import AgentError
from .jsoncodec import dumps_canonical, loads_strict
from .paths import atomic_write_bytes, atomic_write_text, checked_output_path, normalized_path_key
from .snapshots import checked_identifier

_JOBS_DIRECTORY = Path(".paleoast") / "jobs"
_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
_ACTIVE_STATES = frozenset({"queued", "running"})


@contextmanager
def _map_io_errors() -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        raise AgentError("job_store_io_error", str(exc) or "Job storage IO failed") from exc


def _acquire_file_lock(path: Path, *, blocking: bool) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise AgentError("path_escape", "Job lock must be a regular file")
        if file_stat.st_nlink != 1:
            raise AgentError("path_escape", "Job lock must not have multiple hard links")
        if os.name == "nt":
            import msvcrt

            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            try:
                msvcrt.locking(descriptor, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if not blocking:
                    raise AgentError("job_owner_busy", "Job owner is still active") from exc
                raise
        else:
            import fcntl

            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                if not blocking:
                    raise AgentError("job_owner_busy", "Job owner is still active") from exc
                raise
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _release_file_lock(descriptor: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


class _ProcessLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._mutex = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def hold(self) -> Iterator[None]:
        with self._mutex:
            depth = getattr(self._local, "depth", 0)
            if depth == 0:
                self._local.descriptor = _acquire_file_lock(self.path, blocking=True)
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth -= 1
                if self._local.depth == 0:
                    descriptor = self._local.descriptor
                    del self._local.descriptor
                    _release_file_lock(descriptor)


_PROCESS_LOCKS: dict[str, _ProcessLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


def _process_lock(project_root: Path) -> _ProcessLock:
    path = checked_output_path(project_root, _JOBS_DIRECTORY / ".store.lock")
    key = normalized_path_key(path)
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = _ProcessLock(path)
            _PROCESS_LOCKS[key] = lock
        return lock


class JobOwnerLock:
    """Lifetime lock proving that a specific JobManager instance is alive."""

    def __init__(self, project_root: Path, instance_id: str) -> None:
        self.path = checked_output_path(
            project_root, _JOBS_DIRECTORY / "owners" / f"{checked_identifier(instance_id)}.lock"
        )
        self.descriptor: int | None = None

    def acquire(self) -> None:
        if self.descriptor is not None:
            return
        with _map_io_errors():
            self.descriptor = _acquire_file_lock(self.path, blocking=False)

    def release(self) -> None:
        descriptor = self.descriptor
        if descriptor is None:
            return
        self.descriptor = None
        with _map_io_errors():
            _release_file_lock(descriptor)


class JobStore:
    """Persist job state as one canonical JSON file per job."""

    def __init__(self, project_root: Path, max_records: int = 200) -> None:
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
            raise AgentError("invalid_max_records", "max_records must be an integer greater than or equal to 1")
        self.project_root = Path(project_root).resolve()
        self.max_records = max_records
        self._lock = threading.RLock()

    @contextmanager
    def _transaction(self, *, create: bool = False) -> Iterator[None]:
        with _map_io_errors():
            jobs_root = checked_output_path(self.project_root, _JOBS_DIRECTORY)
            if not create and not jobs_root.exists():
                yield
                return
            with self._lock, _process_lock(self.project_root).hold():
                self._recover_prune_transactions()
                yield

    def _job_path(self, job_id: str, suffix: str = ".json") -> Path:
        identifier = checked_identifier(job_id)
        return checked_output_path(self.project_root, _JOBS_DIRECTORY / f"{identifier}{suffix}")

    @staticmethod
    def _created_at(record: dict[str, Any]) -> float:
        value = record.get("created_at")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentError("invalid_job_record", "Job created_at must be a finite number")
        try:
            normalized = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise AgentError("invalid_job_record", "Job created_at must be a finite number") from exc
        if not math.isfinite(normalized):
            raise AgentError("invalid_job_record", "Job created_at must be a finite number")
        return normalized

    def _read_record(self, path: Path, job_id: str) -> dict[str, Any]:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AgentError("job_not_found", f"Unknown job: {job_id}") from exc
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_job_record", f"Job record is not valid UTF-8: {job_id}") from exc
        try:
            record = loads_strict(text)
        except AgentError as exc:
            if exc.code == "invalid_json":
                raise AgentError("invalid_job_record", f"Job record is not valid JSON: {job_id}") from exc
            raise
        if not isinstance(record, dict) or record.get("job_id") != job_id:
            raise AgentError("invalid_job_record", f"Stored job identifier does not match: {job_id}")
        self._created_at(record)
        return record

    def _all_records(self) -> list[dict[str, Any]]:
        jobs_root = checked_output_path(self.project_root, _JOBS_DIRECTORY)
        if not jobs_root.exists():
            return []
        if not jobs_root.is_dir():
            raise AgentError("path_escape", "Job storage path must be a real directory inside the project root")
        records: list[dict[str, Any]] = []
        for path in jobs_root.glob("*.json"):
            job_id = path.stem
            try:
                checked_identifier(job_id)
            except AgentError:
                continue
            try:
                records.append(self._read_record(self._job_path(job_id), job_id))
            except AgentError as exc:
                if exc.code == "job_not_found":
                    continue
                raise
        return records

    def _recover_prune_transactions(self) -> None:
        jobs_root = checked_output_path(self.project_root, _JOBS_DIRECTORY)
        for prefix in (".prune-", ".pruned-"):
            for backup_root in jobs_root.glob(f"{prefix}*"):
                checked_output_path(self.project_root, _JOBS_DIRECTORY / backup_root.name)
                if not backup_root.is_dir():
                    raise AgentError("path_escape", "Job retention recovery path must be a directory")
                if prefix == ".prune-":
                    try:
                        for backup in list(backup_root.iterdir()):
                            if backup.name.endswith(".tmp"):
                                backup.unlink(missing_ok=True)
                                continue
                            destination = checked_output_path(self.project_root, _JOBS_DIRECTORY / backup.name)
                            if not backup.is_file():
                                raise AgentError("path_escape", "Job retention backup must be a regular file")
                            os.replace(backup, destination)
                    except OSError as exc:
                        raise AgentError(
                            "job_store_recovery_required",
                            "Job retention recovery is incomplete",
                            {"backup_directory": str(backup_root)},
                        ) from exc
                shutil.rmtree(backup_root, ignore_errors=True)

    def _prune(self) -> Path | None:
        records = self._all_records()
        excess = len(records) - self.max_records
        if excess <= 0:
            return None
        terminal = [record for record in records if record.get("status") in _TERMINAL_STATES]
        terminal.sort(key=lambda record: (self._created_at(record), record["job_id"]))
        victims = terminal[:excess]
        if not victims:
            return None
        jobs_root = checked_output_path(self.project_root, _JOBS_DIRECTORY)
        backup_root = Path(tempfile.mkdtemp(prefix=".prune-", dir=jobs_root))
        committed_root = jobs_root / f".pruned-{backup_root.name.removeprefix('.prune-')}"
        backups: list[tuple[Path, Path]] = []
        try:
            for record in victims:
                job_id = record["job_id"]
                for suffix in (".json", ".cancel"):
                    source = self._job_path(job_id, suffix)
                    if not source.exists():
                        continue
                    backup = backup_root / f"{job_id}{suffix}"
                    atomic_write_bytes(backup, source.read_bytes())
                    backups.append((source, backup))
            for source, _ in backups:
                source.unlink(missing_ok=True)
            os.replace(backup_root, committed_root)
        except BaseException as exc:
            if committed_root.exists():
                raise
            recovery_error: OSError | None = None
            for source, backup in reversed(backups):
                try:
                    if not source.exists():
                        os.replace(backup, source)
                except OSError as recover_exc:
                    recovery_error = recover_exc
            if recovery_error is not None:
                raise AgentError(
                    "job_store_recovery_required",
                    "Job retention rollback is incomplete",
                    {"backup_directory": str(backup_root)},
                ) from exc
            shutil.rmtree(backup_root, ignore_errors=True)
            raise
        return committed_root

    def create(self, job_id: str, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            raise AgentError("invalid_job_payload", "Job payload must be a JSON object")
        with self._transaction(create=True):
            path = self._job_path(job_id)
            if path.exists():
                if not path.is_file():
                    raise AgentError("job_store_io_error", "Job record path is not a regular file")
                raise AgentError("job_exists", f"Job already exists: {job_id}")
            record = dict(payload)
            record["job_id"] = job_id
            record.setdefault("status", "queued")
            record.setdefault("created_at", time.time())
            self._created_at(record)
            prune_committed = False
            try:
                atomic_write_text(path, dumps_canonical(record))
                committed_root = self._prune()
                prune_committed = committed_root is not None
                if committed_root is not None:
                    shutil.rmtree(committed_root, ignore_errors=True)
            except BaseException as exc:
                if not prune_committed:
                    prune_committed = any(candidate.is_dir() for candidate in path.parent.glob(".pruned-*"))
                if not prune_committed:
                    try:
                        path.unlink(missing_ok=True)
                        self._job_path(job_id, ".cancel").unlink(missing_ok=True)
                    except OSError as cleanup_exc:
                        exc.add_note(f"Failed to roll back job {job_id}: {cleanup_exc}")
                raise

    def update(self, job_id: str, **fields: Any) -> bool:
        with self._transaction():
            path = self._job_path(job_id)
            record = self._read_record(path, job_id)
            if record.get("status") in _TERMINAL_STATES:
                return False
            record.update(fields)
            record["job_id"] = job_id
            self._created_at(record)
            atomic_write_text(path, dumps_canonical(record))
            return True

    def delete(self, job_id: str) -> None:
        """Delete a job record and its cancellation marker, if present."""
        with self._transaction():
            self._job_path(job_id).unlink(missing_ok=True)
            self._job_path(job_id, ".cancel").unlink(missing_ok=True)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._transaction():
            return self._read_record(self._job_path(job_id), job_id)

    def list(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise AgentError("invalid_limit", "limit must be an integer between 1 and 100")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise AgentError("invalid_offset", "offset must be an integer greater than or equal to 0")
        with self._transaction():
            records = self._all_records()
            records.sort(key=lambda record: (self._created_at(record), record["job_id"]), reverse=True)
            total = len(records)
            items = records[offset : offset + limit]
            next_offset = offset + limit if offset + limit < total else None
            return {
                "items": items,
                "total": total,
                "limit": limit,
                "offset": offset,
                "next_offset": next_offset,
            }

    def request_cancel(self, job_id: str) -> None:
        with self._transaction(create=True):
            atomic_write_text(self._job_path(job_id, ".cancel"), "")

    def has_cancel(self, job_id: str) -> bool:
        with self._transaction():
            return self._job_path(job_id, ".cancel").exists()

    def consume_cancel(self, job_id: str) -> bool:
        with self._transaction():
            marker = self._job_path(job_id, ".cancel")
            try:
                marker.unlink()
            except FileNotFoundError:
                return False
            return True

    def _owner_is_alive(self, record: dict[str, Any]) -> bool:
        instance_id = record.get("owner_instance_id")
        if not isinstance(instance_id, str):
            return False
        try:
            owner_lock = JobOwnerLock(self.project_root, instance_id)
        except AgentError as exc:
            if exc.code == "invalid_identifier":
                return False
            raise
        try:
            owner_lock.acquire()
        except AgentError as exc:
            if exc.code == "job_owner_busy":
                return True
            raise
        owner_lock.release()
        return False

    def mark_interrupted(self) -> int:
        with self._transaction():
            interrupted = 0
            for record in self._all_records():
                if record.get("status") not in _ACTIVE_STATES or self._owner_is_alive(record):
                    continue
                record["status"] = "failed"
                record["finished_at"] = time.time()
                previous_error = record.get("error")
                previous_error = previous_error if isinstance(previous_error, dict) else {}
                previous_details = previous_error.get("details")
                previous_traceback = previous_error.get("traceback")
                record["error"] = {
                    "code": "job_interrupted",
                    "message": "Job was interrupted because its owner manager is no longer running",
                    "details": previous_details if isinstance(previous_details, dict) else {},
                    "retryable": True,
                    "traceback": previous_traceback if isinstance(previous_traceback, str) else None,
                }
                atomic_write_text(self._job_path(record["job_id"]), dumps_canonical(record))
                interrupted += 1
            return interrupted
