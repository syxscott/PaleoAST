from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from types import TracebackType

from .errors import AgentError
from .paths import checked_output_path, normalized_path_key


class SnapshotLock:
    """Cross-process, case-normalized exclusive lock for one working snapshot."""

    def __init__(self, project_root: Path, snapshot_id: str) -> None:
        self.project_root = Path(project_root).resolve()
        self.snapshot_id = snapshot_id
        key = normalized_path_key(f"{self.project_root / 'snapshots' / snapshot_id}")
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        lock_directory = checked_output_path(self.project_root, Path(".paleoast") / "locks")
        lock_directory.mkdir(parents=True, exist_ok=True)
        self.path = lock_directory / f"{digest}.lock"
        self.descriptor: int | None = None

    def acquire(self) -> None:
        if self.descriptor is not None:
            return
        flags = os.O_CREAT | os.O_RDWR
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags, 0o600)
        try:
            file_stat = os.fstat(descriptor)
            if not stat.S_ISREG(file_stat.st_mode):
                raise AgentError("path_escape", "Snapshot lock must be a regular file")
            if file_stat.st_nlink != 1:
                raise AgentError("path_escape", "Snapshot lock must not have multiple hard links")
            if os.name == "nt":
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise AgentError(
                        "snapshot_busy", f"Snapshot already has an active job: {self.snapshot_id}"
                    ) from exc
            else:
                import fcntl

                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise AgentError(
                        "snapshot_busy", f"Snapshot already has an active job: {self.snapshot_id}"
                    ) from exc
        except BaseException:
            os.close(descriptor)
            raise
        self.descriptor = descriptor

    def release(self) -> None:
        descriptor = self.descriptor
        if descriptor is None:
            return
        self.descriptor = None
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

    def __enter__(self) -> SnapshotLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()
