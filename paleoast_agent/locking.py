from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType

from .errors import AgentError
from .paths import atomic_write_text, normalized_path_key


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or (callable(is_junction) and bool(is_junction()))


_LOCK_ROOT_ENV = "PALEOAST_LOCK_ROOT"


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ctypes.get_last_error() != 87
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def _handoff_owner(path: Path) -> int | None:
    if _is_link(path):
        raise AgentError("path_escape", "Snapshot handoff marker must not be a symbolic link")
    try:
        value = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise AgentError("path_escape", "Snapshot handoff marker could not be read safely") from exc
    try:
        pid = int(value)
    except ValueError as exc:
        raise AgentError("path_escape", "Snapshot handoff marker must contain a process identifier") from exc
    if pid <= 0:
        raise AgentError("path_escape", "Snapshot handoff marker must contain a positive process identifier")
    return pid


def _check_handoff(path: Path) -> None:
    owner = _handoff_owner(path)
    if owner is not None and owner != os.getpid() and _process_is_alive(owner):
        raise AgentError("snapshot_busy", "Snapshot has a job waiting to acquire its lock")


def _check_handoffs(directory: Path) -> None:
    for marker in directory.glob("*.handoff"):
        _check_handoff(marker)


def _write_handoff(path: Path, pid: int) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise AgentError("job_submit_failed", "Snapshot handoff requires a positive process identifier")
    try:
        atomic_write_text(path, f"{pid}\n")
    except OSError as exc:
        raise AgentError("job_submit_failed", f"Could not publish snapshot handoff: {exc}") from exc


def _clear_handoff(path: Path, pid: int) -> None:
    if _handoff_owner(path) != pid:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise AgentError("path_escape", "Snapshot handoff marker could not be removed safely") from exc


def _lock_directory(project_root: Path) -> Path:
    project_root = Path(project_root).resolve()
    legacy_directory = project_root / ".paleoast" / "locks"
    try:
        if legacy_directory.exists() and any(legacy_directory.iterdir()):
            raise AgentError(
                "snapshot_busy",
                "Legacy lock files exist under .paleoast/locks; stop all processes and upgrade them before "
                "retrying. Mixed-version root swaps cannot be coordinated.",
            )
    except OSError as exc:
        raise AgentError("path_escape", "Legacy lock directory could not be inspected safely") from exc

    configured = os.environ.get(_LOCK_ROOT_ENV)
    if configured is None:
        directory = project_root.parent / ".paleoast-locks"
    else:
        if not configured.strip():
            raise AgentError(
                "invalid_lock_root",
                f"{_LOCK_ROOT_ENV} must be an absolute path outside the project root",
            )
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            raise AgentError(
                "invalid_lock_root",
                f"{_LOCK_ROOT_ENV} must be an absolute path outside the project root",
            )
        try:
            directory = candidate.resolve()
        except (OSError, RuntimeError) as exc:
            raise AgentError("invalid_lock_root", f"{_LOCK_ROOT_ENV} could not be resolved safely") from exc
        if directory == project_root or project_root in directory.parents:
            raise AgentError(
                "invalid_lock_root",
                f"{_LOCK_ROOT_ENV} must be an absolute path outside the project root",
            )
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise AgentError(
            "path_escape",
            "Snapshot lock directory could not be created safely; set "
            f"{_LOCK_ROOT_ENV} to an absolute writable directory outside the project root",
        ) from exc
    if _is_link(directory) or not directory.is_dir():
        raise AgentError("path_escape", "Snapshot lock directory must be a real directory")
    return directory


def _open_lock_file(path: Path) -> int:
    if _is_link(path):
        raise AgentError("path_escape", "Snapshot lock must not be a symbolic link")
    flags = os.O_CREAT | os.O_RDWR
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) in {32, 33}:
            raise AgentError("snapshot_busy", "Project or snapshot already has an active job") from exc
        raise
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise AgentError("path_escape", "Snapshot lock must be a regular file")
        if file_stat.st_nlink != 1:
            raise AgentError("path_escape", "Snapshot lock must not have multiple hard links")
        if os.name == "nt" and os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _windows_lock(descriptor: int, *, exclusive: bool, message: str) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    lock_file_ex = kernel32.LockFileEx
    lock_file_ex.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(Overlapped),
    ]
    lock_file_ex.restype = wintypes.BOOL
    overlapped = Overlapped()
    flags = 0x00000001 | (0x00000002 if exclusive else 0)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(descriptor))
    if not lock_file_ex(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
        error = ctypes.get_last_error()
        if error in {32, 33}:
            raise AgentError("snapshot_busy", message)
        raise OSError(error, "Windows lock operation failed")


def _windows_unlock(descriptor: int) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    unlock_file_ex = kernel32.UnlockFileEx
    unlock_file_ex.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(Overlapped),
    ]
    unlock_file_ex.restype = wintypes.BOOL
    overlapped = Overlapped()
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(descriptor))
    if not unlock_file_ex(handle, 0, 1, 0, ctypes.byref(overlapped)):
        error = ctypes.get_last_error()
        raise OSError(error, "Windows unlock operation failed")


def _lock_descriptor(descriptor: int, *, exclusive: bool, message: str) -> None:
    if os.name == "nt":
        _windows_lock(descriptor, exclusive=exclusive, message=message)
        return
    import fcntl

    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise AgentError("snapshot_busy", message) from exc


def _unlock_descriptor(descriptor: int) -> None:
    if os.name == "nt":
        _windows_unlock(descriptor)
        return
    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_UN)


def _acquire_lock(path: Path, *, exclusive: bool, message: str) -> int:
    descriptor = _open_lock_file(path)
    try:
        _lock_descriptor(descriptor, exclusive=exclusive, message=message)
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _release_lock(descriptor: int) -> None:
    try:
        _unlock_descriptor(descriptor)
    finally:
        os.close(descriptor)


class ProjectActivityLock:
    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        key = normalized_path_key(self.project_root)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        self.path = _lock_directory(self.project_root) / f"{digest}.activity"
        self.descriptor: int | None = None

    def acquire(self, *, exclusive: bool) -> None:
        if self.descriptor is not None:
            return
        if exclusive:
            _check_handoffs(self.path.parent)
        self.descriptor = _acquire_lock(
            self.path,
            exclusive=exclusive,
            message="Project already has an active job or transaction",
        )

    def release(self) -> None:
        descriptor = self.descriptor
        if descriptor is None:
            return
        self.descriptor = None
        _release_lock(descriptor)


@contextmanager
def project_activity(project_root: Path, *, exclusive: bool = False) -> Iterator[None]:
    """Coordinate snapshot jobs with root-swapping project transactions.

    Legacy lock files fail closed, but unupgraded processes do not honor this
    external activity lock. Stop every old process before a root swap.
    """

    lock = ProjectActivityLock(Path(project_root))
    lock.acquire(exclusive=exclusive)
    try:
        yield
    finally:
        lock.release()


class SnapshotLock:
    """Cross-process, case-normalized exclusive lock for one working snapshot."""

    def __init__(self, project_root: Path, snapshot_id: str) -> None:
        self.project_root = Path(project_root).resolve()
        self.snapshot_id = snapshot_id
        key = normalized_path_key(f"{self.project_root / 'snapshots' / snapshot_id}")
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        self.path = _lock_directory(self.project_root) / f"{digest}.lock"
        self.handoff_path = self.path.with_suffix(".handoff")
        self.descriptor: int | None = None
        self._activity = ProjectActivityLock(self.project_root)

    def acquire(self) -> None:
        if self.descriptor is not None:
            return
        _check_handoff(self.handoff_path)
        self._activity.acquire(exclusive=False)
        try:
            self.descriptor = _acquire_lock(
                self.path,
                exclusive=True,
                message=f"Snapshot already has an active job: {self.snapshot_id}",
            )
        except BaseException:
            self._activity.release()
            raise
        try:
            _check_handoff(self.handoff_path)
        except BaseException:
            self.release()
            raise
        try:
            _clear_handoff(self.handoff_path, os.getpid())
        except BaseException:
            self.release()
            raise

    def create_handoff(self, pid: int) -> None:
        if self.descriptor is None:
            raise AgentError("job_submit_failed", "Snapshot lock is not held during handoff")
        _write_handoff(self.handoff_path, pid)

    def release(self) -> None:
        descriptor = self.descriptor
        if descriptor is None:
            return
        self.descriptor = None
        try:
            _release_lock(descriptor)
        finally:
            self._activity.release()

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
