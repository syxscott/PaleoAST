from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from .errors import AgentError
from .jsoncodec import dumps_canonical, loads_strict
from .paths import normalized_path_key

REGISTRY_FORMAT = "paleoast_project_registry_v1"
REGISTRY_SCHEMA_VERSION = 1

_SAFE_PROJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_REGISTRY_IO_ATTEMPTS = 5
_REGISTRY_IO_RETRY_DELAY_S = 0.02
_REPARSE_POINT_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_REGISTRY_LOCKS: dict[str, Any] = {}
_REGISTRY_LOCKS_GUARD = threading.Lock()


def _empty_registry() -> dict[str, Any]:
    return {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": []}


def _checked_utf8(value: str, code: str, message: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise AgentError(code, message) from exc
    return value


def _checked_path(value: str | Path, code: str, message: str) -> Path:
    if not isinstance(value, (str, Path)) or (isinstance(value, str) and not value):
        raise AgentError(code, message)
    text = os.fspath(value)
    _checked_utf8(text, code, message)
    return Path(text)


def _checked_project_id(value: str) -> str:
    if not isinstance(value, str):
        raise AgentError("invalid_identifier", "Project identifiers must be short safe path segments")
    _checked_utf8(value, "invalid_identifier", "Project identifiers must be short safe path segments")
    if not _SAFE_PROJECT_ID.fullmatch(value):
        raise AgentError("invalid_identifier", "Project identifiers must be short safe path segments")
    return value


def _canonical_project_root(value: str | Path) -> Path:
    candidate = _checked_path(value, "invalid_project_root", "Project root must be an existing directory")
    try:
        root = candidate.expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AgentError("invalid_project_root", "Project root must be an existing directory") from exc
    if not root.is_dir():
        raise AgentError("invalid_project_root", "Project root must be an existing directory")
    return root


def _is_reparse_point(file_stat: os.stat_result) -> bool:
    return stat.S_ISLNK(file_stat.st_mode) or bool(
        getattr(file_stat, "st_file_attributes", 0) & _REPARSE_POINT_ATTRIBUTE
    )


def _absolute_path(path: Path) -> Path:
    return path if path.is_absolute() else path.absolute()


def _existing_components(path: Path) -> tuple[list[tuple[Path, os.stat_result]], tuple[str, ...]]:
    absolute = _absolute_path(path)
    current = Path(absolute.anchor)
    parts = absolute.parts[1:]
    components: list[tuple[Path, os.stat_result]] = []
    for index, part in enumerate(parts):
        current = current / part
        try:
            file_stat = current.lstat()
        except FileNotFoundError:
            return components, parts[index:]
        components.append((current, file_stat))
    return components, ()


def _identity(file_stat: os.stat_result) -> tuple[int, int]:
    return file_stat.st_dev, file_stat.st_ino


def _reject_reparse_point(path: Path, message: str, *, dir_fd: int | None = None) -> None:
    try:
        file_stat = path.lstat() if dir_fd is None else os.stat(path.name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if _is_reparse_point(file_stat):
        raise AgentError("path_escape", message)


def _validate_registry_parent(path: Path) -> tuple[list[tuple[Path, os.stat_result]], tuple[str, ...]]:
    parent = _absolute_path(path.parent)
    components, missing = _existing_components(parent)
    for _, file_stat in components:
        if _is_reparse_point(file_stat):
            raise AgentError("path_escape", "Registry parent must not contain symlinks, junctions, or reparse points")
        if not stat.S_ISDIR(file_stat.st_mode):
            raise AgentError("path_escape", "Registry parent must be a real directory")
    return components, missing


def _open_windows_directory(path: Path, expected: os.stat_result | None = None) -> int:
    import ctypes

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    invalid_handle = ctypes.c_void_p(-1).value
    handle = kernel32.CreateFileW(
        str(path),
        0x1,
        0x3,
        None,
        3,
        0x02000000 | 0x00200000,
        None,
    )
    if handle == invalid_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        actual = path.lstat()
        if (
            _is_reparse_point(actual)
            or not stat.S_ISDIR(actual.st_mode)
            or (expected is not None and _identity(actual) != _identity(expected))
        ):
            raise AgentError("path_escape", "Registry parent directory changed after validation")
    except BaseException:
        kernel32.CloseHandle(handle)
        raise
    return handle


def _close_windows_directory(handle: int) -> None:
    import ctypes

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle(handle)


def _read_windows_registry_file(path: Path) -> str:
    import ctypes
    import msvcrt

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", ctypes.c_uint32),
            ("ftCreationTime", FileTime),
            ("ftLastAccessTime", FileTime),
            ("ftLastWriteTime", FileTime),
            ("dwVolumeSerialNumber", ctypes.c_uint32),
            ("nFileSizeHigh", ctypes.c_uint32),
            ("nFileSizeLow", ctypes.c_uint32),
            ("nNumberOfLinks", ctypes.c_uint32),
            ("nFileIndexHigh", ctypes.c_uint32),
            ("nFileIndexLow", ctypes.c_uint32),
        ]

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.GetFileInformationByHandle.argtypes = [ctypes.c_void_p, ctypes.POINTER(FileInformation)]
    kernel32.GetFileInformationByHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    invalid_handle = ctypes.c_void_p(-1).value
    descriptor: int | None = None
    for _ in range(_REGISTRY_IO_ATTEMPTS):
        handle = kernel32.CreateFileW(
            str(path),
            0x120089,
            0x7,
            None,
            3,
            0x80 | 0x20 | 0x40 | 0x00200000,
            None,
        )
        if handle == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        owns_handle = True
        completed = False
        try:
            information = FileInformation()
            if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
                raise ctypes.WinError(ctypes.get_last_error())
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            owns_handle = False
            opened_stat = os.fstat(descriptor)
            try:
                actual = path.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise AgentError("path_escape", "Registry path changed while it was being opened") from exc
            if (
                information.dwFileAttributes & 0x400
                or information.dwFileAttributes & 0x10
                or _is_reparse_point(actual)
                or not stat.S_ISREG(opened_stat.st_mode)
                or not stat.S_ISREG(actual.st_mode)
            ):
                raise AgentError("path_escape", "Registry path must be a stable regular file")
            if _identity(opened_stat) != _identity(actual):
                continue
            completed = True
        finally:
            if owns_handle:
                kernel32.CloseHandle(handle)
            if descriptor is not None and not completed:
                os.close(descriptor)
                descriptor = None
        if completed:
            break
    else:
        raise AgentError("registry_io_error", "Registry changed repeatedly while it was being read")
    if descriptor is None:
        raise AgentError("registry_io_error", "Registry changed repeatedly while it was being read")
    try:
        stream = os.fdopen(descriptor, "r", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise
    with stream:
        return stream.read()


def _open_windows_lock_file(path: Path) -> int:
    import ctypes
    import msvcrt

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", ctypes.c_uint32),
            ("ftCreationTime", FileTime),
            ("ftLastAccessTime", FileTime),
            ("ftLastWriteTime", FileTime),
            ("dwVolumeSerialNumber", ctypes.c_uint32),
            ("nFileSizeHigh", ctypes.c_uint32),
            ("nFileSizeLow", ctypes.c_uint32),
            ("nNumberOfLinks", ctypes.c_uint32),
            ("nFileIndexHigh", ctypes.c_uint32),
            ("nFileIndexLow", ctypes.c_uint32),
        ]

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.GetFileInformationByHandle.argtypes = [ctypes.c_void_p, ctypes.POINTER(FileInformation)]
    kernel32.GetFileInformationByHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    invalid_handle = ctypes.c_void_p(-1).value
    handle = kernel32.CreateFileW(
        str(path),
        0x12019F,
        0x7,
        None,
        4,
        0x80 | 0x20 | 0x00200000,
        None,
    )
    if handle == invalid_handle:
        error = ctypes.get_last_error()
        try:
            actual = path.lstat()
        except OSError:
            raise ctypes.WinError(error) from None
        if _is_reparse_point(actual):
            raise AgentError("path_escape", "Registry lock must not be a symlink, junction, or reparse point")
        raise ctypes.WinError(error)
    owns_handle = True
    descriptor: int | None = None
    try:
        information = FileInformation()
        if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
            raise ctypes.WinError(ctypes.get_last_error())
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        owns_handle = False
        opened_stat = os.fstat(descriptor)
        try:
            actual = path.lstat()
        except OSError as exc:
            raise AgentError("path_escape", "Registry lock changed while it was being opened") from exc
        if (
            information.dwFileAttributes & 0x400
            or information.dwFileAttributes & 0x10
            or _is_reparse_point(actual)
            or not stat.S_ISREG(opened_stat.st_mode)
            or not stat.S_ISREG(actual.st_mode)
            or _identity(opened_stat) != _identity(actual)
        ):
            raise AgentError("path_escape", "Registry lock must be a stable regular file")
        return descriptor
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        if owns_handle:
            kernel32.CloseHandle(handle)
        raise


def _acquire_posix_parent(path: Path, components: list[tuple[Path, os.stat_result]], descriptors: list[int]) -> int:
    parent = _absolute_path(path.parent)
    anchor = Path(parent.anchor)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    root_descriptor = os.open(anchor, flags)
    descriptors.append(root_descriptor)
    current_descriptor = root_descriptor
    for component, expected in components:
        try:
            descriptor = os.open(component.name, flags, dir_fd=current_descriptor)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise AgentError("path_escape", "Registry parent must not contain symbolic links") from exc
            raise
        descriptors.append(descriptor)
        current_descriptor = descriptor
        actual = os.fstat(descriptor)
        if not stat.S_ISDIR(actual.st_mode) or _identity(actual) != _identity(expected):
            raise AgentError("path_escape", "Registry parent directory changed after validation")
    return current_descriptor


@contextmanager
def _protected_registry_parent(
    path: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
    require_exists: bool = False,
) -> Iterator[tuple[bool, int | None, tuple[int, int] | None]]:
    components, missing = _validate_registry_parent(path)
    windows_handles: list[int] = []
    posix_descriptors: list[int] = []
    try:
        current_descriptor: int | None = None
        if os.name == "nt":
            for component, expected in components:
                windows_handles.append(_open_windows_directory(component, expected))
        else:
            current_descriptor = _acquire_posix_parent(path, components, posix_descriptors)
        if missing:
            if require_exists:
                raise AgentError("registry_io_error", "Registry parent directory is missing")
            yield False, None, None
            return
        if os.name == "nt":
            parent_identity = _identity(_absolute_path(path.parent).lstat())
        else:
            if current_descriptor is None:
                raise AgentError("registry_io_error", "Registry parent protection is unavailable")
            parent_identity = _identity(os.fstat(current_descriptor))
        if expected_identity is not None and parent_identity != expected_identity:
            raise AgentError("path_escape", "Registry parent directory changed after construction")
        yield True, current_descriptor, parent_identity
    finally:
        for descriptor in reversed(posix_descriptors):
            with suppress(OSError):
                os.close(descriptor)
        for handle in reversed(windows_handles):
            _close_windows_directory(handle)


def _is_sharing_violation(exc: OSError) -> bool:
    return os.name == "nt" and (getattr(exc, "winerror", None) in {32, 33} or isinstance(exc, PermissionError))


def _atomic_write_registry_path(path: Path, text: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=".registry.json.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_registry_fd(path: Path, text: str, parent_descriptor: int) -> None:
    temporary_name = f".registry.json.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary_name, flags, 0o600, dir_fd=parent_descriptor)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path.name, src_dir_fd=parent_descriptor, dst_dir_fd=parent_descriptor)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary_name, dir_fd=parent_descriptor)


def _read_registry_text(path: Path, parent_descriptor: int | None) -> str:
    if os.name == "nt":
        return _read_windows_registry_file(path)
    if parent_descriptor is None:
        raise AgentError("registry_io_error", "Registry parent protection is unavailable")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path.name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise AgentError("path_escape", "Registry path must not be a symbolic link") from exc
        raise
    with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
        return handle.read()


def _atomic_write_registry(path: Path, text: str, *, expected_identity: tuple[int, int] | None = None) -> None:
    with _protected_registry_parent(path, expected_identity=expected_identity, require_exists=True) as (
        parent_exists,
        parent_descriptor,
        _,
    ):
        if not parent_exists:
            raise AgentError("registry_io_error", "Registry parent directory is missing")
        if os.name == "nt":
            _atomic_write_registry_path(path, text)
        else:
            if parent_descriptor is None:
                raise AgentError("registry_io_error", "Registry parent protection is unavailable")
            _atomic_write_registry_fd(path, text, parent_descriptor)


def _registry_mutex(path: Path) -> Any:
    key = normalized_path_key(path)
    with _REGISTRY_LOCKS_GUARD:
        mutex = _REGISTRY_LOCKS.get(key)
        if mutex is None:
            mutex = threading.RLock()
            _REGISTRY_LOCKS[key] = mutex
        return mutex


@contextmanager
def _map_io_errors() -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        raise AgentError("registry_io_error", str(exc) or "Registry IO failed") from exc


class ProjectRegistry:
    """Persist project roots in a standalone, atomically written JSON registry."""

    def __init__(self, path: str | Path) -> None:
        candidate = _checked_path(path, "invalid_registry_path", "Registry path must be a file path")
        try:
            expanded = candidate.expanduser()
            components, missing = _existing_components(expanded)
            for index, (_, file_stat) in enumerate(components):
                if _is_reparse_point(file_stat):
                    raise AgentError(
                        "path_escape", "Registry path must not contain symlinks, junctions, or reparse points"
                    )
                is_registry_file = not missing and index == len(components) - 1
                if is_registry_file:
                    if not stat.S_ISREG(file_stat.st_mode):
                        raise AgentError("invalid_registry_path", "Registry path must be a file")
                elif not stat.S_ISDIR(file_stat.st_mode):
                    raise AgentError("path_escape", "Registry parent must be a real directory")
            if not missing:
                parent_components = components[:-1]
                expected_parent_exists = True
            elif len(missing) == 1:
                parent_components = components
                expected_parent_exists = True
            else:
                parent_components = []
                expected_parent_exists = False
            expected_identity = None
            if expected_parent_exists:
                expected_identity = (
                    _identity(parent_components[-1][1])
                    if parent_components
                    else _identity(Path(_absolute_path(expanded).anchor).lstat())
                )
            lexical_path = Path(os.path.abspath(expanded))
            with _protected_registry_parent(lexical_path, expected_identity=expected_identity) as (
                parent_exists,
                parent_descriptor,
                parent_identity,
            ):
                if parent_exists != expected_parent_exists:
                    raise AgentError("path_escape", "Registry parent directory changed during construction")
                if parent_exists:
                    try:
                        if os.name == "nt":
                            file_stat = lexical_path.lstat()
                        else:
                            if parent_descriptor is None:
                                raise AgentError("registry_io_error", "Registry parent protection is unavailable")
                            file_stat = os.stat(lexical_path.name, dir_fd=parent_descriptor, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        if _is_reparse_point(file_stat):
                            raise AgentError(
                                "path_escape", "Registry path must not contain symlinks, junctions, or reparse points"
                            )
                        if not stat.S_ISREG(file_stat.st_mode):
                            raise AgentError("invalid_registry_path", "Registry path must be a file")
                self.path = lexical_path
                self._parent_identity_at_construction = parent_identity
                self._parent_existed_at_construction = parent_exists
        except AgentError:
            raise
        except FileNotFoundError:
            raise AgentError("invalid_registry_path", "Registry path cannot be normalized safely") from None
        except (OSError, RuntimeError, ValueError) as exc:
            raise AgentError("invalid_registry_path", "Registry path cannot be normalized safely") from exc

    def _lock_path(self) -> Path:
        digest = hashlib.sha256(normalized_path_key(self.path).encode("utf-8")).hexdigest()
        return self.path.with_name(f".paleoast-registry-{digest}.lock")

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        lock_path = self._lock_path()
        with (
            _map_io_errors(),
            _protected_registry_parent(
                self.path,
                expected_identity=self._parent_identity_at_construction,
                require_exists=True,
            ) as (parent_exists, parent_descriptor, _),
        ):
            if not parent_exists:
                raise AgentError("registry_io_error", "Registry parent directory is missing")
            if not self._parent_existed_at_construction:
                raise AgentError("registry_io_error", "Registry parent directory did not exist at construction")
            _reject_reparse_point(
                lock_path,
                "Registry lock must not be a symlink, junction, or reparse point",
                dir_fd=parent_descriptor,
            )
            flags = os.O_CREAT | os.O_RDWR
            flags |= getattr(os, "O_NOFOLLOW", 0)
            try:
                if os.name == "nt":
                    descriptor = _open_windows_lock_file(lock_path)
                else:
                    if parent_descriptor is None:
                        raise AgentError("registry_io_error", "Registry parent protection is unavailable")
                    try:
                        descriptor = os.open(lock_path.name, flags, 0o600, dir_fd=parent_descriptor)
                    except FileNotFoundError:
                        # Darwin's openat(O_CREAT | O_NOFOLLOW, dir_fd=...) has
                        # been seen to report ENOENT for a lock file another
                        # process is creating at the same moment; it failed the
                        # macOS CI job while the same test passed on Linux and
                        # Windows. The path has already been refused if it is a
                        # symlink or reparse point, and the stat comparison
                        # below still verifies the descriptor against the path,
                        # so falling back to a full-path open keeps the checks
                        # and stops one lost race from failing the registry.
                        descriptor = os.open(lock_path, flags, 0o600)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise AgentError("path_escape", "Registry lock must not be a symbolic link") from exc
                raise
            try:
                file_stat = os.fstat(descriptor)
                if os.name == "nt":
                    lock_stat = lock_path.lstat()
                else:
                    if parent_descriptor is None:
                        raise AgentError("registry_io_error", "Registry parent protection is unavailable")
                    lock_stat = os.stat(lock_path.name, dir_fd=parent_descriptor, follow_symlinks=False)
                if _is_reparse_point(lock_stat) or (file_stat.st_dev, file_stat.st_ino) != (
                    lock_stat.st_dev,
                    lock_stat.st_ino,
                ):
                    raise AgentError("path_escape", "Registry lock must be a stable regular file")
                if not stat.S_ISREG(file_stat.st_mode):
                    raise AgentError("path_escape", "Registry lock must be a regular file")
                if file_stat.st_nlink != 1:
                    raise AgentError("path_escape", "Registry lock must not have multiple hard links")
                if os.name == "nt":
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_EX)
            except BaseException:
                os.close(descriptor)
                raise
        try:
            yield
        finally:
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

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with _registry_mutex(self.path), self._exclusive_lock():
            yield

    @staticmethod
    def _validate_payload(payload: Any) -> dict[str, Any]:
        if (
            not isinstance(payload, dict)
            or set(payload) != {"format", "schema_version", "projects"}
            or payload.get("format") != REGISTRY_FORMAT
            or type(payload.get("schema_version")) is not int
            or payload.get("schema_version") != REGISTRY_SCHEMA_VERSION
            or not isinstance(payload.get("projects"), list)
        ):
            raise AgentError("invalid_registry", "Registry envelope is invalid")

        projects: list[dict[str, str]] = []
        identifiers: set[str] = set()
        roots: set[str] = set()
        for item in payload["projects"]:
            if not isinstance(item, dict) or set(item) != {"project_id", "root", "name"}:
                raise AgentError("invalid_registry", "Registry project record is invalid")
            try:
                project_id = _checked_project_id(item.get("project_id"))
            except AgentError as exc:
                raise AgentError("invalid_registry", "Registry contains an unsafe project identifier") from exc
            root = item.get("root")
            name = item.get("name")
            if not isinstance(root, str) or not root or chr(0) in root or not isinstance(name, str):
                raise AgentError("invalid_registry", "Registry project record is invalid")
            _checked_utf8(root, "invalid_registry", "Registry project root is not valid UTF-8")
            _checked_utf8(name, "invalid_registry", "Registry project name is not valid UTF-8")
            root_path = Path(root)
            if not root_path.is_absolute() or root_path.as_posix() != root or ".." in root_path.parts:
                raise AgentError("invalid_registry", "Registry project roots must be canonical absolute paths")
            root_key = normalized_path_key(root_path)
            if project_id in identifiers or root_key in roots:
                raise AgentError("invalid_registry", "Registry contains duplicate projects")
            identifiers.add(project_id)
            roots.add(root_key)
            projects.append({"project_id": project_id, "root": root, "name": name})
        projects.sort(key=lambda item: item["project_id"])
        return {"format": REGISTRY_FORMAT, "schema_version": REGISTRY_SCHEMA_VERSION, "projects": projects}

    def _read(self) -> dict[str, Any]:
        if not self._parent_existed_at_construction:
            return _empty_registry()
        try:
            with _protected_registry_parent(self.path, expected_identity=self._parent_identity_at_construction) as (
                parent_exists,
                parent_descriptor,
                _,
            ):
                if not parent_exists:
                    return _empty_registry()
                _reject_reparse_point(
                    self.path,
                    "Registry path must not be a symlink, junction, or reparse point",
                    dir_fd=parent_descriptor,
                )
                text: str | None = None
                for attempt in range(_REGISTRY_IO_ATTEMPTS):
                    try:
                        text = _read_registry_text(self.path, parent_descriptor)
                        break
                    except FileNotFoundError:
                        return _empty_registry()
                    except OSError as exc:
                        if attempt + 1 < _REGISTRY_IO_ATTEMPTS and _is_sharing_violation(exc):
                            time.sleep(_REGISTRY_IO_RETRY_DELAY_S * (attempt + 1))
                            continue
                        raise
        except UnicodeDecodeError as exc:
            raise AgentError("invalid_registry", "Registry is not valid UTF-8") from exc
        except OSError as exc:
            raise AgentError("registry_io_error", str(exc) or "Registry IO failed") from exc
        if text is None:
            return _empty_registry()
        try:
            payload = loads_strict(text)
        except AgentError as exc:
            if exc.code == "invalid_json":
                raise AgentError("invalid_registry", "Registry is not valid JSON") from exc
            raise
        return self._validate_payload(payload)

    def _write(self, payload: dict[str, Any]) -> None:
        try:
            text = dumps_canonical(payload)
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise AgentError("invalid_registry", "Registry contains text that is not valid UTF-8") from exc
        for attempt in range(_REGISTRY_IO_ATTEMPTS):
            try:
                _atomic_write_registry(self.path, text, expected_identity=self._parent_identity_at_construction)
                return
            except OSError as exc:
                if attempt + 1 < _REGISTRY_IO_ATTEMPTS and _is_sharing_violation(exc):
                    time.sleep(_REGISTRY_IO_RETRY_DELAY_S * (attempt + 1))
                    continue
                raise AgentError("registry_io_error", str(exc) or "Registry IO failed") from exc

    @staticmethod
    def _find(payload: dict[str, Any], project_id: str) -> dict[str, str] | None:
        return next((item for item in payload["projects"] if item["project_id"] == project_id), None)

    def add(self, project_id: str, root: str | Path, name: str | None = None) -> dict[str, Any]:
        identifier = _checked_project_id(project_id)
        canonical_root = _canonical_project_root(root)
        if name is not None and not isinstance(name, str):
            raise AgentError("invalid_project_name", "Project name must be a string")
        if name is not None:
            _checked_utf8(name, "invalid_project_name", "Project name must be valid UTF-8")
        record = {
            "project_id": identifier,
            "root": canonical_root.as_posix(),
            "name": identifier if name is None else name,
        }
        with self._transaction():
            payload = self._read()
            if self._find(payload, identifier) is not None:
                raise AgentError("project_exists", f"Project already exists: {identifier}")
            root_key = normalized_path_key(canonical_root)
            if any(normalized_path_key(item["root"]) == root_key for item in payload["projects"]):
                raise AgentError("duplicate_project_root", f"Project root is already registered: {canonical_root}")
            payload["projects"].append(record)
            payload["projects"].sort(key=lambda item: item["project_id"])
            self._write(payload)
        return dict(record)

    def remove(self, project_id: str) -> dict[str, Any]:
        identifier = _checked_project_id(project_id)
        with self._transaction():
            payload = self._read()
            record = self._find(payload, identifier)
            if record is None:
                raise AgentError("project_not_found", f"Unknown project: {identifier}")
            payload["projects"].remove(record)
            self._write(payload)
        return dict(record)

    def list(self) -> dict[str, Any]:
        payload = self._read()
        return {"projects": [dict(item) for item in payload["projects"]]}

    def resolve(self, project_id: str) -> Path:
        identifier = _checked_project_id(project_id)
        record = self._find(self._read(), identifier)
        if record is None:
            raise AgentError("project_not_found", f"Unknown project: {identifier}")
        root = _canonical_project_root(record["root"])
        if normalized_path_key(root) != normalized_path_key(record["root"]):
            raise AgentError("invalid_project_root", "Registered project root changed after registration")
        return root
