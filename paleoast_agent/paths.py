from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import AgentError


def safe_relative_path(value: str, *, allow_windows_aliases: bool = False) -> Path:
    if not isinstance(value, str):
        raise AgentError("path_escape", "Path must be a safe project-relative path")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        not value
        or not posix.parts
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or "\\" in value
        or chr(0) in value
        or (os.name == "nt" and not allow_windows_aliases and any(part.endswith((" ", ".")) for part in posix.parts))
        or any(
            ":" in part or PureWindowsPath(part).is_absolute() or PureWindowsPath(part).drive for part in posix.parts
        )
    ):
        raise AgentError("path_escape", "Path must be a safe project-relative path")
    relative = Path(*posix.parts)
    if relative.drive or relative.is_absolute():
        raise AgentError("path_escape", "Path must be a safe project-relative path")
    return relative


def checked_project_path(root: Path, relative: str | Path) -> Path:
    root = root.resolve()
    text = relative.as_posix() if isinstance(relative, Path) else str(relative)
    relative_path = safe_relative_path(text)
    try:
        candidate = (root / relative_path).resolve()
    except (OSError, RuntimeError) as exc:
        raise AgentError("path_escape", "Path cannot be resolved safely") from exc
    if not candidate.is_relative_to(root):
        raise AgentError("path_escape", "Path escapes the project root")
    return candidate


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or (callable(is_junction) and bool(is_junction()))


def checked_output_path(root: Path, relative: str | Path) -> Path:
    """Return a lexical output path whose existing parents contain no links."""

    root = Path(root).resolve()
    text = relative.as_posix() if isinstance(relative, Path) else str(relative)
    relative_path = safe_relative_path(text)
    current = root
    for part in relative_path.parts[:-1]:
        current = current / part
        if _is_link(current) or (current.exists() and not current.is_dir()):
            raise AgentError("path_escape", "Output parent must be a real directory inside the project root")
        try:
            resolved = current.resolve()
        except (OSError, RuntimeError) as exc:
            raise AgentError("path_escape", "Output parent cannot be resolved safely") from exc
        if not resolved.is_relative_to(root):
            raise AgentError("path_escape", "Output parent escapes the project root")
    destination = root / relative_path
    if _is_link(destination):
        raise AgentError("path_escape", "Output file must not be a symbolic link")
    try:
        resolved = destination.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise AgentError("path_escape", "Output path cannot be resolved safely") from exc
    if not resolved.is_relative_to(root):
        raise AgentError("path_escape", "Output path escapes the project root")
    return destination


def ensure_tree_within_root(root: Path) -> None:
    root = root.resolve()
    for path in root.rglob("*"):
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as exc:
            raise AgentError(
                "path_escape", f"Project link cannot be resolved safely: {path.relative_to(root)}"
            ) from exc
        if not resolved.is_relative_to(root):
            raise AgentError("path_escape", f"Project link escapes the project root: {path.relative_to(root)}")


def normalized_path_key(value: str | Path) -> str:
    text = value.as_posix() if isinstance(value, Path) else str(value)
    if os.name != "nt":
        return text
    windows_text = text.replace("\\", "/")
    canonical = "/".join(part.rstrip(" .") for part in windows_text.split("/"))
    return os.path.normcase(canonical)


def is_protected_project_path(value: str | Path) -> bool:
    text = value.as_posix() if isinstance(value, Path) else value
    relative = safe_relative_path(text, allow_windows_aliases=True)
    first = normalized_path_key(relative.parts[0]).casefold()
    return first in {"audit.jsonl", "agent-bridge.json", "snapshots", "patches", ".paleoast"}


def _stage_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def atomic_write_bytes(path: Path, data: bytes) -> None:
    temporary = _stage_bytes(Path(path), data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def safe_write_bytes(root: Path, relative: str | Path, data: bytes) -> None:
    destination = checked_output_path(root, relative)
    atomic_write_bytes(destination, data)


def safe_write_text(root: Path, relative: str | Path, text: str) -> None:
    safe_write_bytes(root, relative, text.encode("utf-8"))


def publish_files(root: Path, entries: Iterable[tuple[str | Path, bytes | None]]) -> None:
    """Publish a logical file transaction, restoring prior bytes on failure."""

    prepared: list[tuple[Path, bytes | None]] = []
    for relative, data in entries:
        destination = checked_output_path(root, relative)
        if destination.exists() and not destination.is_file():
            raise AgentError("path_escape", "Transaction destination is not a regular file")
        prepared.append((destination, data))
    previous: dict[Path, bytes | None] = {}
    staged: list[tuple[Path, Path]] = []
    replaced: list[Path] = []
    try:
        for destination, data in prepared:
            previous[destination] = destination.read_bytes() if destination.exists() else None
            if data is not None:
                staged.append((_stage_bytes(destination, data), destination))
        for temporary, destination in staged:
            os.replace(temporary, destination)
            replaced.append(destination)
        for destination, data in prepared:
            if data is None and destination not in replaced:
                destination.unlink(missing_ok=True)
                replaced.append(destination)
    except BaseException:
        for destination in reversed(replaced):
            prior = previous[destination]
            if prior is None:
                destination.unlink(missing_ok=True)
            else:
                atomic_write_bytes(destination, prior)
        raise
    finally:
        for temporary, destination in staged:
            temporary.unlink(missing_ok=True)
            if destination not in replaced and previous.get(destination) is None:
                destination.unlink(missing_ok=True)


def append_no_follow(path: Path, data: bytes) -> None:
    if _is_link(path):
        raise AgentError("path_escape", "Runtime file must not be a symbolic link")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "ab", closefd=True) as handle:
        file_stat = os.fstat(handle.fileno())
        if not stat.S_ISREG(file_stat.st_mode):
            raise AgentError("path_escape", "Runtime path must be a regular file")
        if file_stat.st_nlink != 1:
            raise AgentError("path_escape", "Runtime file must not have multiple hard links")
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
