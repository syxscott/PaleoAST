from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import AgentError


def safe_relative_path(value: str) -> Path:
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
