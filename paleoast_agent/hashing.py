from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path, PurePosixPath

from .jsoncodec import dumps_canonical
from .paths import ensure_tree_within_root, normalized_path_key

HASH_VERSION = 2
LEGACY_HASH_VERSION = 1


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def is_symlink_path(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or (callable(is_junction) and bool(is_junction()))


def is_directory_symlink(path: Path) -> bool:
    if path.is_dir():
        return True
    if os.name != "nt" or not is_symlink_path(path):
        return False
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_DIRECTORY", 0x10))


def is_hash_excluded(relative: str | Path, excludes: tuple[str, ...]) -> bool:
    text = relative.as_posix() if isinstance(relative, Path) else str(relative)
    parts = PurePosixPath(text).parts
    if not parts:
        return False
    first = normalized_path_key(parts[0])
    return any(first == normalized_path_key(excluded) for excluded in excludes)


def _is_excluded_target(path: Path, exclusion_root: Path, excludes: tuple[str, ...]) -> bool:
    try:
        relative = path.relative_to(exclusion_root)
    except ValueError:
        return False
    return is_hash_excluded(relative, excludes)


def _hash_tree(
    root: Path,
    excludes: tuple[str, ...],
    active_targets: frozenset[Path],
    *,
    verify_root: bool,
    exclusion_root: Path,
) -> str:
    root = root.resolve()
    if verify_root:
        ensure_tree_within_root(root)
    active = active_targets | {root}
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if _is_excluded_target(path, exclusion_root, excludes):
            continue
        if is_symlink_path(path):
            entries.append((relative.as_posix(), _hash_link(path, excludes, active, exclusion_root)))
        elif path.is_file():
            entries.append((relative.as_posix(), hash_file(path)))
    return sha256_bytes(dumps_canonical(entries).encode("utf-8"))


def _hash_link(
    path: Path,
    excludes: tuple[str, ...],
    active_targets: frozenset[Path],
    exclusion_root: Path,
) -> str:
    target = os.readlink(path)
    resolved = path.resolve(strict=False)
    target_hash: str | None = None
    if not _is_excluded_target(resolved, exclusion_root, excludes) and resolved.exists():
        if resolved.is_dir():
            target_hash = (
                "cycle"
                if resolved in active_targets
                else _hash_tree(
                    resolved,
                    excludes,
                    active_targets,
                    verify_root=False,
                    exclusion_root=exclusion_root,
                )
            )
        elif resolved.is_file():
            target_hash = hash_file(resolved)
    payload = {"link_target": target, "target_hash": target_hash}
    return sha256_bytes(dumps_canonical(payload).encode("utf-8"))


def hash_path(path: Path, excludes: tuple[str, ...] = (), *, root: Path | None = None) -> str:
    """Hash a regular file or a link together with its resolved target content."""

    if not is_symlink_path(path):
        return hash_file(path)
    exclusion_root = Path(root).resolve() if root is not None else path.parent.resolve()
    return _hash_link(path, excludes, frozenset(), exclusion_root)


def _hash_tree_legacy(root: Path, excludes: tuple[str, ...]) -> str:
    ensure_tree_within_root(root)
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if is_hash_excluded(relative, excludes):
            continue
        if not path.is_file():
            continue
        entries.append((relative.as_posix(), hash_file(path)))
    return sha256_bytes(dumps_canonical(entries).encode("utf-8"))


def hash_tree(root: Path, excludes: tuple[str, ...] = (), *, version: int = HASH_VERSION) -> str:
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("Hash version must be an integer")
    if version == LEGACY_HASH_VERSION:
        return _hash_tree_legacy(root, excludes)
    if version != HASH_VERSION:
        raise ValueError(f"Unsupported hash version: {version}")
    resolved_root = root.resolve()
    return _hash_tree(
        resolved_root,
        excludes,
        frozenset(),
        verify_root=True,
        exclusion_root=resolved_root,
    )
