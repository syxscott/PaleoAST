from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from .jsoncodec import dumps_canonical
from .paths import ensure_tree_within_root, normalized_path_key


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def is_hash_excluded(relative: str | Path, excludes: tuple[str, ...]) -> bool:
    text = relative.as_posix() if isinstance(relative, Path) else str(relative)
    parts = PurePosixPath(text).parts
    if not parts:
        return False
    first = normalized_path_key(parts[0])
    return any(first == normalized_path_key(excluded) for excluded in excludes)


def hash_tree(root: Path, excludes: tuple[str, ...] = ()) -> str:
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
