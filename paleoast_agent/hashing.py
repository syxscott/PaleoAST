from __future__ import annotations

import hashlib
from pathlib import Path

from .jsoncodec import dumps_canonical
from .paths import ensure_tree_within_root


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def hash_tree(root: Path, excludes: tuple[str, ...] = ()) -> str:
    ensure_tree_within_root(root)
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in excludes for part in relative.parts):
            continue
        if not path.is_file():
            continue
        entries.append((relative.as_posix(), hash_file(path)))
    return sha256_bytes(dumps_canonical(entries).encode("utf-8"))
