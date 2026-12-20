from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .jsoncodec import _is_canonical_native, dumps_canonical, to_jsonable
from .paths import append_no_follow, checked_output_path

_JSON_ENCODER = json.JSONEncoder(
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
)


def hash_json_stream(value: Any) -> str:
    """Return the SHA-256 of ``value``'s canonical JSON encoding, streamed.

    The result is identical to
    ``hashlib.sha256(dumps_canonical(value).encode("utf-8")).hexdigest()``, but
    the canonical text is fed to the hasher in chunks instead of being built as
    one full string, so a large payload (a matrix, say) never has to be
    materialised in memory before it is hashed.
    """
    payload = value if _is_canonical_native(value) else to_jsonable(value)
    digest = hashlib.sha256()
    for chunk in _JSON_ENCODER.iterencode(payload):
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


class AuditLog:
    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.path = self.project_root / "audit.jsonl"

    def record(
        self,
        tool: str,
        actor: str,
        status: str,
        details: dict[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> None:
        digest = hashlib.sha256(dumps_canonical(details or {}).encode("utf-8")).hexdigest()
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tool": tool,
            "actor": actor,
            "project_root": str(self.project_root),
            "status": status,
            "detail_keys": sorted((details or {}).keys()),
            "details_sha256": digest,
            "approval_id": approval_id,
        }
        destination = checked_output_path(self.project_root, "audit.jsonl")
        append_no_follow(destination, (json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def _record_best_effort(
    project_root: Path,
    tool: str,
    actor: str,
    status: str,
    details: dict[str, Any],
) -> None:
    try:
        AuditLog(project_root).record(tool, actor, status, details)
    except Exception:
        # Audit logging is best-effort and must not emit non-JSON CLI stderr.
        return


def audited_call(
    project_root: Path,
    tool: str,
    actor: str,
    func: Callable[..., Any],
    *args: Any,
    audit_details: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Return the operation result even if its best-effort audit write fails."""

    audit_payload = audit_details if audit_details is not None else {"args": args, "kwargs": kwargs}
    digest = hash_json_stream(audit_payload)
    try:
        result = func(*args, **kwargs)
    except Exception as exc:
        _record_best_effort(
            project_root,
            tool,
            actor,
            "failed",
            {"code": getattr(exc, "code", "tool_error"), "args_sha256": digest},
        )
        raise
    _record_best_effort(project_root, tool, actor, "succeeded", {"args_sha256": digest})
    return result
