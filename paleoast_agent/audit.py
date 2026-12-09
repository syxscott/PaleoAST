from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .jsoncodec import dumps_canonical
from .paths import append_no_follow, checked_output_path

logger = logging.getLogger(__name__)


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
    except Exception as exc:
        logger.warning("Audit write failed for %s (%s): %s", tool, status, type(exc).__name__)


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
    digest = hashlib.sha256(dumps_canonical(audit_payload).encode("utf-8")).hexdigest()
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
