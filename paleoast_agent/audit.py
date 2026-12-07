from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .jsoncodec import dumps_canonical


class AuditLog:
    def __init__(self, project_root: Path) -> None:
        self.path = Path(project_root) / "audit.jsonl"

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
            "project_root": str(self.path.parent.resolve()),
            "status": status,
            "detail_keys": sorted((details or {}).keys()),
            "details_sha256": digest,
            "approval_id": approval_id,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def audited_call(
    project_root: Path,
    tool: str,
    actor: str,
    func: Callable[..., Any],
    *args: Any,
    audit_details: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    audit_payload = audit_details if audit_details is not None else {"args": args, "kwargs": kwargs}
    digest = hashlib.sha256(dumps_canonical(audit_payload).encode("utf-8")).hexdigest()
    try:
        result = func(*args, **kwargs)
    except Exception as exc:
        AuditLog(project_root).record(
            tool, actor, "failed", {"code": getattr(exc, "code", "tool_error"), "args_sha256": digest}
        )
        raise
    AuditLog(project_root).record(tool, actor, "succeeded", {"args_sha256": digest})
    return result
