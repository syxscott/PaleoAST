from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunRecord:
    run_id: str
    analysis: str
    status: str
    summary: str
    data: Any = None
    warnings: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    input_hash: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    payload: Any = field(default=None, repr=False)
    software: dict[str, Any] = field(default_factory=dict)
    plugin: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "analysis": self.analysis,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "warnings": self.warnings,
            "error": self.error,
            "input_hash": self.input_hash,
            "params": self.params,
            "seed": self.seed,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "software": self.software,
            "plugin": self.plugin,
        }
