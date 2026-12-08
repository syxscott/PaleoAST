from __future__ import annotations

from typing import Any


class AgentError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        retryable: bool = False,
        traceback: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.retryable = retryable
        self.traceback = traceback

    def __reduce__(self) -> tuple[type[AgentError], tuple[str, str, dict[str, Any], bool, str | None]]:
        return type(self), (self.code, self.message, self.details, self.retryable, self.traceback)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
            "retryable": self.retryable,
            "traceback": self.traceback,
        }
