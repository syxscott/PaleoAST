"""In-memory rate limiting and Prometheus metrics primitives."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Mapping
from typing import Any

_METRIC_NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_MAX_RATE_LIMIT_BUCKETS = 4096
_RATE_LIMIT_BUCKET_TTL_SECONDS = 300.0


class RateLimitExceeded(RuntimeError):  # noqa: N818
    """Raised when a token bucket cannot admit another request."""

    def __init__(self, retry_after: float):
        self.retry_after = max(0.0, retry_after)
        super().__init__("rate limit exceeded")


class TokenBucketRateLimiter:
    """Thread-safe, per-key token bucket using a monotonic clock."""

    def __init__(self, requests_per_minute: int, burst: int):
        if (
            isinstance(requests_per_minute, bool)
            or not isinstance(requests_per_minute, int)
            or requests_per_minute <= 0
        ):
            raise ValueError("requests_per_minute must be a positive integer")
        if isinstance(burst, bool) or not isinstance(burst, int) or burst < 1:
            raise ValueError("burst must be a positive integer")
        self._refill_rate = requests_per_minute / 60.0
        self._burst = burst
        self._bucket_ttl_seconds = max(_RATE_LIMIT_BUCKET_TTL_SECONDS, self._burst / self._refill_rate)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Consume one token or raise RateLimitExceeded without consuming one."""

        with self._lock:
            now = time.monotonic()
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= _MAX_RATE_LIMIT_BUCKETS:
                    expired_key = next(
                        (
                            bucket_key
                            for bucket_key, (_, updated_at) in self._buckets.items()
                            if now - updated_at >= self._bucket_ttl_seconds
                        ),
                        None,
                    )
                    if expired_key is None:
                        retry_after = min(
                            self._bucket_ttl_seconds - (now - updated_at) for _, updated_at in self._buckets.values()
                        )
                        raise RateLimitExceeded(max(0.0, retry_after))
                    del self._buckets[expired_key]
                tokens, updated_at = float(self._burst), now
            else:
                tokens, updated_at = bucket
            elapsed = max(0.0, now - updated_at)
            tokens = min(float(self._burst), tokens + elapsed * self._refill_rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return
            self._buckets[key] = (tokens, now)
            raise RateLimitExceeded((1.0 - tokens) / self._refill_rate)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class MetricsCollector:
    """Collect labeled counters and render deterministic Prometheus text."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[tuple[tuple[str, str], ...], int]] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, labels: Mapping[str, Any] | None = None) -> None:
        if not isinstance(name, str) or not _METRIC_NAME.fullmatch(name):
            raise ValueError("invalid metric name")
        normalized: list[tuple[str, str]] = []
        for label, value in sorted((labels or {}).items()):
            if not isinstance(label, str) or not _LABEL_NAME.fullmatch(label):
                raise ValueError("invalid label name")
            normalized.append((label, str(value)))
        series = tuple(normalized)
        with self._lock:
            metric = self._counts.setdefault(name, {})
            metric[series] = metric.get(series, 0) + 1

    def render_prometheus(self) -> str:
        with self._lock:
            snapshot = {name: dict(series) for name, series in self._counts.items()}
        lines: list[str] = []
        for name in sorted(snapshot):
            lines.append(f"# TYPE {name} counter")
            for labels, value in sorted(snapshot[name].items()):
                if labels:
                    rendered_labels = ",".join(f'{key}="{_escape_label(value)}"' for key, value in labels)
                    lines.append(f"{name}{{{rendered_labels}}} {value}")
                else:
                    lines.append(f"{name} {value}")
        return "\n".join(lines) + ("\n" if lines else "")
