from __future__ import annotations

import pytest

from paleoast_agent import operations


def test_token_bucket_allows_burst_then_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(operations.time, "monotonic", lambda: clock[0])
    limiter = operations.TokenBucketRateLimiter(requests_per_minute=60, burst=2)

    limiter.check("client-a")
    limiter.check("client-a")
    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("client-a")
    limiter.check("client-b")


def test_token_bucket_refills_at_configured_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(operations.time, "monotonic", lambda: clock[0])
    limiter = operations.TokenBucketRateLimiter(requests_per_minute=60, burst=1)

    limiter.check("client-a")
    clock[0] = 0.5
    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("client-a")
    clock[0] = 1.0
    limiter.check("client-a")
    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("client-a")


def test_token_bucket_rejects_new_keys_at_capacity_without_resetting_quotas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(operations.time, "monotonic", lambda: clock[0])
    limiter = operations.TokenBucketRateLimiter(requests_per_minute=60, burst=1)
    limiter.check("client-a")
    for index in range(4095):
        limiter.check(f"client-{index}")

    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("overflow-client")
    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("client-a")

    assert len(limiter._buckets) == 4096
    assert "client-a" in limiter._buckets


def test_token_bucket_reclaims_only_fully_refilled_idle_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(operations.time, "monotonic", lambda: clock[0])
    limiter = operations.TokenBucketRateLimiter(requests_per_minute=60, burst=1)
    limiter.check("client-a")
    for index in range(4095):
        limiter.check(f"client-{index}")

    with pytest.raises(operations.RateLimitExceeded):
        limiter.check("overflow-client")

    clock[0] = 301.0
    limiter.check("new-client")

    assert len(limiter._buckets) == 4096
    assert "client-a" not in limiter._buckets


def test_token_bucket_reads_monotonic_clock_while_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = operations.TokenBucketRateLimiter(requests_per_minute=60, burst=1)
    lock_states: list[bool] = []

    def monotonic() -> float:
        lock_states.append(limiter._lock.locked())
        return 0.0

    monkeypatch.setattr(operations.time, "monotonic", monotonic)
    limiter.check("client-a")

    assert lock_states == [True]


@pytest.mark.parametrize(
    ("requests_per_minute", "burst"),
    [(0, 1), (-1, 1), (60, 0), (60, -1), (True, 1), (60, True), (1.5, 1), (60, 1.5)],
)
def test_token_bucket_rejects_invalid_configuration(requests_per_minute: float, burst: float) -> None:
    with pytest.raises(ValueError):
        operations.TokenBucketRateLimiter(requests_per_minute=requests_per_minute, burst=burst)  # type: ignore[arg-type]


def test_metrics_collector_renders_sorted_prometheus_counters() -> None:
    collector = operations.MetricsCollector()
    collector.increment("http_requests_total", {"method": "GET", "status": "200"})
    collector.increment("http_requests_total", {"method": "GET", "status": "200"})
    collector.increment("http_requests_total", {"method": "POST", "status": "429"})

    rendered = collector.render_prometheus()

    assert "# TYPE http_requests_total counter" in rendered
    assert 'http_requests_total{method="GET",status="200"} 2' in rendered
    assert 'http_requests_total{method="POST",status="429"} 1' in rendered
    assert rendered.index('method="GET"') < rendered.index('method="POST"')


def test_metrics_collector_escapes_label_values() -> None:
    collector = operations.MetricsCollector()
    collector.increment("requests_total", {"path": 'a"b\\c\nd'})

    assert 'requests_total{path="a\\"b\\\\c\\nd"} 1' in collector.render_prometheus()


@pytest.mark.parametrize("name", ["", "1invalid", "invalid-name", "invalid name"])
def test_metrics_collector_rejects_invalid_metric_names(name: str) -> None:
    with pytest.raises(ValueError, match="metric"):
        operations.MetricsCollector().increment(name)


@pytest.mark.parametrize("label", ["", "1invalid", "invalid-name", "invalid name"])
def test_metrics_collector_rejects_invalid_label_names(label: str) -> None:
    with pytest.raises(ValueError, match="label"):
        operations.MetricsCollector().increment("requests_total", {label: "value"})
