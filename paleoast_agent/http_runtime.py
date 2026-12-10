"""uvicorn runtime wiring for authenticated MCP HTTP transports."""

from __future__ import annotations

import math
import os
import re
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .http_transport import HttpTransportConfig
from .operations import MetricsCollector, RateLimitExceeded, TokenBucketRateLimiter

_HTTP_METHOD_LABELS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "CONNECT", "TRACE"})


def _cors_origin_regex(allowed_origins: tuple[str, ...]) -> str | None:
    patterns = [re.escape(origin[:-2]) + r":[0-9]+" for origin in allowed_origins if origin.endswith(":*")]
    return "^(?:" + "|".join(patterns) + ")$" if patterns else None


class MetricsMiddleware:
    """Count HTTP requests without recording paths, queries, or credentials."""

    def __init__(self, app: ASGIApp, collector: MetricsCollector):
        self.app = app
        self.collector = collector

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status_code = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            method = str(scope.get("method", "UNKNOWN")).upper()
            if method not in _HTTP_METHOD_LABELS:
                method = "OTHER"
            self.collector.increment(
                "http_requests_total",
                {"method": method, "status": str(status_code)},
            )


class TokenBucketRateLimiterMiddleware:
    """Apply a per-client-IP token bucket to HTTP requests."""

    def __init__(
        self,
        app: ASGIApp,
        limiter: TokenBucketRateLimiter,
        collector: MetricsCollector,
        exempt_paths: tuple[str, ...] = (),
    ):
        self.app = app
        self.limiter = limiter
        self.collector = collector
        self.exempt_paths = set(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in self.exempt_paths:
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        key = client[0] if client and client[0] else "anonymous"
        try:
            self.limiter.check(key)
        except RateLimitExceeded as exc:
            self.collector.increment("http_rate_limited_total")
            response = JSONResponse(
                {"detail": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(max(1, math.ceil(exc.retry_after)))},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def build_http_app(server: Any, transport: str, config: HttpTransportConfig) -> Starlette:
    """Build the Starlette app with operational routes and middleware."""

    if transport == "streamable-http":
        app = server.streamable_http_app()
    elif transport == "sse":
        app = server.sse_app()
    else:
        raise ValueError(f"Unsupported HTTP transport: {transport}")

    collector = MetricsCollector()

    async def health(_request: Any) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def metrics(_request: Any) -> Response:
        return Response(
            collector.render_prometheus(),
            media_type="text/plain",
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    app.add_route("/healthz", health, methods=["GET"])
    app.add_route(config.metrics_path, metrics, methods=["GET"])
    if config.rate_limit_per_minute is not None:
        limiter = TokenBucketRateLimiter(config.rate_limit_per_minute, config.rate_limit_burst or 0)
        app.add_middleware(
            TokenBucketRateLimiterMiddleware,
            limiter=limiter,
            collector=collector,
            exempt_paths=("/healthz", config.metrics_path),
        )
    app.add_middleware(MetricsMiddleware, collector=collector)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.allowed_origins),
        allow_origin_regex=_cors_origin_regex(config.allowed_origins),
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Mcp-Session-Id", "MCP-Protocol-Version", "Last-Event-ID"],
        expose_headers=["Mcp-Session-Id"],
        allow_credentials=False,
        max_age=600,
    )
    return app


def run_http_server(server: Any, transport: str, config: HttpTransportConfig) -> None:
    """Run a FastMCP HTTP transport with TLS, rate limiting, health, and metrics."""

    config.validate()
    app = build_http_app(server, transport, config)
    uvicorn_config = uvicorn.Config(
        app,
        host=config.host,
        port=config.port,
        ssl_certfile=os.fspath(config.tls_cert) if config.tls_cert is not None else None,
        ssl_keyfile=os.fspath(config.tls_key) if config.tls_key is not None else None,
        access_log=False,
        forwarded_allow_ips=",".join(config.trusted_proxies),
        log_level="info",
    )
    uvicorn.Server(uvicorn_config).run()
