from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from paleoast_agent import http_runtime
from paleoast_agent.auth import OIDCTokenVerifier
from paleoast_agent.http_transport import HttpTransportConfig


class FakeFastMCP:
    def __init__(self) -> None:
        self.app = Starlette(routes=[Route("/mcp", lambda request: PlainTextResponse("mcp"))])

    def streamable_http_app(self) -> Starlette:
        return self.app

    def sse_app(self) -> Starlette:
        return self.app


class RequireBearerMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and Headers(scope=scope).get("authorization") != "Bearer top-secret":
            await JSONResponse({"detail": "unauthorized"}, status_code=401)(scope, receive, send)
            return
        await self.app(scope, receive, send)


class AuthenticatedFakeFastMCP(FakeFastMCP):
    def streamable_http_app(self) -> Starlette:
        app = super().streamable_http_app()
        app.add_middleware(RequireBearerMiddleware)
        return app


def _capture_run(
    monkeypatch: pytest.MonkeyPatch,
    server: FakeFastMCP,
    config: HttpTransportConfig,
    *,
    transport: str = "streamable-http",
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class FakeUvicornConfig:
        def __init__(self, app: Any, **kwargs: Any) -> None:
            captured["app"] = app
            captured["kwargs"] = kwargs

    class FakeUvicornServer:
        def __init__(self, uvicorn_config: FakeUvicornConfig) -> None:
            captured["server_config"] = uvicorn_config

        def run(self) -> None:
            captured["ran"] = True

    monkeypatch.setattr(http_runtime.uvicorn, "Config", FakeUvicornConfig)
    monkeypatch.setattr(http_runtime.uvicorn, "Server", FakeUvicornServer)
    http_runtime.run_http_server(server, transport, config)  # type: ignore[arg-type]
    return captured


async def _request(
    app: Starlette,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    client_addr: tuple[str, int] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app, client=client_addr)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, headers=headers)


def test_cors_preflight_allows_configured_origin_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    origin = "https://paleoast.example"
    config = HttpTransportConfig(token="top-secret", allowed_origins=(origin,))
    captured = _capture_run(monkeypatch, AuthenticatedFakeFastMCP(), config)

    response = asyncio.run(
        _request(
            captured["app"],
            "/mcp",
            method="OPTIONS",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type,mcp-session-id",
            },
        )
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "POST" in {item.strip() for item in response.headers["access-control-allow-methods"].split(",")}
    allowed_headers = {item.strip().lower() for item in response.headers["access-control-allow-headers"].split(",")}
    assert {"authorization", "content-type", "mcp-session-id"} <= allowed_headers
    assert "access-control-allow-credentials" not in response.headers

    unauthenticated = asyncio.run(_request(captured["app"], "/mcp", headers={"Origin": origin}))
    assert unauthenticated.status_code == 401


@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [
        ("http://localhost:3000", 200),
        ("http://127.0.0.1:5173", 200),
        ("http://[::1]:8080", 200),
        ("http://localhost.evil:3000", 400),
        ("http://127.0.0.1.evil:5173", 400),
        ("http://[::1].evil:8080", 400),
    ],
)
def test_cors_preflight_matches_default_loopback_origins_with_explicit_ports(
    monkeypatch: pytest.MonkeyPatch, origin: str, expected_status: int
) -> None:
    captured = _capture_run(monkeypatch, FakeFastMCP(), HttpTransportConfig())

    response = asyncio.run(
        _request(
            captured["app"],
            "/mcp",
            method="OPTIONS",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
    )

    assert response.status_code == expected_status
    if expected_status == 200:
        assert response.headers["access-control-allow-origin"] == origin
    else:
        assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize(
    ("origin", "method", "requested_headers"),
    [
        ("https://evil.example", "POST", "content-type"),
        ("https://paleoast.example", "PUT", "content-type"),
        ("https://paleoast.example", "POST", "x-not-allowed"),
    ],
)
def test_cors_preflight_rejects_unconfigured_origin_method_or_header(
    monkeypatch: pytest.MonkeyPatch, origin: str, method: str, requested_headers: str
) -> None:
    config = HttpTransportConfig(token="top-secret", allowed_origins=("https://paleoast.example",))
    captured = _capture_run(monkeypatch, AuthenticatedFakeFastMCP(), config)

    response = asyncio.run(
        _request(
            captured["app"],
            "/mcp",
            method="OPTIONS",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": method,
                "Access-Control-Request-Headers": requested_headers,
            },
        )
    )

    assert response.status_code == 400
    if origin != "https://paleoast.example":
        assert "access-control-allow-origin" not in response.headers


def _write_tls_files(tmp_path: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def test_run_http_server_exposes_health_and_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(rate_limit_per_minute=600, rate_limit_burst=10)
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)

    health = asyncio.run(_request(captured["app"], "/healthz"))
    metrics = asyncio.run(_request(captured["app"], "/metrics"))

    assert captured["ran"] is True
    assert captured["kwargs"]["access_log"] is False
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert metrics.status_code == 200
    assert metrics.headers["content-type"].startswith("text/plain")
    assert "http_requests_total" in metrics.text


def test_run_http_server_supports_custom_metrics_path(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(metrics_path="/internal/metrics")
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)

    response = asyncio.run(_request(captured["app"], "/internal/metrics"))

    assert response.status_code == 200
    assert asyncio.run(_request(captured["app"], "/metrics")).status_code == 404


def test_metrics_path_uses_bounded_method_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(rate_limit_per_minute=1, rate_limit_burst=1)
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)
    app = captured["app"]

    for method in ("GET", "POST", "PROPFIND", "CUSTOM"):
        asyncio.run(_request(app, "/metrics", method=method))
    metrics = asyncio.run(_request(app, "/metrics"))

    assert 'http_requests_total{method="GET",status="200"} 1' in metrics.text
    assert 'http_requests_total{method="POST",status="405"} 1' in metrics.text
    assert 'http_requests_total{method="OTHER",status="405"} 2' in metrics.text
    assert "PROPFIND" not in metrics.text
    assert "CUSTOM" not in metrics.text


def test_run_http_server_returns_429_when_bucket_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(token="top-secret", rate_limit_per_minute=60, rate_limit_burst=1)
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)
    app = captured["app"]

    first = asyncio.run(_request(app, "/mcp"))
    second = asyncio.run(_request(app, "/mcp"))
    health = asyncio.run(_request(app, "/healthz"))
    metrics = asyncio.run(_request(app, "/metrics"))

    assert first.status_code == 200
    assert second.status_code == 429
    assert "retry-after" in second.headers
    assert "top-secret" not in second.text
    assert health.status_code == 200
    assert metrics.status_code == 200
    assert "http_rate_limited_total" in metrics.text


def test_run_http_server_does_not_log_static_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    config = HttpTransportConfig(token="super-secret-token")

    _capture_run(monkeypatch, FakeFastMCP(), config)

    assert "super-secret-token" not in caplog.text


def test_run_http_server_uses_explicit_trusted_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(trusted_proxies=("10.0.0.1", "2001:db8::1"))
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)

    assert captured["kwargs"]["forwarded_allow_ips"] == "10.0.0.1,2001:db8::1"


def test_run_http_server_can_disable_proxy_trust(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_run(monkeypatch, FakeFastMCP(), HttpTransportConfig(trusted_proxies=()))

    assert captured["kwargs"]["forwarded_allow_ips"] == ""


def test_rate_limiter_uses_forwarded_client_from_trusted_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(rate_limit_per_minute=60, rate_limit_burst=1)
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)
    app = ProxyHeadersMiddleware(captured["app"], trusted_hosts=captured["kwargs"]["forwarded_allow_ips"])

    async def requests() -> list[int]:
        statuses = []
        for forwarded_for in ("198.51.100.1", "198.51.100.1", "198.51.100.2"):
            response = await _request(
                app,
                "/mcp",
                headers={"x-forwarded-for": forwarded_for},
                client_addr=("127.0.0.1", 1234),
            )
            statuses.append(response.status_code)
        return statuses

    assert asyncio.run(requests()) == [200, 429, 200]


def test_normalized_proxy_network_controls_forwarded_rate_limit_key(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(
        trusted_proxies=("10.0.0.1/8",),
        rate_limit_per_minute=60,
        rate_limit_burst=1,
    )
    captured = _capture_run(monkeypatch, FakeFastMCP(), config)
    app = ProxyHeadersMiddleware(captured["app"], trusted_hosts=captured["kwargs"]["forwarded_allow_ips"])

    async def requests() -> list[int]:
        statuses = []
        for forwarded_for in ("198.51.100.1", "198.51.100.1", "198.51.100.2"):
            response = await _request(
                app,
                "/mcp",
                headers={"x-forwarded-for": forwarded_for},
                client_addr=("10.1.2.3", 1234),
            )
            statuses.append(response.status_code)
        return statuses

    assert asyncio.run(requests()) == [200, 429, 200]
    assert captured["kwargs"]["forwarded_allow_ips"] == "10.0.0.0/8"


def test_tls_configuration_requires_both_files(tmp_path: Path) -> None:
    config = HttpTransportConfig(tls_cert=tmp_path / "cert.pem")

    with pytest.raises(ValueError, match="tls_key"):
        config.validate()


def test_tls_configuration_rejects_missing_or_invalid_files(tmp_path: Path) -> None:
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_text("not a certificate", encoding="utf-8")
    key_path.write_text("not a key", encoding="utf-8")

    with pytest.raises(ValueError, match="TLS"):
        HttpTransportConfig(tls_cert=cert_path, tls_key=key_path).validate()


def test_tls_configuration_is_passed_to_uvicorn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cert_path, key_path = _write_tls_files(tmp_path)
    config = HttpTransportConfig(tls_cert=cert_path, tls_key=key_path)

    captured = _capture_run(monkeypatch, FakeFastMCP(), config)

    assert captured["kwargs"]["ssl_certfile"] == str(cert_path)
    assert captured["kwargs"]["ssl_keyfile"] == str(key_path)


def test_tls_loopback_defaults_allow_https_origins(tmp_path: Path) -> None:
    cert_path, key_path = _write_tls_files(tmp_path)
    config = HttpTransportConfig(tls_cert=cert_path, tls_key=key_path)

    assert set(config.allowed_origins) == {
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]",
        "https://127.0.0.1:*",
        "https://localhost:*",
        "https://[::1]:*",
        "https://127.0.0.1",
        "https://localhost",
        "https://[::1]",
    }


def test_run_http_server_trusts_only_loopback_proxies_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_run(monkeypatch, FakeFastMCP(), HttpTransportConfig())

    assert captured["kwargs"].get("forwarded_allow_ips") == "127.0.0.1,::1"


def test_tls_configuration_uses_https_for_default_auth_url(tmp_path: Path) -> None:
    cert_path, key_path = _write_tls_files(tmp_path)
    config = HttpTransportConfig(token="secret", tls_cert=cert_path, tls_key=key_path)

    kwargs = config.fastmcp_kwargs()

    assert kwargs["auth"].issuer_url.scheme == "https"


def test_oidc_transport_configuration_builds_verifier_and_scopes() -> None:
    config = HttpTransportConfig(
        host="0.0.0.0",
        oidc_issuer="https://issuer.example",
        oidc_audience="paleoast-agent",
        oidc_scopes=("read", "write"),
        public_url="https://paleoast.example/mcp",
        allowed_hosts=("paleoast.example:*",),
    )

    kwargs = config.fastmcp_kwargs()

    assert isinstance(kwargs["token_verifier"], OIDCTokenVerifier)
    assert kwargs["auth"].issuer_url.host == "issuer.example"
    assert kwargs["auth"].required_scopes == ["read", "write"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"oidc_issuer": "https://issuer.example"},
        {"oidc_audience": "paleoast-agent"},
        {"oidc_issuer": "https://issuer.example", "oidc_audience": "paleoast-agent", "token": "secret"},
        {"oidc_issuer": "not-a-url", "oidc_audience": "paleoast-agent"},
        {"oidc_issuer": "http://issuer.example", "oidc_audience": "paleoast-agent"},
    ],
)
def test_oidc_transport_configuration_rejects_invalid_combinations(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        HttpTransportConfig(**kwargs).validate()


@pytest.mark.parametrize("issuer", ["http://localhost:8080", "http://127.0.0.1:8080", "http://[::1]:8080"])
def test_oidc_transport_allows_loopback_http_issuers(issuer: str) -> None:
    config = HttpTransportConfig(oidc_issuer=issuer, oidc_audience="paleoast-agent")

    config.validate()


@pytest.mark.parametrize(
    "metrics_path",
    [
        "metrics",
        "/metrics?query=1",
        "/metrics#fragment",
        "/metrics?",
        "/metrics#",
        "",
        "/healthz",
        "/mcp",
        "/sse",
        "/messages",
        "/messages/",
        "/messages/session",
        "/.well-known/oauth-protected-resource",
        "/.well-known/openid-configuration",
    ],
)
def test_http_runtime_rejects_invalid_metrics_paths(metrics_path: str) -> None:
    with pytest.raises(ValueError, match="metrics_path"):
        HttpTransportConfig(metrics_path=metrics_path).validate()


def test_run_http_server_rejects_non_http_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="transport"):
        http_runtime.run_http_server(FakeFastMCP(), "stdio", HttpTransportConfig())  # type: ignore[arg-type]
