from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from paleoast_agent.http_transport import HttpTransportConfig, StaticTokenVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_mcp() -> None:
    try:
        importlib.import_module("mcp")
    except ImportError as exc:
        pytest.skip(f"MCP SDK unavailable: {exc}")


def test_module_import_does_not_require_mcp() -> None:
    code = textwrap.dedent(
        """
        import builtins

        original_import = builtins.__import__

        def without_mcp(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "mcp" or name.startswith("mcp."):
                raise ImportError("mcp intentionally unavailable")
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = without_mcp
        import paleoast_agent.http_transport
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_defaults_enable_dns_rebinding_protection(host: str) -> None:
    config = HttpTransportConfig(host=host)

    assert config.allowed_hosts == (
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
        "127.0.0.1",
        "localhost",
        "[::1]",
    )
    assert config.allowed_origins == (
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]",
    )
    config.validate()


def test_trusted_proxies_default_to_loopback() -> None:
    assert HttpTransportConfig().trusted_proxies == ("127.0.0.1", "::1")


def test_trusted_proxy_networks_are_normalized() -> None:
    config = HttpTransportConfig(trusted_proxies=("10.0.0.1/8",))

    config.validate()

    assert config.trusted_proxies == ("10.0.0.0/8",)


def test_custom_trusted_proxies_are_preserved() -> None:
    config = HttpTransportConfig(trusted_proxies=("10.0.0.1", "2001:db8::/32"))

    assert config.trusted_proxies == ("10.0.0.1", "2001:db8::/32")
    config.validate()


@pytest.mark.parametrize("proxies", [("*",), ("",), ("not-an-ip",), ("127.0.0.1,*",), "127.0.0.1"])
def test_trusted_proxies_reject_non_explicit_values(proxies: Any) -> None:
    with pytest.raises(ValueError, match="trusted_proxies"):
        HttpTransportConfig(trusted_proxies=proxies).validate()  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "metrics_path",
    ["/metrics%3F", "/metrics%23", "/metrics%3fquery=1", "/%6dcp", "/%6Dcp", "/messages%2Fsession"],
)
def test_http_transport_rejects_percent_encoded_metrics_paths(metrics_path: str) -> None:
    with pytest.raises(ValueError, match="metrics_path"):
        HttpTransportConfig(metrics_path=metrics_path).validate()


@pytest.mark.parametrize("port", [0, -1, 65536, True, 1.5])
def test_http_transport_rejects_invalid_ports(port: Any) -> None:
    config = HttpTransportConfig(host="127.0.0.1", port=port)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="port"):
        config.validate()


def test_custom_loopback_allowlists_are_preserved() -> None:
    config = HttpTransportConfig(
        host="127.0.0.1",
        allowed_hosts=("paleoast.example:*",),
        allowed_origins=("http://paleoast.example:*",),
    )

    assert config.allowed_hosts == ("paleoast.example:*",)
    assert config.allowed_origins == ("http://paleoast.example:*",)


def test_explicit_allowlists_remain_strict() -> None:
    _require_mcp()
    from mcp.server.transport_security import TransportSecurityMiddleware

    config = HttpTransportConfig(
        host="127.0.0.1",
        allowed_hosts=("paleoast.example",),
        allowed_origins=("http://paleoast.example",),
    )
    middleware = TransportSecurityMiddleware(config.fastmcp_kwargs()["transport_security"])

    assert middleware._validate_host("paleoast.example")
    assert not middleware._validate_host("paleoast.example:8765")
    assert middleware._validate_origin("http://paleoast.example")
    assert not middleware._validate_origin("http://paleoast.example:8765")


@pytest.mark.parametrize(
    ("token", "allowed_hosts", "message"),
    [
        (None, ("paleoast.example:*",), "token"),
        ("secret", (), "allowed host"),
    ],
)
def test_non_loopback_requires_token_and_allowed_host(
    token: str | None, allowed_hosts: tuple[str, ...], message: str
) -> None:
    config = HttpTransportConfig(host="0.0.0.0", token=token, allowed_hosts=allowed_hosts)

    with pytest.raises(ValueError, match=message):
        config.validate()


def test_non_loopback_configuration_is_valid_with_token_and_allowed_host() -> None:
    config = HttpTransportConfig(
        host="192.0.2.10",
        port=9000,
        token="secret",
        allowed_hosts=("paleoast.example:*",),
        allowed_origins=("http://paleoast.example:*",),
    )

    config.validate()


def test_invalid_configuration_fails_before_importing_mcp() -> None:
    config = HttpTransportConfig(host="0.0.0.0")

    with pytest.raises(ValueError, match="token"):
        config.fastmcp_kwargs()


@pytest.mark.parametrize("token", ["", "wrong", "secret-extra", "sëcret"])
def test_static_token_verifier_rejects_non_matching_tokens(token: str) -> None:
    verifier = StaticTokenVerifier("secret")

    assert asyncio.run(verifier.verify_token(token)) is None


def test_static_token_verifier_uses_constant_time_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    comparisons: list[tuple[bytes, bytes]] = []

    def compare_digest(left: bytes, right: bytes) -> bool:
        comparisons.append((left, right))
        return False

    monkeypatch.setattr("paleoast_agent.http_transport.hmac.compare_digest", compare_digest)

    assert asyncio.run(StaticTokenVerifier("secret").verify_token("guess")) is None
    assert comparisons == [(b"guess", b"secret")]


def test_static_token_verifier_returns_access_token_for_match() -> None:
    _require_mcp()

    access_token = asyncio.run(StaticTokenVerifier("secret").verify_token("secret"))

    assert access_token is not None
    assert access_token.token == "secret"
    assert access_token.client_id
    assert access_token.scopes == []


def test_fastmcp_kwargs_without_token_always_enable_transport_security() -> None:
    _require_mcp()
    config = HttpTransportConfig(host="127.0.0.1", port=8123)

    kwargs = config.fastmcp_kwargs()

    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8123
    assert "token_verifier" not in kwargs
    assert "auth" not in kwargs
    security = kwargs["transport_security"]
    assert security.enable_dns_rebinding_protection is True
    assert security.allowed_hosts == list(config.allowed_hosts)
    assert security.allowed_origins == list(config.allowed_origins)


@pytest.mark.parametrize(
    ("host", "url_host"),
    [("127.0.0.1", "127.0.0.1"), ("localhost", "localhost"), ("::1", "[::1]")],
)
def test_fastmcp_kwargs_with_token_build_auth_urls(host: str, url_host: str) -> None:
    _require_mcp()
    config = HttpTransportConfig(host=host, port=8765, token="secret", allowed_hosts=("paleoast.example:*",))

    kwargs = config.fastmcp_kwargs()

    assert isinstance(kwargs["token_verifier"], StaticTokenVerifier)
    auth = kwargs["auth"]
    assert auth.issuer_url.scheme == "http"
    assert auth.issuer_url.host == url_host
    assert auth.issuer_url.port == 8765
    assert auth.resource_server_url == auth.issuer_url
    assert kwargs["transport_security"].enable_dns_rebinding_protection is True


@pytest.mark.parametrize(("host", "url_host"), [("0.0.0.0", "0.0.0.0"), ("::", "[::]")])
def test_fastmcp_wildcard_without_public_url_does_not_advertise_metadata(host: str, url_host: str) -> None:
    _require_mcp()
    config = HttpTransportConfig(host=host, port=8765, token="secret", allowed_hosts=("paleoast.example:*",))

    kwargs = config.fastmcp_kwargs()

    assert isinstance(kwargs["token_verifier"], StaticTokenVerifier)
    auth = kwargs["auth"]
    assert auth.issuer_url.host == url_host
    assert auth.resource_server_url is None


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10"])
def test_fastmcp_kwargs_use_explicit_public_url_for_auth_metadata(host: str) -> None:
    _require_mcp()
    public_url = "https://paleoast.example/mcp"
    config = HttpTransportConfig(
        host=host,
        port=8765,
        token="secret",
        allowed_hosts=("paleoast.example:*",),
        public_url=public_url,
    )

    kwargs = config.fastmcp_kwargs()

    auth = kwargs["auth"]
    assert str(auth.issuer_url).rstrip("/") == public_url
    assert str(auth.resource_server_url).rstrip("/") == public_url


@pytest.mark.parametrize(
    "public_url",
    [
        "paleoast.example",
        "ftp://paleoast.example",
        "https://user:password@paleoast.example",
        "https://paleoast.example/?query=1",
        "https://paleoast.example/#fragment",
    ],
)
def test_http_transport_rejects_invalid_public_url(public_url: str) -> None:
    config = HttpTransportConfig(host="127.0.0.1", public_url=public_url)

    with pytest.raises(ValueError, match="public_url"):
        config.validate()


def test_oidc_non_loopback_http_public_url_builds_resource_binding() -> None:
    _require_mcp()
    public_url = "http://paleoast.example/mcp"
    config = HttpTransportConfig(
        host="192.0.2.10",
        port=8765,
        oidc_issuer="https://issuer.example",
        oidc_audience="paleoast-agent",
        public_url=public_url,
        allowed_hosts=("paleoast.example:*",),
    )

    config.validate()
    kwargs = config.fastmcp_kwargs()

    assert getattr(kwargs["token_verifier"], "_resource_server_url", None) == public_url
    assert str(kwargs["auth"].resource_server_url).rstrip("/") == public_url


def test_oidc_validate_checks_derived_resource_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    config = HttpTransportConfig(
        host="192.0.2.10",
        port=8765,
        oidc_issuer="https://issuer.example",
        oidc_audience="paleoast-agent",
        allowed_hosts=("paleoast.example:*",),
    )
    monkeypatch.setattr(HttpTransportConfig, "_listener_url", lambda self: "not-a-url")

    with pytest.raises(ValueError, match="resource_server_url"):
        config.validate()


def test_oidc_verifier_is_bound_to_public_resource_url() -> None:
    _require_mcp()
    public_url = "https://paleoast.example/mcp"
    config = HttpTransportConfig(
        host="127.0.0.1",
        port=8765,
        oidc_issuer="https://issuer.example",
        oidc_audience="paleoast-agent",
        public_url=public_url,
    )

    kwargs = config.fastmcp_kwargs()

    assert getattr(kwargs["token_verifier"], "_resource_server_url", None) == public_url
    assert str(kwargs["auth"].resource_server_url).rstrip("/") == public_url


def test_oidc_wildcard_without_public_url_requires_resource_binding() -> None:
    config = HttpTransportConfig(
        host="0.0.0.0",
        oidc_issuer="https://issuer.example",
        oidc_audience="paleoast-agent",
        allowed_hosts=("paleoast.example:*",),
    )

    with pytest.raises(ValueError, match="public_url"):
        config.validate()


def test_fastmcp_accepts_generated_kwargs() -> None:
    _require_mcp()
    from mcp.server.fastmcp import FastMCP

    config = HttpTransportConfig(host="127.0.0.1", port=8765, token="secret")

    server = FastMCP("PaleoAST transport test", **config.fastmcp_kwargs())

    assert server.settings.host == "127.0.0.1"
    assert server.settings.port == 8765
