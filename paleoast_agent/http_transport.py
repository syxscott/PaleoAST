"""HTTP transport authentication and DNS-rebinding configuration for MCP."""

from __future__ import annotations

import hmac
import ipaddress
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_WILDCARD_HOSTS = ("0.0.0.0", "::")
_DEFAULT_TRUSTED_PROXIES = ("127.0.0.1", "::1")
_DEFAULT_ALLOWED_HOSTS = (
    "127.0.0.1:*",
    "localhost:*",
    "[::1]:*",
    "127.0.0.1",
    "localhost",
    "[::1]",
)
_DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:*",
    "http://localhost:*",
    "http://[::1]:*",
    "http://127.0.0.1",
    "http://localhost",
    "http://[::1]",
)
_DEFAULT_HTTPS_ALLOWED_ORIGINS = (
    "https://127.0.0.1:*",
    "https://localhost:*",
    "https://[::1]:*",
    "https://127.0.0.1",
    "https://localhost",
    "https://[::1]",
)
_RESERVED_HTTP_PATH_PREFIXES = ("/mcp", "/sse", "/messages", "/.well-known")


class StaticTokenVerifier:
    """Verify one static bearer token without importing MCP until authentication succeeds."""

    def __init__(self, expected_token: str):
        self._expected_token = expected_token.encode("utf-8")

    async def verify_token(self, token: str) -> Any | None:
        if not isinstance(token, str):
            return None
        if not hmac.compare_digest(token.encode("utf-8"), self._expected_token):
            return None

        try:
            from mcp.types import AccessToken
        except ImportError:  # mcp 1.26 exposes AccessToken from the auth provider module.
            from mcp.server.auth.provider import AccessToken

        return AccessToken(token=token, client_id="paleoast-agent", scopes=[])


@dataclass(frozen=True)
class HttpTransportConfig:
    """Validated settings for a FastMCP HTTP listener."""

    host: str = "127.0.0.1"
    port: int = 8000
    token: str | None = field(default=None, repr=False)
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    public_url: str | None = None
    tls_cert: str | Path | None = None
    tls_key: str | Path | None = field(default=None, repr=False)
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_scopes: tuple[str, ...] = ()
    rate_limit_per_minute: int | None = None
    rate_limit_burst: int | None = None
    metrics_path: str = "/metrics"
    trusted_proxies: tuple[str, ...] = _DEFAULT_TRUSTED_PROXIES

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_hosts", tuple(self.allowed_hosts))
        object.__setattr__(self, "allowed_origins", tuple(self.allowed_origins))
        if isinstance(self.trusted_proxies, str):
            raise ValueError("trusted_proxies must be a sequence of explicit IP addresses or networks")
        object.__setattr__(self, "trusted_proxies", tuple(self.trusted_proxies))
        scopes = (self.oidc_scopes,) if isinstance(self.oidc_scopes, str) else tuple(self.oidc_scopes)
        object.__setattr__(self, "oidc_scopes", scopes)
        if self.rate_limit_per_minute is not None and self.rate_limit_burst is None:
            object.__setattr__(self, "rate_limit_burst", self.rate_limit_per_minute)
        if self.host in _LOOPBACK_HOSTS:
            if not self.allowed_hosts:
                object.__setattr__(self, "allowed_hosts", _DEFAULT_ALLOWED_HOSTS)
            if not self.allowed_origins:
                origins = _DEFAULT_ALLOWED_ORIGINS
                if self.tls_cert is not None:
                    origins += _DEFAULT_HTTPS_ALLOWED_ORIGINS
                object.__setattr__(self, "allowed_origins", origins)

    def _validate_tls(self) -> None:
        if (self.tls_cert is None) != (self.tls_key is None):
            raise ValueError("tls_cert and tls_key must be configured together")
        if self.tls_cert is None:
            return
        try:
            cert_path = Path(self.tls_cert)
            key_path = Path(self.tls_key)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("TLS certificate and key paths are invalid") from exc
        if not cert_path.is_file():
            raise ValueError("TLS certificate file does not exist")
        if not key_path.is_file():
            raise ValueError("TLS key file does not exist")
        try:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        except (OSError, ssl.SSLError) as exc:
            raise ValueError("TLS certificate and key are invalid") from exc

    def _validate_oidc(self) -> None:
        has_issuer = self.oidc_issuer is not None
        has_audience = self.oidc_audience is not None
        if has_issuer != has_audience:
            raise ValueError("oidc_issuer and oidc_audience must be configured together")
        if self.token and has_issuer:
            raise ValueError("static token and OIDC authentication are mutually exclusive")
        if self.oidc_scopes and not has_issuer:
            raise ValueError("oidc_scopes require OIDC configuration")
        if any(not isinstance(scope, str) or not scope for scope in self.oidc_scopes):
            raise ValueError("oidc_scopes must contain non-empty strings")
        if not has_issuer:
            return
        try:
            parsed = urlsplit(self.oidc_issuer or "")
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("oidc_issuer must be an absolute HTTP(S) URL") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("oidc_issuer must be an absolute HTTP(S) URL without credentials, query, or fragment")
        if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError("oidc_issuer must use HTTPS except for loopback hosts")
        if not self.oidc_audience:
            raise ValueError("oidc_audience must be a non-empty string")
        if self.host in _WILDCARD_HOSTS and self.public_url is None:
            raise ValueError("OIDC authentication on wildcard hosts requires public_url for resource binding")
        resource_server_url = self._resource_server_url()
        if resource_server_url is not None:
            from .auth import _validated_http_url

            _validated_http_url(resource_server_url, "resource_server_url", allow_http=True)

    def _validate_rate_limit(self) -> None:
        if self.rate_limit_per_minute is None:
            if self.rate_limit_burst is not None:
                raise ValueError("rate_limit_burst requires rate_limit_per_minute")
            return
        if (
            isinstance(self.rate_limit_per_minute, bool)
            or not isinstance(self.rate_limit_per_minute, int)
            or self.rate_limit_per_minute <= 0
        ):
            raise ValueError("rate_limit_per_minute must be a positive integer")
        if (
            isinstance(self.rate_limit_burst, bool)
            or not isinstance(self.rate_limit_burst, int)
            or self.rate_limit_burst <= 0
        ):
            raise ValueError("rate_limit_burst must be a positive integer")

    def _validate_trusted_proxies(self) -> None:
        normalized: list[str] = []
        for proxy in self.trusted_proxies:
            if not isinstance(proxy, str) or not proxy or proxy == "*":
                raise ValueError("trusted_proxies must contain explicit IP addresses or networks")
            try:
                network = ipaddress.ip_network(proxy, strict=False)
            except ValueError as exc:
                raise ValueError("trusted_proxies must contain explicit IP addresses or networks") from exc
            if network.prefixlen == network.max_prefixlen:
                normalized.append(str(network.network_address))
            else:
                normalized.append(str(network))
        object.__setattr__(self, "trusted_proxies", tuple(normalized))

    def _validate_metrics_path(self) -> None:
        if not isinstance(self.metrics_path, str) or not self.metrics_path.startswith("/"):
            raise ValueError("metrics_path must be an absolute path")
        if "%" in self.metrics_path:
            raise ValueError("metrics_path must not contain percent-encoded characters")
        parsed = urlsplit(self.metrics_path)
        if "?" in self.metrics_path or "#" in self.metrics_path:
            raise ValueError("metrics_path must be an absolute path without query or fragment")
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or not parsed.path:
            raise ValueError("metrics_path must be an absolute path without query or fragment")
        if parsed.path == "/healthz" or any(
            parsed.path == prefix or parsed.path.startswith(prefix + "/") for prefix in _RESERVED_HTTP_PATH_PREFIXES
        ):
            raise ValueError("metrics_path must not collide with a reserved HTTP route")

    def validate(self) -> None:
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("port must be an integer between 1 and 65535")
        if self.public_url is not None:
            try:
                parsed = urlsplit(self.public_url)
                _ = parsed.port
            except ValueError as exc:
                raise ValueError("public_url must be an absolute HTTP(S) URL without credentials") from exc
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("public_url must be an absolute HTTP(S) URL without credentials, query, or fragment")
        self._validate_tls()
        self._validate_oidc()
        self._validate_rate_limit()
        self._validate_metrics_path()
        self._validate_trusted_proxies()
        if self.host in _LOOPBACK_HOSTS:
            return
        if not (self.token or self.oidc_issuer):
            raise ValueError("Non-loopback HTTP transports require a token or OIDC configuration")
        if not self.allowed_hosts:
            raise ValueError("Non-loopback HTTP transports require at least one allowed host")

    def _listener_url(self) -> str:
        url_host = self.host
        if ":" in url_host and not url_host.startswith("["):
            url_host = f"[{url_host}]"
        scheme = "https" if self.tls_cert is not None else "http"
        return f"{scheme}://{url_host}:{self.port}"

    def _resource_server_url(self) -> str | None:
        if self.public_url is None and self.host in _WILDCARD_HOSTS:
            return None
        return self.public_url or self._listener_url()

    def fastmcp_kwargs(self) -> dict[str, Any]:
        self.validate()

        from mcp.server.transport_security import TransportSecuritySettings

        kwargs: dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "transport_security": TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=list(self.allowed_hosts),
                allowed_origins=list(self.allowed_origins),
            ),
        }
        if not (self.token or self.oidc_issuer):
            return kwargs

        from mcp.server.auth.settings import AuthSettings

        url = self.public_url or self._listener_url()
        resource_server_url = self._resource_server_url()
        if self.token:
            kwargs["token_verifier"] = StaticTokenVerifier(self.token)
            kwargs["auth"] = AuthSettings(issuer_url=url, resource_server_url=resource_server_url)
        else:
            from .auth import OIDCTokenVerifier

            kwargs["token_verifier"] = OIDCTokenVerifier(
                self.oidc_issuer or "",
                self.oidc_audience or "",
                required_scopes=self.oidc_scopes,
                resource_server_url=resource_server_url,
            )
            kwargs["auth"] = AuthSettings(
                issuer_url=self.oidc_issuer or "",
                resource_server_url=resource_server_url,
                required_scopes=list(self.oidc_scopes),
            )
        return kwargs
