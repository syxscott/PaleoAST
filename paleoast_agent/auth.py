"""OIDC bearer-token verification and scope enforcement helpers."""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from collections.abc import Callable, Iterable
from functools import wraps
from typing import Any, TypeVar
from urllib.parse import urlsplit

import httpx
import jwt

_ASYMMETRIC_ALGORITHMS = frozenset(
    {
        "RS256",
        "RS384",
        "RS512",
        "PS256",
        "PS384",
        "PS512",
        "ES256",
        "ES384",
        "ES512",
        "EdDSA",
    }
)
_F = TypeVar("_F", bound=Callable[..., Any])
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_JWKS_MIN_REFRESH_INTERVAL_SECONDS = 30.0
_JWKS_FAILED_REFRESH_RETRY_SECONDS = 5.0
_DISCOVERY_FAILED_RETRY_SECONDS = 5.0


class InsufficientScopeError(PermissionError):
    """Raised only when an access token lacks a required OIDC scope."""


def _normalize_scopes(required_scopes: Iterable[str] | str) -> tuple[str, ...]:
    values = (required_scopes,) if isinstance(required_scopes, str) else tuple(required_scopes)
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("required scopes must be non-empty strings")
    return tuple(dict.fromkeys(values))


def _current_access_token() -> Any | None:
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:
        return None
    return get_access_token()


def _require_scopes(required_scopes: tuple[str, ...]) -> None:
    access_token = _current_access_token()
    granted = set(getattr(access_token, "scopes", ()) or ()) if access_token is not None else set()
    if not set(required_scopes).issubset(granted):
        raise InsufficientScopeError("insufficient_scope")


def enforce_scopes(required_scopes: Iterable[str] | str) -> Callable[[_F], _F]:
    """Decorate a tool so it runs only when the request token has every scope."""

    required = _normalize_scopes(required_scopes)
    if not required:
        return lambda func: func

    def decorate(func: _F) -> _F:
        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                _require_scopes(required)
                return await func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            _require_scopes(required)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def _validated_http_url(value: str, field: str, *, allow_http: bool = False) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an absolute HTTP(S) URL")
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field} must be an absolute HTTP(S) URL") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{field} must be an absolute HTTP(S) URL without credentials, query, or fragment")
    if parsed.scheme == "http" and not allow_http and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"{field} must use HTTPS except for loopback hosts")
    return value


class OIDCTokenVerifier:
    """Verify OIDC JWTs against a discovered JWKS without logging credentials."""

    def __init__(
        self,
        issuer_url: str,
        audience: str,
        required_scopes: Iterable[str] | str = (),
        jwks_cache_seconds: float = 300,
        http_timeout: float = 5.0,
        resource_server_url: str | None = None,
    ):
        self._issuer_url = _validated_http_url(issuer_url, "issuer_url")
        if not isinstance(audience, str) or not audience:
            raise ValueError("audience must be a non-empty string")
        if (
            isinstance(jwks_cache_seconds, bool)
            or not isinstance(jwks_cache_seconds, (int, float))
            or not math.isfinite(jwks_cache_seconds)
            or jwks_cache_seconds < 0
        ):
            raise ValueError("jwks_cache_seconds must be a non-negative finite number")
        if (
            isinstance(http_timeout, bool)
            or not isinstance(http_timeout, (int, float))
            or not math.isfinite(http_timeout)
            or http_timeout <= 0
        ):
            raise ValueError("http_timeout must be a positive finite number")
        self._resource_server_url = (
            _validated_http_url(resource_server_url, "resource_server_url", allow_http=True)
            if resource_server_url is not None
            else None
        )
        self._audience = audience
        self._required_scopes = frozenset(_normalize_scopes(required_scopes))
        self._jwks_cache_seconds = float(jwks_cache_seconds)
        self._http_timeout = float(http_timeout)
        self._discovery_cache: tuple[float, str] | None = None
        self._discovery_retry_after: float | None = None
        self._jwks_cache: tuple[float, dict[str, Any]] | None = None
        self._last_forced_jwks_refresh: float | None = None
        self._jwks_retry_after: float | None = None
        self._lock = asyncio.Lock()

    async def _fetch_json(self, url: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self._http_timeout, follow_redirects=False) as client:
            response = await client.get(url, headers={"Accept": "application/json"})
            response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("OIDC endpoint must return a JSON object")
        return payload

    async def _jwks_uri(self) -> str:
        now = time.monotonic()
        cached = self._discovery_cache
        if cached is not None and now < cached[0]:
            return cached[1]
        retry_after = self._discovery_retry_after
        if retry_after is not None and now < retry_after:
            raise ValueError("OIDC discovery is temporarily unavailable")
        async with self._lock:
            now = time.monotonic()
            cached = self._discovery_cache
            if cached is not None and now < cached[0]:
                return cached[1]
            retry_after = self._discovery_retry_after
            if retry_after is not None and now < retry_after:
                raise ValueError("OIDC discovery is temporarily unavailable")
            discovery_url = self._issuer_url.rstrip("/") + "/.well-known/openid-configuration"
            try:
                discovery = await self._fetch_json(discovery_url)
                if discovery.get("issuer") != self._issuer_url:
                    raise ValueError("OIDC discovery issuer does not match the configured issuer")
                jwks_uri = _validated_http_url(discovery.get("jwks_uri"), "jwks_uri")
            except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError):
                self._discovery_retry_after = time.monotonic() + _DISCOVERY_FAILED_RETRY_SECONDS
                raise
            self._discovery_cache = (time.monotonic() + self._jwks_cache_seconds, jwks_uri)
            self._discovery_retry_after = None
            return jwks_uri

    async def _jwks(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        cached = self._jwks_cache
        retry_after = self._jwks_retry_after
        if retry_after is not None and now < retry_after:
            if cached is not None:
                return cached[1]
            raise ValueError("OIDC JWKS is temporarily unavailable")
        jwks_uri = await self._jwks_uri()
        now = time.monotonic()
        cached = self._jwks_cache
        if not force_refresh and cached is not None and now < cached[0]:
            return cached[1]
        async with self._lock:
            now = time.monotonic()
            cached = self._jwks_cache
            if not force_refresh and cached is not None and now < cached[0]:
                return cached[1]
            retry_after = self._jwks_retry_after
            if retry_after is not None and now < retry_after:
                if cached is not None:
                    return cached[1]
                raise ValueError("OIDC JWKS is temporarily unavailable")
            if force_refresh and cached is not None and self._last_forced_jwks_refresh is not None:
                if retry_after is None:
                    retry_after = self._last_forced_jwks_refresh + _JWKS_MIN_REFRESH_INTERVAL_SECONDS
                if now < retry_after:
                    return cached[1]
            if force_refresh:
                self._last_forced_jwks_refresh = now
            try:
                payload = await self._fetch_json(jwks_uri)
                keys = payload.get("keys")
                if not isinstance(keys, list) or not keys or any(not isinstance(key, dict) for key in keys):
                    raise ValueError("OIDC JWKS must contain at least one key")
            except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError):
                self._jwks_retry_after = time.monotonic() + _JWKS_FAILED_REFRESH_RETRY_SECONDS
                raise
            refreshed_at = time.monotonic()
            self._jwks_cache = (refreshed_at + self._jwks_cache_seconds, payload)
            self._jwks_retry_after = None
            return payload

    @staticmethod
    def _signing_key(jwks: dict[str, Any], token: str) -> jwt.PyJWK:
        header = jwt.get_unverified_header(token)
        algorithm = header.get("alg")
        if algorithm not in _ASYMMETRIC_ALGORITHMS:
            raise jwt.InvalidAlgorithmError("unsupported JWT algorithm")
        kid = header.get("kid")
        keys = jwks["keys"]
        if kid is None and len(keys) == 1:
            candidates = keys
        elif isinstance(kid, str) and kid:
            candidates = [key for key in keys if key.get("kid") == kid]
        else:
            raise jwt.InvalidKeyError("JWT key identifier is missing or unknown")
        for key_data in candidates:
            if key_data.get("kty") == "oct" or key_data.get("use") not in (None, "sig"):
                continue
            if key_data.get("alg") not in (None, algorithm):
                continue
            key = jwt.PyJWK.from_dict(key_data)
            if key.algorithm_name not in (None, algorithm):
                continue
            return key
        raise jwt.InvalidKeyError("JWT signing key is unavailable")

    @staticmethod
    def _access_token(token: str, payload: dict[str, Any]) -> Any | None:
        scope_claim = payload.get("scope")
        if scope_claim is None:
            scopes: list[str] = []
        elif isinstance(scope_claim, str):
            scopes = scope_claim.split()
        elif isinstance(scope_claim, list) and all(isinstance(scope, str) for scope in scope_claim):
            scopes = scope_claim
        else:
            return None
        client_id = payload.get("client_id") or payload.get("azp") or payload.get("sub") or "paleoast-oidc"
        if not isinstance(client_id, str) or not client_id:
            return None
        resource = payload.get("resource")
        try:
            from mcp.types import AccessToken
        except ImportError:
            from mcp.server.auth.provider import AccessToken
        return AccessToken(
            token=token,
            client_id=client_id,
            scopes=scopes,
            expires_at=int(payload["exp"]),
            resource=resource if isinstance(resource, str) else None,
        )

    @staticmethod
    def _claim_values(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
        raise ValueError("invalid resource or audience claim")

    def _resource_matches(self, payload: dict[str, Any]) -> bool:
        if self._resource_server_url is None:
            return True
        return self._resource_server_url in self._claim_values(
            payload.get("resource")
        ) or self._resource_server_url in self._claim_values(payload.get("aud"))

    async def verify_token(self, token: str) -> Any | None:
        """Return an AccessToken for a valid JWT, otherwise return None."""

        if not isinstance(token, str) or not token:
            return None
        try:
            algorithm = jwt.get_unverified_header(token).get("alg")
            if algorithm not in _ASYMMETRIC_ALGORITHMS:
                return None
            jwks = await self._jwks()
            try:
                signing_key = self._signing_key(jwks, token)
            except jwt.InvalidKeyError:
                try:
                    signing_key = self._signing_key(await self._jwks(force_refresh=True), token)
                except jwt.InvalidKeyError:
                    return None
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=[algorithm],
                audience=self._audience,
                issuer=self._issuer_url,
                options={
                    "require": ["exp", "iss", "aud"],
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_aud": True,
                    "verify_iss": True,
                },
            )
            if not self._resource_matches(payload):
                return None
            if not self._required_scopes.issubset(set(self._token_scopes(payload))):
                return None
            return self._access_token(token, payload)
        except (httpx.HTTPError, jwt.InvalidTokenError, KeyError, TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _token_scopes(payload: dict[str, Any]) -> list[str]:
        scope_claim = payload.get("scope")
        if scope_claim is None:
            return []
        if isinstance(scope_claim, str):
            return scope_claim.split()
        if isinstance(scope_claim, list) and all(isinstance(scope, str) for scope in scope_claim):
            return scope_claim
        raise ValueError("invalid scope claim")
