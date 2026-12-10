from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp.server.auth.provider import AccessToken

from paleoast_agent import auth

ISSUER = "https://issuer.example"
AUDIENCE = "paleoast-agent"


@pytest.fixture(scope="module")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _jwk(private_key: rsa.RSAPrivateKey, kid: str) -> dict[str, Any]:
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    jwk.update({"kid": kid, "alg": "RS256", "use": "sig"})
    return jwk


def _payload(**overrides: Any) -> dict[str, Any]:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": now + 300,
        "nbf": now - 1,
        "iat": now,
        "sub": "user-123",
        "client_id": "client-123",
        "scope": "read write",
    }
    payload.update(overrides)
    return payload


def _token(private_key: rsa.RSAPrivateKey, payload: dict[str, Any], *, kid: str = "key-1") -> str:
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


def _install_oidc_http(
    monkeypatch: pytest.MonkeyPatch,
    jwks: dict[str, Any] | Callable[[], Any],
    *,
    discovery: dict[str, Any] | Callable[[], Any] | None = None,
) -> list[str]:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.path == "/.well-known/openid-configuration":
            payload = discovery() if callable(discovery) else discovery
            if isinstance(payload, httpx.Response):
                return payload
            payload = payload or {"issuer": ISSUER, "jwks_uri": ISSUER + "/jwks"}
            return httpx.Response(200, json=payload)
        if request.url.path == "/jwks":
            payload = jwks() if callable(jwks) else jwks
            if isinstance(payload, httpx.Response):
                return payload
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    real_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(auth.httpx, "AsyncClient", client_factory)
    return requests


def _verifier(monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey, **kwargs: Any) -> auth.OIDCTokenVerifier:
    _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    return auth.OIDCTokenVerifier(ISSUER, AUDIENCE, **kwargs)


def test_oidc_verifier_accepts_valid_token_and_returns_access_token(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    requests = _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, required_scopes=("read",))
    payload = _payload()

    access_token = asyncio.run(verifier.verify_token(_token(signing_key, payload)))

    assert isinstance(access_token, AccessToken)
    assert access_token.client_id == "client-123"
    assert access_token.scopes == ["read", "write"]
    assert access_token.expires_at == payload["exp"]
    assert requests == [ISSUER + "/.well-known/openid-configuration", ISSUER + "/jwks"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://other-issuer.example"},
        {"aud": "other-audience"},
        pytest.param({"exp": lambda now: now - 10}, id="expired"),
        pytest.param({"nbf": lambda now: now + 300}, id="not-yet-valid"),
        {"scope": "read"},
    ],
)
def test_oidc_verifier_rejects_invalid_claims(
    monkeypatch: pytest.MonkeyPatch,
    signing_key: rsa.RSAPrivateKey,
    overrides: dict[str, Any],
) -> None:
    verifier = _verifier(monkeypatch, signing_key, required_scopes=("read", "write"))
    now = int(time.time())
    resolved_overrides = {name: value(now) if callable(value) else value for name, value in overrides.items()}

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload(**resolved_overrides)))) is None


@pytest.mark.parametrize("claim", ["exp", "iss", "aud"])
def test_oidc_verifier_requires_security_claims(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey, claim: str
) -> None:
    payload = _payload()
    del payload[claim]
    verifier = _verifier(monkeypatch, signing_key)

    assert asyncio.run(verifier.verify_token(_token(signing_key, payload))) is None


def test_oidc_verifier_rejects_wrong_signature_and_algorithm(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    verifier = _verifier(monkeypatch, signing_key)
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    assert asyncio.run(verifier.verify_token(_token(other_key, _payload()))) is None
    hs_token = jwt.encode(
        _payload(), "not-an-rsa-secret-with-at-least-32-bytes", algorithm="HS256", headers={"kid": "key-1"}
    )
    assert asyncio.run(verifier.verify_token(hs_token)) is None


def test_oidc_verifier_rejects_discovery_issuer_mismatch(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    _install_oidc_http(
        monkeypatch,
        {"keys": [_jwk(signing_key, "key-1")]},
        discovery={"issuer": "https://other-issuer.example", "jwks_uri": ISSUER + "/jwks"},
    )
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is None


def test_oidc_verifier_caches_jwks_and_refreshes_for_unknown_kid(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    second_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    current = {"keys": [_jwk(signing_key, "key-1")]}
    clock = [0.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    requests = _install_oidc_http(monkeypatch, lambda: current)
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, jwks_cache_seconds=300)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is not None
    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is not None
    assert len([url for url in requests if url.endswith("/jwks")]) == 1

    clock[0] = 31.0
    current = {"keys": [_jwk(second_key, "key-2")]}
    assert asyncio.run(verifier.verify_token(_token(second_key, _payload(), kid="key-2"))) is not None
    assert len([url for url in requests if url.endswith("/jwks")]) == 2
    assert len([url for url in requests if url.endswith("/.well-known/openid-configuration")]) == 1


def test_oidc_verifier_returns_none_when_refresh_still_lacks_kid(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    requests = _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload(), kid="missing"))) is None
    assert len([url for url in requests if url.endswith("/jwks")]) == 2


def test_oidc_verifier_throttles_forced_jwks_refreshes(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    clock = [0.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    requests = _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)
    token = _token(signing_key, _payload(), kid="missing")

    for _ in range(3):
        assert asyncio.run(verifier.verify_token(token)) is None
    assert len([url for url in requests if url.endswith("/jwks")]) == 2

    clock[0] = 31.0
    assert asyncio.run(verifier.verify_token(token)) is None
    assert len([url for url in requests if url.endswith("/jwks")]) == 3


@pytest.mark.parametrize("failure", ["timeout", "http", "json"])
def test_oidc_verifier_negative_caches_failed_refreshes_and_recovers(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey, failure: str
) -> None:
    clock = [0.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    second_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_calls = 0
    failing = True

    def jwks_response() -> dict[str, Any] | httpx.Response:
        nonlocal jwks_calls
        jwks_calls += 1
        if jwks_calls == 1:
            return {"keys": [_jwk(signing_key, "key-1")]}
        if not failing:
            return {"keys": [_jwk(second_key, "key-2")]}
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        if failure == "http":
            return httpx.Response(503)
        return httpx.Response(200, text="not-json")

    _install_oidc_http(monkeypatch, jwks_response)
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is not None
    missing = _token(signing_key, _payload(), kid="missing")
    for _ in range(5):
        assert asyncio.run(verifier.verify_token(missing)) is None
    assert jwks_calls == 2

    failing = False
    clock[0] = 6.0
    assert asyncio.run(verifier.verify_token(_token(second_key, _payload(), kid="key-2"))) is not None
    assert jwks_calls == 3


def test_oidc_verifier_negative_caches_cold_jwks_failures(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    clock = [0.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    jwks_calls = 0
    failing = True

    def jwks_response() -> dict[str, Any] | httpx.Response:
        nonlocal jwks_calls
        jwks_calls += 1
        if failing:
            return httpx.Response(503)
        return {"keys": [_jwk(signing_key, "key-1")]}

    requests = _install_oidc_http(monkeypatch, jwks_response)
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)
    token = _token(signing_key, _payload())

    for _ in range(3):
        assert asyncio.run(verifier.verify_token(token)) is None
    assert jwks_calls == 1
    assert len([url for url in requests if url.endswith("/.well-known/openid-configuration")]) == 1

    failing = False
    clock[0] = 6.0
    assert asyncio.run(verifier.verify_token(token)) is not None
    assert jwks_calls == 2


@pytest.mark.parametrize(
    "resource",
    ["http://paleoast.example/mcp", "http://192.0.2.10:8765/mcp", "http://[2001:db8::1]:8765/mcp"],
)
def test_oidc_verifier_allows_http_resource_identifiers(resource: str) -> None:
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, resource_server_url=resource)

    assert verifier._resource_server_url == resource


@pytest.mark.parametrize(
    "resource",
    [
        "not-a-url",
        "ftp://paleoast.example/mcp",
        "http://user:password@paleoast.example/mcp",
        "http://paleoast.example/mcp?query=1",
        "http://paleoast.example/mcp#fragment",
        "http://paleoast.example:invalid/mcp",
    ],
)
def test_oidc_verifier_rejects_invalid_resource_identifiers(resource: str) -> None:
    with pytest.raises(ValueError, match="resource_server_url"):
        auth.OIDCTokenVerifier(ISSUER, AUDIENCE, resource_server_url=resource)


def test_oidc_verifier_binds_tokens_to_resource_server_url(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    resource_a = "https://resource-a.example/mcp"
    resource_b = "https://resource-b.example/mcp"
    verifier_a = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, resource_server_url=resource_a)
    verifier_b = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, resource_server_url=resource_b)
    token_a = _token(signing_key, _payload(resource=resource_a))

    assert asyncio.run(verifier_a.verify_token(token_a)) is not None
    assert asyncio.run(verifier_b.verify_token(token_a)) is None


@pytest.mark.parametrize("resource", [None, []])
def test_oidc_verifier_rejects_missing_resource_when_bound(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey, resource: Any
) -> None:
    _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]})
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, resource_server_url="https://resource-a.example/mcp")

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload(resource=resource)))) is None


def test_oidc_verifier_negative_caches_discovery_failures_and_recovers(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    clock = [0.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    discovery_calls = [0]

    def discovery() -> Any:
        discovery_calls[0] += 1
        if discovery_calls[0] == 1:
            return httpx.Response(503)
        return {"issuer": ISSUER, "jwks_uri": ISSUER + "/jwks"}

    _install_oidc_http(monkeypatch, {"keys": [_jwk(signing_key, "key-1")]}, discovery=discovery)
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)
    token = _token(signing_key, _payload())

    assert asyncio.run(verifier.verify_token(token)) is None
    assert asyncio.run(verifier.verify_token(token)) is None
    assert discovery_calls[0] == 1

    clock[0] = 6.0
    assert asyncio.run(verifier.verify_token(token)) is not None
    assert discovery_calls[0] == 2


@pytest.mark.parametrize("exp", [float("nan"), float("inf"), float("-inf")])
def test_oidc_verifier_rejects_non_finite_expiry(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey, exp: float
) -> None:
    verifier = _verifier(monkeypatch, signing_key)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload(exp=exp)))) is None


def test_oidc_verifier_never_logs_tokens(
    monkeypatch: pytest.MonkeyPatch,
    signing_key: rsa.RSAPrivateKey,
    caplog: pytest.LogCaptureFixture,
) -> None:
    verifier = _verifier(monkeypatch, signing_key)
    caplog.set_level(logging.DEBUG)
    secret_token = "secret-token-that-must-not-be-logged"

    assert asyncio.run(verifier.verify_token(secret_token)) is None
    assert secret_token not in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"issuer_url": "not-a-url", "audience": AUDIENCE},
        {"issuer_url": "http://issuer.example", "audience": AUDIENCE},
        {"issuer_url": "http://192.0.2.10", "audience": AUDIENCE},
        {"issuer_url": ISSUER, "audience": ""},
        {"issuer_url": ISSUER, "audience": AUDIENCE, "jwks_cache_seconds": -1},
        {"issuer_url": ISSUER, "audience": AUDIENCE, "http_timeout": 0},
    ],
)
def test_oidc_verifier_rejects_invalid_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        auth.OIDCTokenVerifier(**kwargs)


@pytest.mark.parametrize("issuer", ["http://localhost:8080", "http://127.0.0.1:8080", "http://[::1]:8080"])
def test_oidc_verifier_allows_http_only_for_loopback_issuers(issuer: str) -> None:
    verifier = auth.OIDCTokenVerifier(issuer, AUDIENCE)

    assert verifier._issuer_url == issuer


def test_oidc_verifier_rejects_insecure_non_loopback_jwks_uri(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    requests = _install_oidc_http(
        monkeypatch,
        {"keys": [_jwk(signing_key, "key-1")]},
        discovery={"issuer": ISSUER, "jwks_uri": "http://jwks.example/jwks"},
    )
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is None
    assert requests == [ISSUER + "/.well-known/openid-configuration"]


def test_oidc_verifier_allows_loopback_http_jwks_uri(
    monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey
) -> None:
    _install_oidc_http(
        monkeypatch,
        {"keys": [_jwk(signing_key, "key-1")]},
        discovery={"issuer": ISSUER, "jwks_uri": "http://127.0.0.1:8080/jwks"},
    )
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is not None


def test_oidc_verifier_never_logs_jwks_content(
    monkeypatch: pytest.MonkeyPatch,
    signing_key: rsa.RSAPrivateKey,
    caplog: pytest.LogCaptureFixture,
) -> None:
    marker = "jwks-content-that-must-not-be-logged"
    key = _jwk(signing_key, "key-1")
    key["x5c"] = [marker]
    _install_oidc_http(monkeypatch, {"keys": [key]})
    verifier = auth.OIDCTokenVerifier(ISSUER, AUDIENCE, required_scopes=("admin",))
    caplog.set_level(logging.DEBUG)

    assert asyncio.run(verifier.verify_token(_token(signing_key, _payload()))) is None
    assert marker not in caplog.text


def test_enforce_scopes_allows_matching_sync_and_async_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    token = type("Token", (), {"scopes": ["read"]})()
    monkeypatch.setattr(auth, "_current_access_token", lambda: token)

    @auth.enforce_scopes(("read",))
    def sync_tool(value: int) -> int:
        return value + 1

    @auth.enforce_scopes(("read",))
    async def async_tool() -> str:
        return "ok"

    assert sync_tool(1) == 2
    assert asyncio.run(async_tool()) == "ok"


def test_enforce_scopes_denies_missing_scope_without_exposing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    token = type("Token", (), {"scopes": ["read"], "token": "top-secret"})()
    monkeypatch.setattr(auth, "_current_access_token", lambda: token)

    @auth.enforce_scopes(("write",))
    def protected_tool() -> str:
        return "should not run"

    with pytest.raises(PermissionError, match="insufficient_scope") as exc_info:
        protected_tool()

    assert "top-secret" not in str(exc_info.value)


def test_enforce_scopes_denies_unauthenticated_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "_current_access_token", lambda: None)

    @auth.enforce_scopes(("read",))
    def protected_tool() -> str:
        return "should not run"

    with pytest.raises(PermissionError, match="insufficient_scope"):
        protected_tool()


def test_enforce_scopes_with_no_requirements_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "_current_access_token", lambda: None)

    @auth.enforce_scopes(())
    def public_tool() -> str:
        return "ok"

    assert public_tool() == "ok"
