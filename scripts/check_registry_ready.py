"""Check whether ``server.json`` is ready to publish to the MCP registry.

This is a local, read-only preflight: it never contacts the registry and never
publishes anything. Run it before ``mcp-publisher publish`` so a placeholder
URL, a version drift, or a leaked secret fails fast.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PLACEHOLDER_HOSTS = ("example.com", "example.org", "example.net", "localhost", "127.0.0.1", "0.0.0.0")
SECRET_PATTERNS = (
    "-----begin",
    "password",
    "passwd",
    "secret",
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "bearer ",
    "private_key",
)
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?/[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _load_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, f"missing file: {path}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"invalid JSON: {exc}"


def _load_version(path: Path) -> tuple[str | None, str | None]:
    if not path.is_file():
        return None, f"missing file: {path}"
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return None, f"invalid TOML: {exc}"
    version = payload.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        return None, "pyproject.toml has no [project].version"
    return version, None


def _is_placeholder(host: str) -> bool:
    host = host.lower()
    return any(host == item or host.endswith("." + item) for item in PLACEHOLDER_HOSTS)


def check_registry_ready(server_json: Path, pyproject: Path) -> dict[str, Any]:
    """Return ``{"ready": bool, "checks": [...]}`` for a registry preflight."""

    server_json = Path(server_json)
    pyproject = Path(pyproject)
    checks: list[dict[str, Any]] = []

    server, server_error = _load_json(server_json)
    checks.append(_check("valid_json", server is not None, server_error or f"{server_json} parsed"))
    document = server if isinstance(server, dict) else {}

    name = document.get("name")
    name_ok = isinstance(name, str) and bool(_NAME_RE.match(name)) and "." in name.split("/", 1)[0]
    checks.append(_check("name_reverse_dns", name_ok, f"name={name!r}"))

    version, version_error = _load_version(pyproject)
    version_ok = version is not None and document.get("version") == version
    if version is None:
        detail = version_error or "pyproject version unavailable"
    elif version_ok:
        detail = f"version={version} matches pyproject"
    else:
        detail = f"server.json version={document.get('version')!r} != pyproject version={version!r}"
    checks.append(_check("version_matches_pyproject", version_ok, detail))

    remotes = document.get("remotes")
    remote = None
    if isinstance(remotes, list):
        remote = next(
            (item for item in remotes if isinstance(item, dict) and item.get("type") == "streamable-http"),
            None,
        )
    checks.append(
        _check(
            "remotes_streamable_http", remote is not None, "no streamable-http remote" if remote is None else "found"
        )
    )

    url = remote.get("url") if isinstance(remote, dict) else None
    parsed = None
    if isinstance(url, str):
        try:
            parsed = urlparse(url)
        except ValueError:
            parsed = None
    host = (parsed.hostname or "") if parsed is not None else ""
    checks.append(_check("url_https", parsed is not None and parsed.scheme == "https", f"url={url!r}"))
    checks.append(_check("url_not_placeholder", bool(host) and not _is_placeholder(host), f"host={host!r}"))

    try:
        raw = server_json.read_text(encoding="utf-8").lower()
    except OSError:
        raw = ""
    leaked = [pattern for pattern in SECRET_PATTERNS if pattern in raw]
    checks.append(_check("no_secrets", not leaked, "clean" if not leaked else "suspicious: " + ", ".join(leaked)))

    return {"ready": all(item["ok"] for item in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check registry readiness of server.json.")
    parser.add_argument("--server-json", type=Path, default=Path("server.json"))
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    args = parser.parse_args(argv)
    report = check_registry_ready(args.server_json, args.pyproject)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
