"""Generate and verify MCP client configuration for PaleoAST.

The server itself is harness-agnostic: it speaks stdio and Streamable HTTP.
What differs between clients is the config file location, the wrapper key
(mcpServers vs [mcp_servers.*]), and whether the file is project- or
user-scoped.  This module owns those differences so the CLI and the docs do
not drift apart.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from .errors import AgentError
from .jsoncodec import dumps_canonical, loads_strict
from .paths import atomic_write_text

CLIENT_IDS = ("claude-code", "codex", "workbuddy", "minimax-code")
SERVER_NAME = "paleoast"


def _home() -> Path:
    return Path.home()


def config_path(client: str, *, scope: str = "user", project_root: Path | str | None = None) -> Path:
    """Return the config file a client reads for this scope."""

    if client not in CLIENT_IDS:
        raise AgentError("invalid_client", f"Unknown MCP client: {client}")
    if scope not in {"user", "project"}:
        raise AgentError("invalid_scope", "scope must be 'user' or 'project'")
    if client in {"workbuddy", "minimax-code"} and scope == "project":
        raise AgentError("invalid_scope", f"{client} reads only the user-level config")
    base = Path(project_root).resolve() if project_root is not None else Path.cwd()
    if client == "claude-code":
        return base / ".mcp.json" if scope == "project" else _home() / ".claude.json"
    if client == "codex":
        directory = base / ".codex" if scope == "project" else _home() / ".codex"
        return directory / "config.toml"
    if client == "workbuddy":
        # WorkBuddy Code IDE reads only the user-level file.
        return _home() / ".codebuddy" / "mcp.json"
    return _home() / ".minimax" / "mcp.json"


def resolve_mcp_command(explicit: str | None = None) -> list[str]:
    """Resolve the command that starts the MCP server."""

    if explicit:
        return [explicit]
    found = shutil.which("paleoast-agent-mcp")
    if found:
        return [found]
    suffix = ".exe" if os.name == "nt" else ""
    sibling = Path(sys.executable).with_name(f"paleoast-agent-mcp{suffix}")
    if sibling.is_file():
        return [str(sibling)]
    return [sys.executable, "-m", "paleoast_agent.mcp"]


def server_entry(project_root: Path | str, command: list[str] | None = None) -> dict[str, Any]:
    resolved = Path(project_root).resolve()
    argv = list(command or resolve_mcp_command())
    return {
        "type": "stdio",
        "command": argv[0],
        "args": [*argv[1:], "--project", str(resolved)],
    }


def _toml_string(value: str) -> str:
    # JSON string escaping is valid TOML basic-string escaping for the paths
    # and commands this generator emits.
    return json.dumps(value, ensure_ascii=False)


def _toml_block(entry: dict[str, Any]) -> str:
    args = ", ".join(_toml_string(str(item)) for item in entry["args"])
    return f"[mcp_servers.{SERVER_NAME}]\ncommand = {_toml_string(str(entry['command']))}\nargs = [{args}]\n"


def _upsert_toml(text: str, block: str) -> str:
    kept: list[str] = []
    skipping = False
    for line in text.splitlines():
        stripped = line.strip()
        header = stripped.split("#", 1)[0].strip()
        if header.startswith("["):
            prefix = f"[mcp_servers.{SERVER_NAME}"
            skipping = header == f"{prefix}]" or header.startswith(f"{prefix}.")
            if skipping:
                continue
        if not skipping:
            kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    kept.append("")
    kept.extend(block.rstrip("\n").splitlines())
    return "\n".join(kept) + "\n"


def render_config(
    client: str,
    project_root: Path | str,
    *,
    command: list[str] | None = None,
    existing: str = "",
) -> str:
    entry = server_entry(project_root, command)
    if client == "codex":
        return _upsert_toml(existing, _toml_block(entry))
    if client not in CLIENT_IDS:
        raise AgentError("invalid_client", f"Unknown MCP client: {client}")
    if existing.strip():
        try:
            data = loads_strict(existing)
        except AgentError as exc:
            raise AgentError("invalid_config", f"Existing config is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise AgentError("invalid_config", "Existing config must be a JSON object")
    else:
        data = {}
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise AgentError("invalid_config", "Existing config has a non-object mcpServers value")
    servers[SERVER_NAME] = entry
    return dumps_canonical(data) + "\n"


def install(
    client: str,
    project_root: Path | str,
    *,
    scope: str = "user",
    command: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if not (root / "project.json").is_file():
        raise AgentError("invalid_project", f"Not a PaleoAST project: {root}")
    path = config_path(client, scope=scope, project_root=root)
    try:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
    except (OSError, UnicodeError) as exc:
        raise AgentError("invalid_config", f"Cannot read {path}: {exc}") from exc
    text = render_config(client, root, command=command, existing=existing)
    if dry_run:
        return {"client": client, "path": str(path), "written": False, "entry": server_entry(root, command)}
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        backup.write_text(existing, encoding="utf-8")
    atomic_write_text(path, text)
    return {"client": client, "path": str(path), "written": True, "entry": server_entry(root, command)}


def print_config(client: str, project_root: Path | str, *, command: list[str] | None = None) -> str:
    # Print only the generated entry, never the user's existing config.
    entry = server_entry(project_root, command)
    if client == "codex":
        return _toml_block(entry)
    if client not in CLIENT_IDS:
        raise AgentError("invalid_client", f"Unknown MCP client: {client}")
    return dumps_canonical({"mcpServers": {SERVER_NAME: entry}}) + "\n"


def _check(name: str, ok: bool, detail: str, *, critical: bool = True) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail, "critical": critical}


def _config_has_entry(client: str, path: Path) -> bool:
    if not path.is_file():
        return False
    if client == "codex":
        return f"[mcp_servers.{SERVER_NAME}]" in path.read_text(encoding="utf-8", errors="replace")
    try:
        data = loads_strict(path.read_text(encoding="utf-8"))
    except AgentError:
        return False
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    return isinstance(servers, dict) and SERVER_NAME in servers


def doctor(project_root: Path | str | None = None, *, clients: tuple[str, ...] = CLIENT_IDS) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append(_check("python", sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}"))
    try:
        from importlib.metadata import version

        paleoast_version = version("paleoast")
    except Exception:
        paleoast_version = "unknown"
    checks.append(_check("paleoast", paleoast_version != "unknown", f"paleoast {paleoast_version}"))
    try:
        importlib.import_module("mcp")
        mcp_ok = True
        mcp_detail = "mcp package importable"
    except Exception as exc:
        mcp_ok = False
        mcp_detail = f"mcp package cannot be imported: {type(exc).__name__}"
    checks.append(_check("mcp-sdk", mcp_ok, mcp_detail))
    command = resolve_mcp_command()

    def command_available(argv: list[str]) -> bool:
        if len(argv) >= 3 and argv[1] == "-m":
            return importlib.util.find_spec(argv[2]) is not None
        return Path(argv[0]).is_file() or shutil.which(argv[0]) is not None

    checks.append(_check("mcp-command", command_available(command), " ".join(command)))
    if project_root is not None:
        root = Path(project_root).resolve()
        checks.append(
            _check(
                "project",
                (root / "project.json").is_file(),
                str(root) if (root / "project.json").is_file() else f"not a PaleoAST project: {root}",
            )
        )
    for client in clients:
        candidates = [config_path(client, scope="user", project_root=project_root)]
        if project_root is not None and client in {"claude-code", "codex"}:
            candidates.append(config_path(client, scope="project", project_root=project_root))
        found = next((path for path in candidates if _config_has_entry(client, path)), None)
        ok = found is not None
        detail = str(found) if found else "not configured: " + "; ".join(str(path) for path in candidates)
        checks.append(_check(f"client:{client}", ok, detail, critical=False))
    healthy = all(item["ok"] for item in checks if item["critical"])
    return {"healthy": healthy, "checks": checks}
