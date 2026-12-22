"""Generate and verify MCP client configuration for PaleoAST.

The server itself is harness-agnostic: it speaks stdio and Streamable HTTP.
What differs between clients is the config file location, the wrapper key
(mcpServers vs [mcp_servers.*]), and whether the file is project- or
user-scoped.  This module owns those differences so the CLI and the docs do
not drift apart.
"""

from __future__ import annotations

import asyncio
import importlib.util
import ipaddress
import json
import os
import platform
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any, TypedDict

from .bridge_client import BridgeClient
from .errors import AgentError
from .jsoncodec import dumps_canonical, loads_strict
from .paths import atomic_write_text

CLIENT_IDS = (
    "claude-code",
    "codex",
    "workbuddy",
    "minimax-code",
    "cursor",
    "vscode",
    "claude-desktop",
)
DEFAULT_CLIENTS = ("claude-code", "codex", "workbuddy", "minimax-code")
PROJECT_SCOPE_CLIENTS = ("claude-code", "codex", "cursor", "vscode")
# WorkBuddy Code IDE has shipped under two directory names.  The newer
# ``.codebuddy`` wins, but an existing ``.workbuddy`` install must keep
# working, so detection looks at both.
WORKBUDDY_CONFIG_DIRS = (".codebuddy", ".workbuddy")
SERVER_NAME = "paleoast"


def _servers_key(client: str) -> str:
    # VS Code uses "servers"; the other JSON clients use "mcpServers".
    return "servers" if client == "vscode" else "mcpServers"


def _home() -> Path:
    return Path.home()


def _appdata() -> Path | None:
    """Return the Windows %APPDATA% directory when it is set."""

    value = os.environ.get("APPDATA")
    return Path(value) if value else None


def _vscode_user_config_dir() -> Path:
    """Return the platform-specific VS Code user config directory."""

    system = platform.system()
    if system == "Windows":
        base = _appdata() or (_home() / "AppData" / "Roaming")
        return base / "Code" / "User"
    if system == "Darwin":
        return _home() / "Library" / "Application Support" / "Code" / "User"
    return _home() / ".config" / "Code" / "User"


def _claude_desktop_user_config_dir() -> Path:
    """Return the platform-specific Claude Desktop user config directory."""

    system = platform.system()
    if system == "Windows":
        base = _appdata() or (_home() / "AppData" / "Roaming")
        return base / "Claude"
    if system == "Darwin":
        return _home() / "Library" / "Application Support" / "Claude"
    return _home() / ".config" / "Claude"


def workbuddy_config_candidates() -> list[Path]:
    """Return every user-level file a WorkBuddy build may read, best first."""

    home = _home()
    return [home / name / "mcp.json" for name in WORKBUDDY_CONFIG_DIRS]


def _detected_clients() -> set[str]:
    """Probe the machine for the MCP clients that appear to be installed."""

    home = _home()
    found: set[str] = set()
    if shutil.which("claude") or (home / ".claude.json").exists():
        found.add("claude-code")
    if shutil.which("codex") or (home / ".codex" / "config.toml").exists():
        found.add("codex")
    if any((home / name).exists() for name in WORKBUDDY_CONFIG_DIRS):
        found.add("workbuddy")
    if (home / ".minimax").exists():
        found.add("minimax-code")
    if shutil.which("cursor") or (home / ".cursor").exists():
        found.add("cursor")
    if shutil.which("code") or (home / ".vscode").exists() or _vscode_user_config_dir().exists():
        found.add("vscode")
    if _claude_desktop_user_config_dir().exists():
        found.add("claude-desktop")
    return found


def detect_clients() -> list[str]:
    """Return the sorted list of MCP clients detected on this machine."""

    return sorted(client for client in CLIENT_IDS if client in _detected_clients())


def config_path(
    client: str,
    *,
    scope: str = "user",
    project_root: Path | str | None = None,
    override: Path | str | None = None,
) -> Path:
    """Return the config file a client reads for this scope.

    ``override`` wins over every rule below; ``--config-path`` uses it to point
    setup and doctor at a file the detection cannot guess.
    """

    if client not in CLIENT_IDS:
        raise AgentError("invalid_client", f"Unknown MCP client: {client}")
    if scope not in {"user", "project"}:
        raise AgentError("invalid_scope", "scope must be 'user' or 'project'")
    if client in {"workbuddy", "minimax-code", "claude-desktop"} and scope == "project":
        raise AgentError("invalid_scope", f"{client} reads only the user-level config")
    if override is not None:
        return Path(override)
    base = Path(project_root).resolve() if project_root is not None else Path.cwd()
    if client == "claude-code":
        return base / ".mcp.json" if scope == "project" else _home() / ".claude.json"
    if client == "codex":
        directory = base / ".codex" if scope == "project" else _home() / ".codex"
        return directory / "config.toml"
    if client == "workbuddy":
        codebuddy, workbuddy = workbuddy_config_candidates()
        if not codebuddy.exists() and workbuddy.exists():
            return workbuddy
        return codebuddy
    if client == "minimax-code":
        return _home() / ".minimax" / "mcp.json"
    if client == "cursor":
        return base / ".cursor" / "mcp.json" if scope == "project" else _home() / ".cursor" / "mcp.json"
    if client == "vscode":
        return base / ".vscode" / "mcp.json" if scope == "project" else _vscode_user_config_dir() / "mcp.json"
    return _claude_desktop_user_config_dir() / "claude_desktop_config.json"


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
    key = _servers_key(client)
    servers = data.setdefault(key, {})
    if not isinstance(servers, dict):
        raise AgentError("invalid_config", f"Existing config has a non-object {key} value")
    servers[SERVER_NAME] = entry
    return dumps_canonical(data) + "\n"


def install(
    client: str,
    project_root: Path | str,
    *,
    scope: str = "user",
    command: list[str] | None = None,
    dry_run: bool = False,
    config_path_override: Path | str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if not (root / "project.json").is_file():
        raise AgentError("invalid_project", f"Not a PaleoAST project: {root}")
    path = config_path(client, scope=scope, project_root=root, override=config_path_override)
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
    return dumps_canonical({_servers_key(client): {SERVER_NAME: entry}}) + "\n"


def _check(
    name: str,
    ok: bool,
    detail: str,
    *,
    critical: bool = True,
    readiness: bool = False,
) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "detail": detail,
        "critical": critical,
        "readiness": readiness,
    }


def _config_has_entry(client: str, path: Path) -> bool:
    if not path.is_file():
        return False
    if client == "codex":
        return f"[mcp_servers.{SERVER_NAME}]" in path.read_text(encoding="utf-8", errors="replace")
    try:
        data = loads_strict(path.read_text(encoding="utf-8"))
    except AgentError:
        return False
    servers = data.get(_servers_key(client)) if isinstance(data, dict) else None
    return isinstance(servers, dict) and SERVER_NAME in servers


def _command_available(argv: list[str]) -> bool:
    """True when argv names an executable or an importable module."""

    try:
        executable = Path(str(argv[0])).is_file() or shutil.which(str(argv[0])) is not None
        if len(argv) >= 3 and argv[1] == "-m":
            return executable and importlib.util.find_spec(str(argv[2])) is not None
        return executable
    except (ImportError, ModuleNotFoundError, OSError, ValueError):
        return False


class VerifyResult(TypedDict):
    """The envelope every verify helper returns, success or failure."""

    client: str
    verified: bool
    tools: list[str]
    server_version: str | None
    error: dict[str, str] | None


def _verify_error(client: str, code: str, message: str) -> VerifyResult:
    """Build the failure envelope shared by every verify helper."""

    return {
        "client": client,
        "verified": False,
        "tools": [],
        "server_version": None,
        "error": {"code": code, "message": message},
    }


async def _handshake(argv: list[str], timeout_s: float, client: str) -> VerifyResult:
    """Run initialize, list_tools and project_inspect over a stdio server."""

    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    parameters = StdioServerParameters(command=argv[0], args=argv[1:])

    async def _run() -> VerifyResult:
        # Parenthesized context managers keep both ends of the stdio pipe open
        # for the whole handshake; they close in reverse order on exit.
        async with (
            stdio_client(parameters) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            initialized = await session.initialize()
            listed = await session.list_tools()
            names = [tool.name for tool in listed.tools]
            server_info = getattr(initialized, "serverInfo", None)
            server_version = getattr(server_info, "version", None) if server_info is not None else None
            if "project_inspect" in names:
                await session.call_tool("project_inspect", {})
            return {
                "client": client,
                "verified": True,
                "tools": names,
                "server_version": server_version,
                "error": None,
            }

    return await asyncio.wait_for(_run(), timeout=timeout_s)


def verify_client(
    client: str,
    project_root: Path | str,
    *,
    command: list[str] | None = None,
    timeout_s: float = 30.0,
) -> VerifyResult:
    """Start the MCP server and prove it can initialize and list tools."""

    if client not in CLIENT_IDS:
        raise AgentError("invalid_client", f"Unknown MCP client: {client}")
    root = Path(project_root).resolve()
    if not (root / "project.json").is_file():
        return _verify_error(client, "invalid_project", f"Not a PaleoAST project: {root}")
    argv = list(command or resolve_mcp_command())
    # A command read back from a client config already carries --project; do
    # not append a second one when the caller supplied it.
    if "--project" not in argv:
        argv = [*argv, "--project", str(root)]
    if not _command_available(argv):
        return _verify_error(
            client,
            "verify_command_not_found",
            f"MCP server command is not available: {' '.join(argv)}",
        )
    try:
        return asyncio.run(_handshake(argv, timeout_s, client))
    except TimeoutError:
        return _verify_error(
            client,
            "verify_timeout",
            f"MCP handshake did not finish within {timeout_s} seconds",
        )
    except AgentError as exc:
        return _verify_error(client, exc.code, exc.message)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "mcp" or missing.startswith("mcp."):
            return _verify_error(
                client,
                "mcp_not_installed",
                f"MCP support is not installed (missing module: {missing})",
            )
        return _verify_error(client, "verify_failed", f"ModuleNotFoundError: {missing or type(exc).__name__}")
    except Exception as exc:
        return _verify_error(client, "verify_failed", f"{type(exc).__name__}: {exc}")


def _client_entry(client: str, path: Path) -> tuple[str, list[str]] | None:
    """Read the paleoast server entry from a client config file."""

    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if client == "codex":
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return None
        servers = data.get("mcp_servers")
    else:
        try:
            data = loads_strict(text)
        except AgentError:
            return None
        servers = data.get(_servers_key(client)) if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        return None
    entry = servers.get(SERVER_NAME)
    if not isinstance(entry, dict):
        return None
    raw_command = entry.get("command")
    raw_args = entry.get("args", [])
    if not isinstance(raw_command, str) or not raw_command:
        return None
    if not isinstance(raw_args, list) or not all(isinstance(item, str) for item in raw_args):
        return None
    return raw_command, list(raw_args)


def verify_client_config(
    client: str,
    project_root: Path | str,
    *,
    scope: str = "user",
) -> VerifyResult:
    """Verify the client's own config entry end to end."""

    root = Path(project_root).resolve()
    path = config_path(client, scope=scope, project_root=root)
    entry = _client_entry(client, path)
    if entry is None:
        return _verify_error(
            client,
            "client_entry_missing",
            f"No {SERVER_NAME} entry in {client} config: {path}",
        )
    command, args = entry
    return verify_client(client, root, command=[command, *args])


def _loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _bridge_check(root: Path, verify: bool) -> dict[str, Any]:
    """Report whether the GUI Bridge is bound to this project.

    Every result is marked ``readiness=True``: it describes whether a running
    GUI is bound to the project, not whether the on-disk configuration is
    valid, so ``doctor --strict`` ignores it.
    """

    bridge_path = root / "agent-bridge.json"
    if not bridge_path.is_file():
        return _check(
            "bridge",
            False,
            f"GUI Bridge is not bound: {bridge_path} is missing",
            critical=False,
            readiness=True,
        )
    try:
        config = loads_strict(bridge_path.read_text(encoding="utf-8"))
    except (AgentError, OSError, UnicodeError):
        config = None
    if not isinstance(config, dict):
        return _check(
            "bridge",
            False,
            "not bound: GUI Bridge connection file is not a JSON object",
            critical=False,
            readiness=True,
        )
    host = config.get("host")
    if not isinstance(host, str) or not _loopback(host):
        return _check(
            "bridge",
            False,
            "not bound: GUI Bridge host is not a loopback address",
            critical=False,
            readiness=True,
        )
    token = config.get("token")
    if not isinstance(token, str) or not token.strip():
        return _check("bridge", False, "GUI Bridge token is empty", critical=False, readiness=True)
    configured = config.get("project_root")
    try:
        resolved = Path(str(configured)).resolve() if isinstance(configured, str) and configured else None
    except (OSError, RuntimeError, ValueError):
        resolved = None
    if resolved != root:
        return _check(
            "bridge",
            False,
            f"not bound: GUI Bridge project_root does not match {root}",
            critical=False,
            readiness=True,
        )
    if verify:
        try:
            BridgeClient(root).request("project_inspect", {})
        except AgentError as exc:
            return _check("bridge", False, f"{exc.code}: {exc.message}", critical=False, readiness=True)
        except Exception as exc:
            return _check(
                "bridge",
                False,
                f"bridge_unavailable: {type(exc).__name__}: {exc}",
                critical=False,
                readiness=True,
            )
    port = config.get("port")
    return _check("bridge", True, f"GUI Bridge bound at {host}:{port}", critical=False, readiness=True)


def _client_candidates(client: str, project_root: Path | str | None) -> list[Path]:
    if client == "workbuddy":
        # Both directories a WorkBuddy build may read; the detected one is
        # returned first by ``config_path``.
        return workbuddy_config_candidates()
    candidates = [config_path(client, scope="user", project_root=project_root)]
    if project_root is not None and client in {"claude-code", "codex", "cursor", "vscode"}:
        candidates.append(config_path(client, scope="project", project_root=project_root))
    return candidates


def _client_check(
    client: str,
    project_root: Path | str | None,
    config_path_override: Path | str | None,
) -> dict[str, Any]:
    candidates = (
        [Path(config_path_override)] if config_path_override is not None else _client_candidates(client, project_root)
    )
    found = next((path for path in candidates if _config_has_entry(client, path)), None)
    if found is None:
        detail = "not configured: " + "; ".join(str(path) for path in candidates)
        return _check(f"client:{client}", False, detail, critical=False)
    reported = [found]
    if client == "workbuddy" and config_path_override is None:
        # Both directories can exist at once; name every file that does so the
        # user can see which one setup wrote and which one is stale.
        reported = [found, *[path for path in candidates if path != found and path.exists()]]
    return _check(f"client:{client}", True, "; ".join(str(path) for path in reported), critical=False)


def doctor(
    project_root: Path | str | None = None,
    *,
    clients: tuple[str, ...] = CLIENT_IDS,
    verify: bool = False,
    config_path_override: Path | str | None = None,
) -> dict[str, Any]:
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
    checks.append(_check("mcp-command", _command_available(command), " ".join(command)))
    if project_root is not None:
        root = Path(project_root).resolve()
        checks.append(
            _check(
                "project",
                (root / "project.json").is_file(),
                str(root) if (root / "project.json").is_file() else f"not a PaleoAST project: {root}",
            )
        )
        checks.append(_bridge_check(root, verify))
    for client in clients:
        checks.append(_client_check(client, project_root, config_path_override))
    healthy = all(item["ok"] for item in checks if item["critical"])
    return {"healthy": healthy, "checks": checks}
