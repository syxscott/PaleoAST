"""Smoke-test a PaleoAST Agent container over the streamable-http transport.

Start the slim agent image (deploy/Dockerfile.agent) with a project mounted,
wait for the /healthz route, then drive an MCP initialize + tools/list handshake
over HTTP and assert the project_inspect tool is exposed.

This script is a manual/CI smoke check. It is not part of the unit test suite,
and the unit tests only verify that it compiles.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_TIMEOUT = 120.0
HEALTH_PATH = "/healthz"
MCP_PATH = "/mcp"
REQUIRED_TOOL = "project_inspect"
CONTAINER_PORT = 8000


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "no attempt made"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
                last_error = f"status {response.status}"
        except (urllib.error.URLError, OSError) as exc:
            last_error = str(exc)
        time.sleep(1.0)
    raise RuntimeError(f"container did not become healthy at {url}: {last_error}")


def _probe_mcp(url: str, token: str, timeout: float) -> dict[str, object]:
    """Run an MCP initialize + tools/list handshake over streamable HTTP."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async def _run() -> dict[str, object]:
        headers = {"Authorization": f"Bearer {token}"}
        async with (
            streamablehttp_client(url, headers=headers, timeout=timeout) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            initialized = await session.initialize()
            tools = await session.list_tools()
            return {
                "server": initialized.serverInfo.name,
                "tools": sorted(tool.name for tool in tools.tools),
            }

    return asyncio.run(_run())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test a PaleoAST Agent container over HTTP")
    parser.add_argument("--image", required=True, help="Container image to run")
    parser.add_argument("--project", type=Path, required=True, help="Host PaleoAST project root to mount")
    parser.add_argument("--docker", default="docker", help="Docker executable (default: docker)")
    parser.add_argument("--port", type=int, default=None, help="Host port to publish (default: a free port)")
    parser.add_argument("--token", default=None, help="Bearer token (default: a generated token)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Overall timeout in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    project = args.project.expanduser().resolve()
    if not (project / "project.json").is_file():
        _parser().error(f"not a PaleoAST project: {project}")

    port = args.port or _free_port()
    token = args.token or secrets.token_hex(32)
    name = f"paleoast-smoke-{secrets.token_hex(6)}"
    base = f"http://127.0.0.1:{port}"

    run_command = [
        args.docker,
        "run",
        "-d",
        "--rm",
        "--name",
        name,
        "-p",
        f"127.0.0.1:{port}:{CONTAINER_PORT}",
        "-e",
        f"PALEOAST_MCP_TOKEN={token}",
        "-v",
        f"{project}:/projects/default",
        args.image,
        "--project",
        "/projects/default",
        "--transport",
        "streamable-http",
        "--host",
        "0.0.0.0",
        "--port",
        str(CONTAINER_PORT),
        "--allowed-host",
        f"127.0.0.1:{port}",
        "--allowed-host",
        f"localhost:{port}",
        "--allowed-origin",
        base,
    ]

    try:
        started = subprocess.run(run_command, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        print(
            f"docker executable not found: {args.docker!r}; install Docker or pass --docker.",
            file=sys.stderr,
        )
        return 1
    if started.returncode != 0:
        print(f"failed to start container: {started.stderr.strip()}", file=sys.stderr)
        return 1

    try:
        _wait_for_health(f"{base}{HEALTH_PATH}", args.timeout)
        result = _probe_mcp(f"{base}{MCP_PATH}", token, args.timeout)
    finally:
        subprocess.run([args.docker, "rm", "-f", name], capture_output=True, text=True, check=False)

    tools = result.get("tools")
    if not isinstance(tools, list) or REQUIRED_TOOL not in tools:
        print(f"missing required tool {REQUIRED_TOOL!r}; tools: {tools}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
