"""Minimal PaleoAST MCP client using the official Python SDK.

Run with an environment where paleoast[agent] is installed::

    python examples/mcp_client.py --project /path/to/project
    python examples/mcp_client.py --project /path/to/project --tool catalog_list

The stdio transport inherits the local user's filesystem permissions; it is not
a sandbox and this example intentionally contains no credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Existing PaleoAST project root")
    parser.add_argument("--command", default="paleoast-agent-mcp", help="MCP server executable")
    parser.add_argument("--tool", help="Optional tool to call; otherwise list available tools")
    parser.add_argument("--arguments", default="{}", help="Tool arguments as a JSON object")
    return parser


async def _run(args: argparse.Namespace) -> None:
    project = args.project.expanduser().resolve()
    if not (project / "project.json").is_file():
        raise FileNotFoundError(f"Not a PaleoAST project: {project}")

    parameters = StdioServerParameters(
        command=args.command,
        args=["--project", str(project), "--transport", "stdio"],
    )
    async with (
        stdio_client(parameters) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        if args.tool:
            arguments: Any = json.loads(args.arguments)
            if not isinstance(arguments, dict):
                raise ValueError("--arguments must be a JSON object")
            result = await session.call_tool(args.tool, arguments)
            print(result.model_dump_json(indent=2))
        else:
            result = await session.list_tools()
            print(json.dumps([tool.model_dump(mode="json") for tool in result.tools], indent=2, sort_keys=True))


def main() -> int:
    args = _parser().parse_args()
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
