"""PyInstaller entry point for the headless Agent MCP server."""

from paleoast_agent.mcp import main

if __name__ == "__main__":
    raise SystemExit(main())
