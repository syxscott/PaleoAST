"""PyInstaller entry point for the headless Agent CLI."""

from paleoast_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
