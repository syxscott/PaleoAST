"""MCP client configuration templates bundled with the wheel.

The repository ``harness/`` tree is the source of truth.  ``collect_harness.py``
copies it into this package before a build so an installed PaleoAST can render
client configs without the source repository, and writes ``MANIFEST.json``
with the sha256 of every copied file.
"""

from __future__ import annotations

from pathlib import Path


def template_root() -> Path:
    """Return the directory that holds the bundled client templates."""

    return Path(__file__).resolve().parent
