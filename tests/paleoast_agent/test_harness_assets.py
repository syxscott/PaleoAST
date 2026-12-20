from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS = REPO_ROOT / "harness"


def test_every_json_template_parses() -> None:
    paths = sorted(HARNESS.rglob("*.json"))
    assert paths
    for path in paths:
        json.loads(path.read_text(encoding="utf-8"))


def test_claude_code_plugin_has_mcp_and_skill() -> None:
    root = HARNESS / "claude-code"
    manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "paleoast"
    assert (root / ".mcp.json").is_file()
    assert (root / "skills" / "paleoast" / "SKILL.md").is_file()


def test_codex_template_uses_toml_server_block() -> None:
    text = (HARNESS / "codex" / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.paleoast]" in text
    assert "tool_timeout_sec" in text


def test_workbuddy_template_and_skill() -> None:
    data = json.loads((HARNESS / "workbuddy" / "mcp.json").read_text(encoding="utf-8"))
    assert "paleoast" in data["mcpServers"]
    assert (HARNESS / "workbuddy" / "skills" / "paleoast" / "config.yaml").is_file()
    assert (HARNESS / "workbuddy" / "skills" / "paleoast" / "SKILL.md").is_file()


def test_minimax_plugin_references_existing_files() -> None:
    root = HARNESS / "minimax-code"
    manifest = json.loads((root / ".minimax-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["schemaVersion"] == 1
    for relative in [*manifest["mcpServers"], *manifest["skills"], manifest["icon"]]:
        assert (root / relative).is_file(), relative


def test_docs_cover_all_four_harnesses() -> None:
    text = (REPO_ROOT / "docs" / "harnesses.md").read_text(encoding="utf-8")
    for name in ("Claude Code", "Codex", "WorkBuddy", "MiniMax Code"):
        assert name in text
    readme = (HARNESS / "README.md").read_text(encoding="utf-8")
    for name in ("claude-code", "codex", "workbuddy", "minimax-code"):
        assert name in readme


EXPECTED_TEMPLATE_CLIENTS = ("claude-code", "codex", "workbuddy", "minimax-code")


def test_expected_client_list_matches_supported_clients() -> None:
    from paleoast_agent.harness import CLIENT_IDS

    for client in EXPECTED_TEMPLATE_CLIENTS:
        assert client in CLIENT_IDS
        assert (HARNESS / client).is_dir()
    assert set(EXPECTED_TEMPLATE_CLIENTS) < set(CLIENT_IDS)


def test_per_client_quick_starts_exist() -> None:
    docs = REPO_ROOT / "docs" / "harnesses"
    for client in (
        "claude-code",
        "codex",
        "cursor",
        "vscode",
        "claude-desktop",
        "workbuddy",
        "minimax-code",
    ):
        path = docs / f"{client}.md"
        assert path.is_file(), path
        assert "paleoast-agent-mcp" in path.read_text(encoding="utf-8")
    vscode = (docs / "vscode.md").read_text(encoding="utf-8")
    assert '"servers"' in vscode
    assert '"mcpServers"' not in vscode


def test_claude_code_plugin_package_is_complete() -> None:
    root = HARNESS / "claude-code"
    manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "paleoast"
    marketplace = json.loads((root / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert marketplace["plugins"][0]["name"] == "paleoast"
    assert (root / "commands" / "paleoast-analyze.md").is_file()
    assert (root / "commands" / "paleoast-approve.md").is_file()


def test_codex_plugin_package_is_complete() -> None:
    manifest = json.loads((HARNESS / "codex" / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "paleoast"
    assert manifest["skills"] == "./skills/"
    assert manifest["mcpServers"] == "./config.toml"
