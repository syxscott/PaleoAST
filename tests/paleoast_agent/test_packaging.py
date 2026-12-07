import tomllib
from pathlib import Path


def test_agent_entry_points_and_extra_are_declared():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    scripts = payload["project"]["scripts"]
    extras = payload["project"]["optional-dependencies"]

    assert scripts["paleoast-agent"] == "paleoast_agent.cli:main"
    assert scripts["paleoast-agent-mcp"] == "paleoast_agent.mcp:main"
    assert any(item.startswith("mcp>=1.26") for item in extras["agent"])
    assert "paleoast_agent*" in payload["tool"]["setuptools"]["packages"]["find"]["include"]


def test_agent_is_in_quality_tool_source_lists():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "paleoast_agent" in payload["tool"]["coverage"]["run"]["source"]
    assert "paleoast_agent" in payload["tool"]["ruff"]["lint"]["isort"]["known-first-party"]
