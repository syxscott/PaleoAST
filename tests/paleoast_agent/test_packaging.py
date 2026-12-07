import tomllib
from pathlib import Path


def test_agent_entry_points_and_extra_are_declared():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    scripts = payload["project"]["scripts"]
    extras = payload["project"]["optional-dependencies"]

    assert scripts["paleoast-agent"] == "paleoast_agent.cli:main"
    assert scripts["paleoast-agent-mcp"] == "paleoast_agent.mcp:main"
    assert extras["agent"] == ["mcp>=1.26,<2"]
    assert "paleoast_agent*" in payload["tool"]["setuptools"]["packages"]["find"]["include"]


def test_agent_is_in_quality_tool_source_lists():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "paleoast_agent" in payload["tool"]["coverage"]["run"]["source"]
    assert "paleoast_agent" in payload["tool"]["ruff"]["lint"]["isort"]["known-first-party"]


def test_ci_separates_required_mcp_gate_from_matrix():
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    agent_job = workflow.split("  agent:", 1)[1].split("  # Unit & Property Tests", 1)[0]
    matrix_job = workflow.split("  test:", 1)[1]

    assert 'pip install -e ".[dev,full,agent]"' in agent_job
    assert "pytest tests/paleoast_agent/ -p no:cacheprovider --tb=short" in agent_job
    assert "--ignore=tests/paleoast_agent/test_mcp.py" not in agent_job
    assert matrix_job.count("--ignore=tests/paleoast_agent/test_mcp.py") == 2
