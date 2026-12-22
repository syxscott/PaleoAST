"""Contract tests for the CLI output surface.

These tests exist because a renderer once printed `failed None: {...}` and a
doc once claimed errors go to stdout. Both were caught only by reading output
by hand. The rules encoded here:

- every command that accepts `--human` has a renderer in `HUMAN_RENDERERS`;
- human output never contains Python/JSON punctuation (`{`, `None`, dict repr);
- default output is still valid JSON, so existing scripts keep working;
- errors and skip notices go to stderr, results to stdout;
- every error code documented in docs/harness-errors.md exists in the source.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent import cli
from paleoast_agent.project import ProjectStore

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    ProjectStore(root).create("demo", DataMatrix([[1.0, 2.0], [3.0, 4.0]], col_labels=["x", "y"]))
    return root


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "home"
    directory.mkdir()
    from paleoast_agent import harness

    # doctor runs inside harness, so patch detection there as well; otherwise
    # the result depends on which clients the developer machine happens to have.
    monkeypatch.setattr(harness, "detect_clients", lambda: [])
    monkeypatch.setattr(harness, "_detected_clients", lambda: set())
    monkeypatch.setattr(cli, "detect_clients", lambda: [])
    monkeypatch.setattr(harness, "_home", lambda: directory)
    monkeypatch.setattr(harness, "_appdata", lambda: directory / "AppData")
    return directory


def _subparsers() -> dict[str, Any]:
    for action in cli.build_parser()._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            return action.choices
    raise AssertionError("no subparsers found")


def test_human_renderer_registry_matches_the_parsers() -> None:
    with_human = {
        name for name, parser in _subparsers().items() if any(action.dest == "human" for action in parser._actions)
    }
    assert with_human == set(cli.HUMAN_RENDERERS)


def test_missing_renderer_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    # A command that accepts --human but has no renderer must not print a raw
    # dict; the registry lookup raises instead.
    monkeypatch.delitem(cli.HUMAN_RENDERERS, "doctor")
    args = cli.build_parser().parse_args(["doctor", "--human"])
    with pytest.raises(KeyError, match="no human renderer"):
        cli._human_summary(args, {"checks": [], "healthy": True})


# (extra args, expected exit code or None, whether config JSON is allowed)
HUMAN_CASES = (
    pytest.param(["setup", "--client", "claude-code", "--scope", "project"], 0, False, id="setup-ok"),
    pytest.param(["setup", "--client", "workbuddy", "--scope", "project"], 2, False, id="setup-skip"),
    # --print exists to emit the config text, which is JSON by design.
    pytest.param(["setup", "--client", "claude-code", "--print"], 0, True, id="setup-print"),
    pytest.param(["setup", "--client", "claude-code", "--dry-run"], 0, False, id="setup-dry-run"),
    pytest.param(["doctor"], 0, False, id="doctor-ok"),
    # --strict may exit 0 or 1 depending on the machine's Bridge state; only
    # the output format is asserted here.
    pytest.param(["doctor", "--strict"], None, False, id="doctor-strict"),
    pytest.param(["verify-client", "--client", "claude-code"], 0, False, id="verify-missing-entry"),
)


@pytest.mark.parametrize(("extra", "expected", "allow_json"), HUMAN_CASES)
def test_human_output_is_plain_text(
    project: Path,
    home: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    expected: int | None,
    allow_json: bool,
) -> None:
    argv = [*extra, "--project", str(project), "--human"]
    code = cli.main(argv)
    if expected is not None:
        assert code == expected

    captured = capsys.readouterr()
    for stream in (captured.out, captured.err):
        assert "None" not in stream, stream
        assert "{'" not in stream, stream
        if not allow_json:
            assert "{" not in stream, stream


@pytest.mark.parametrize(
    ("extra", "expected"),
    (
        pytest.param(["setup", "--client", "claude-code", "--scope", "project"], 0, id="setup"),
        pytest.param(["doctor"], 0, id="doctor"),
        pytest.param(["verify-client", "--client", "claude-code"], 0, id="verify"),
    ),
)
def test_default_output_stays_json(
    project: Path, home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], expected: int
) -> None:
    assert cli.main([*extra, "--project", str(project)]) == expected
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


def test_verify_result_always_names_the_client(project: Path, home: Path) -> None:
    from paleoast_agent.harness import verify_client_config

    result = verify_client_config("claude-code", project)
    assert result["client"] == "claude-code"
    assert result["verified"] is False
    assert result["error"] is not None


def test_verify_client_failure_still_exits_zero(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # verify-client reports failure in the payload, not the exit code; scripts
    # must read "verified". Keep this pinned so the contract cannot drift.
    assert cli.main(["verify-client", "--client", "claude-code", "--project", str(project)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is False
    assert payload["client"] == "claude-code"
    assert payload["error"]["code"] == "client_entry_missing"


def test_errors_go_to_stderr(project: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["setup", "--project", str(project), "--client", "workbuddy", "--scope", "project"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.splitlines()[-1])
    assert payload["code"] in {"scope_skipped", "invalid_scope"}


def _source_error_codes() -> set[str]:
    codes: set[str] = set()
    patterns = (
        r'AgentError\("([a-z_]+)"',
        r'_verify_error\(\s*[a-z_]+,\s*"([a-z_]+)"',
        r'"code": "([a-z_]+)"',
    )
    for path in [*REPO_ROOT.glob("paleoast_agent/*.py"), *REPO_ROOT.glob("views/*.py")]:
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            codes.update(re.findall(pattern, text))
    return codes


def test_documented_error_codes_exist_in_source() -> None:
    text = (REPO_ROOT / "docs" / "harness-errors.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^\| `([a-z_]+)`", text, flags=re.MULTILINE))
    assert documented, "no error codes parsed from docs/harness-errors.md"

    # GUI-side codes are raised outside paleoast_agent but still user-facing.
    gui_codes = {"project_not_bound", "client_capability_unsupported"}
    unknown = documented - _source_error_codes() - gui_codes
    assert not unknown, f"documented but not raised: {sorted(unknown)}"
