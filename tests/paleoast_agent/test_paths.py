import os
import posixpath
import subprocess
from types import SimpleNamespace

import pytest

import paleoast_agent.paths as paths_module
from paleoast_agent.errors import AgentError
from paleoast_agent.paths import (
    checked_output_path,
    checked_project_path,
    ensure_tree_within_root,
    is_protected_project_path,
    normalized_path_key,
)


def test_project_path_rejects_traversal_and_drive_paths(tmp_path):
    with pytest.raises(AgentError) as caught:
        checked_project_path(tmp_path, "../escape")
    assert caught.value.code == "path_escape"
    with pytest.raises(AgentError) as caught:
        checked_project_path(tmp_path, "C:outside")
    assert caught.value.code == "path_escape"


@pytest.mark.parametrize("relative", ["data/C:/escape", "data/C:escape", "data/file:stream"])
def test_project_path_rejects_embedded_drive_or_ads_segments(tmp_path, relative):
    with pytest.raises(AgentError) as caught:
        checked_project_path(tmp_path, relative)

    assert caught.value.code == "path_escape"


def test_project_path_rejects_symlink_escape(tmp_path):
    root = tmp_path / "project"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    with pytest.raises(AgentError) as caught:
        ensure_tree_within_root(root)
    assert caught.value.code == "path_escape"


@pytest.mark.skipif(os.name != "nt", reason="Windows path aliases are platform-specific")
@pytest.mark.parametrize(
    "relative",
    [
        "audit.jsonl.",
        "audit.jsonl ",
        "AUDIT.JSONL.",
        "agent-bridge.json.",
        "snapshots./evil.txt",
        "patches./evil.json",
        ".paleoast./evil.json",
    ],
)
def test_windows_protected_paths_include_trailing_dot_and_space_aliases(relative):
    assert is_protected_project_path(relative) is True


@pytest.mark.skipif(os.name != "nt", reason="Windows path aliases are platform-specific")
def test_windows_output_paths_reject_trailing_dot_and_space_aliases(tmp_path):
    with pytest.raises(AgentError) as caught:
        checked_output_path(tmp_path, "data./matrix.json")

    assert caught.value.code == "path_escape"
    with pytest.raises(AgentError) as caught:
        checked_output_path(tmp_path, "data /matrix.json")

    assert caught.value.code == "path_escape"


@pytest.mark.skipif(os.name != "nt", reason="Windows path aliases are platform-specific")
def test_windows_normalized_path_key_collapses_case_and_trailing_aliases():
    assert normalized_path_key("Foo.") == normalized_path_key("foo ")
    assert normalized_path_key("Snapshots./Agent_001") == normalized_path_key("snapshots/agent_001")


def test_posix_normalized_path_key_preserves_case_and_trailing_characters(monkeypatch):
    monkeypatch.setattr(paths_module, "os", SimpleNamespace(name="posix", path=posixpath))

    assert normalized_path_key("Foo") != normalized_path_key("foo")
    assert normalized_path_key("audit.jsonl.") != normalized_path_key("audit.jsonl")
    assert is_protected_project_path("audit.jsonl.") is False


@pytest.mark.skipif(os.name != "nt", reason="Windows junction creation requires cmd.exe mklink")
def test_project_path_rejects_junction_escape(tmp_path):
    root = tmp_path / "project"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "junction"
    created = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0:
        pytest.skip(f"junction creation is not permitted: {created.stderr.strip()}")
    try:
        with pytest.raises(AgentError) as caught:
            ensure_tree_within_root(root)
        assert caught.value.code == "path_escape"
    finally:
        link.rmdir()
