import os
import subprocess

import pytest

from paleoast_agent.errors import AgentError
from paleoast_agent.paths import checked_project_path, ensure_tree_within_root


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
