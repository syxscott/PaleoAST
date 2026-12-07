import shutil
import stat
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService, checked_identifier


def store(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    return ProjectStore(root)


@pytest.mark.parametrize("value", ["a", "0", "base_001", "Agent-001", "A" * 64])
def test_checked_identifier_accepts_safe_ids(value):
    assert checked_identifier(value) == value


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        "",
        ".",
        "..",
        "../escape",
        "a/../b",
        "a/b",
        "a\\b",
        "/absolute",
        "C:relative",
        "C:\\absolute",
        "\\\\server\\share",
        "has space",
        "A" * 65,
    ],
)
def test_checked_identifier_rejects_unsafe_values(value):
    with pytest.raises(AgentError) as caught:
        checked_identifier(value)

    assert caught.value.code == "invalid_identifier"


def test_snapshot_excludes_recursive_history(tmp_path):
    project_store = store(tmp_path)
    root = project_store.root
    (root / "patches" / "change.patch").write_text("patch", encoding="utf-8")
    (root / "audit.jsonl").write_text("audit", encoding="utf-8")
    (root / "agent-bridge.json").write_text("{}", encoding="utf-8")
    (root / ".paleoast" / "cache.bin").write_bytes(b"cache")
    snapshots = SnapshotService(project_store)

    result = snapshots.create("base_001")
    snapshots.create_working_copy("base_001", "agent_001")

    snapshot_root = root / "snapshots" / "base_001"
    working_root = root / "snapshots" / "agent_001"
    assert result["snapshot_id"] == "base_001"
    assert result["hash"] == snapshots.hash("base_001")
    assert (snapshot_root / "project.json").is_file()
    assert (working_root / "project.json").is_file()
    for excluded in ("snapshots", "patches", "audit.jsonl", "agent-bridge.json", ".paleoast"):
        assert not (snapshot_root / excluded).exists()
        assert not (working_root / excluded).exists()


def test_snapshot_hashes_are_deterministic_and_exclude_runtime_artifacts(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)

    first = snapshots.create("base_001")
    second = snapshots.create("base_002")

    assert first["hash"] == second["hash"]
    snapshot_root = project_store.root / "snapshots" / "base_001"
    (snapshot_root / "snapshots").mkdir()
    (snapshot_root / "patches").mkdir()
    (snapshot_root / "audit.jsonl").write_text("audit", encoding="utf-8")
    (snapshot_root / "agent-bridge.json").write_text("{}", encoding="utf-8")
    (snapshot_root / ".paleoast").mkdir()
    (snapshot_root / ".paleoast" / "cache.bin").write_bytes(b"cache")
    assert snapshots.hash("base_001") == first["hash"]

    (snapshot_root / "notes.txt").write_text("included", encoding="utf-8")
    assert snapshots.hash("base_001") != first["hash"]


def test_duplicate_snapshot_ids_return_snapshot_exists(tmp_path):
    snapshots = SnapshotService(store(tmp_path))
    snapshots.create("base_001")

    with pytest.raises(AgentError) as caught:
        snapshots.create("base_001")
    assert caught.value.code == "snapshot_exists"

    with pytest.raises(AgentError) as caught:
        snapshots.create_working_copy("base_001", "base_001")
    assert caught.value.code == "snapshot_exists"


def test_unknown_base_snapshot_returns_snapshot_not_found(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)

    with pytest.raises(AgentError) as caught:
        snapshots.create_working_copy("missing", "agent_001")
    assert caught.value.code == "snapshot_not_found"
    assert not (project_store.root / "snapshots" / "agent_001").exists()

    with pytest.raises(AgentError) as caught:
        snapshots.hash("missing")
    assert caught.value.code == "snapshot_not_found"


def test_working_copy_is_independent(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    snapshots.create("base_001")
    base_matrix = project_store.root / "snapshots" / "base_001" / "data" / "matrix.json"
    live_matrix = project_store.root / "data" / "matrix.json"
    base_bytes = base_matrix.read_bytes()
    live_bytes = live_matrix.read_bytes()

    working_copy = snapshots.create_working_copy("base_001", "agent_001")
    working_matrix = working_copy / "data" / "matrix.json"
    working_matrix.write_bytes(b"agent change")

    assert working_copy == project_store.root / "snapshots" / "agent_001"
    assert working_matrix.read_bytes() == b"agent change"
    assert base_matrix.read_bytes() == base_bytes
    assert live_matrix.read_bytes() == live_bytes


def test_create_rejects_project_symlink_escape(tmp_path):
    project_store = store(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (project_store.root / "escape").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    snapshots = SnapshotService(project_store)

    with pytest.raises(AgentError) as caught:
        snapshots.create("base_001")

    assert caught.value.code == "path_escape"
    assert not (project_store.root / "snapshots" / "base_001").exists()


def test_snapshot_operations_reject_snapshot_symlink_escape(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    snapshots.create("base_001")
    snapshot_root = project_store.root / "snapshots" / "base_001"
    shutil.rmtree(snapshot_root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "project.json").write_text("{}", encoding="utf-8")
    try:
        snapshot_root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        snapshots.hash("base_001")
    assert caught.value.code == "path_escape"

    with pytest.raises(AgentError) as caught:
        snapshots.create_working_copy("base_001", "agent_001")
    assert caught.value.code == "path_escape"
    assert not (project_store.root / "snapshots" / "agent_001").exists()


def test_create_rejects_relative_symlink_that_escapes_copied_target(tmp_path):
    project_store = store(tmp_path)
    link = project_store.root / "a" / "b" / "link"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(f"../../../{project_store.root.name}/data", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    assert link.resolve() == project_store.root / "data"
    snapshots = SnapshotService(project_store)
    target = project_store.root / "snapshots" / "base_001"

    with pytest.raises(AgentError) as caught:
        snapshots.create("base_001")

    assert caught.value.code == "path_escape"
    assert not target.exists()
    link.unlink()
    result = snapshots.create("base_001")
    assert result["snapshot_id"] == "base_001"
    assert (target / "project.json").is_file()


def test_working_copy_rejects_relative_symlink_that_resolves_back_to_base(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    snapshots.create("base_001")
    base_root = project_store.root / "snapshots" / "base_001"
    link = base_root / "a" / "b" / "link"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to("../../../base_001/data", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    assert link.resolve() == base_root / "data"
    target = project_store.root / "snapshots" / "agent_001"

    with pytest.raises(AgentError) as caught:
        snapshots.create_working_copy("base_001", "agent_001")

    assert caught.value.code == "path_escape"
    assert not target.exists()
    link.unlink()
    working_copy = snapshots.create_working_copy("base_001", "agent_001")
    assert working_copy == target
    assert (target / "project.json").is_file()


def test_working_copy_preserves_self_contained_relative_symlink(tmp_path):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    snapshots.create("base_001")
    base_root = project_store.root / "snapshots" / "base_001"
    link = base_root / "a" / "b" / "link"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to("../../data", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    assert link.resolve() == base_root / "data"

    working_copy = snapshots.create_working_copy("base_001", "agent_001")
    copied_link = working_copy / "a" / "b" / "link"

    assert copied_link.is_symlink()
    assert copied_link.resolve() == working_copy / "data"


def test_create_rejects_snapshot_target_symlink_escape(tmp_path):
    project_store = store(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = project_store.root / "snapshots" / "base_001"
    try:
        target.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    snapshots = SnapshotService(project_store)

    with pytest.raises(AgentError) as caught:
        snapshots.create("base_001")

    assert caught.value.code == "path_escape"


def test_failed_create_copytree_removes_partial_target_and_allows_retry(tmp_path, monkeypatch):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    target = project_store.root / "snapshots" / "retry_001"

    def fail_copytree(source, destination, **kwargs):
        Path(destination).mkdir(parents=True)
        (Path(destination) / "partial.txt").write_text("partial", encoding="utf-8")
        raise OSError("simulated copy failure")

    with monkeypatch.context() as patch:
        patch.setattr("paleoast_agent.snapshots.shutil.copytree", fail_copytree)
        with pytest.raises(OSError, match="simulated copy failure"):
            snapshots.create("retry_001")

    assert not target.exists()
    result = snapshots.create("retry_001")
    assert result["snapshot_id"] == "retry_001"
    assert (target / "project.json").is_file()


def test_failed_create_copytree_removes_read_only_partial_target_and_allows_retry(tmp_path, monkeypatch):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    target = project_store.root / "snapshots" / "readonly_001"

    def fail_copytree(source, destination, **kwargs):
        Path(destination).mkdir(parents=True)
        partial = Path(destination) / "partial.txt"
        partial.write_text("partial", encoding="utf-8")
        partial.chmod(stat.S_IREAD)
        raise OSError("simulated copy failure")

    with monkeypatch.context() as patch:
        patch.setattr("paleoast_agent.snapshots.shutil.copytree", fail_copytree)
        with pytest.raises(OSError, match="simulated copy failure"):
            snapshots.create("readonly_001")

    assert not target.exists()
    result = snapshots.create("readonly_001")
    assert result["snapshot_id"] == "readonly_001"
    assert (target / "project.json").is_file()


def test_failed_working_copy_copytree_removes_partial_target_and_allows_retry(tmp_path, monkeypatch):
    project_store = store(tmp_path)
    snapshots = SnapshotService(project_store)
    snapshots.create("base_001")
    target = project_store.root / "snapshots" / "agent_001"

    def fail_copytree(source, destination, **kwargs):
        Path(destination).mkdir(parents=True)
        (Path(destination) / "partial.txt").write_text("partial", encoding="utf-8")
        raise OSError("simulated copy failure")

    with monkeypatch.context() as patch:
        patch.setattr("paleoast_agent.snapshots.shutil.copytree", fail_copytree)
        with pytest.raises(OSError, match="simulated copy failure"):
            snapshots.create_working_copy("base_001", "agent_001")

    assert not target.exists()
    working_copy = snapshots.create_working_copy("base_001", "agent_001")
    assert working_copy == target
    assert (target / "project.json").is_file()
