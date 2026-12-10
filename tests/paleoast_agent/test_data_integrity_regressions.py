from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.hashing import hash_tree
from paleoast_agent.job_store import JobOwnerLock, JobStore
from paleoast_agent.locking import SnapshotLock
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.repro_verify import compare_manifests
from paleoast_agent.snapshots import SnapshotService


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    return root


def make_patch_project(tmp_path: Path) -> Path:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    return root


def read_journal(root: Path) -> dict:
    return json.loads((root / ".paleoast" / "apply-journal.json").read_text(encoding="utf-8"))


def make_manifest() -> dict:
    return {
        "format": "paleoast_run_manifest_v1",
        "run_id": "run_001",
        "analysis": "pca",
        "params": {"n_components": 2},
        "input_hash": "a" * 64,
        "software": {"python": "3.11.0", "platform": "test", "dependencies": {}},
        "status": "succeeded",
        "artifacts": [],
    }


def symlink_or_skip(link: Path, target: str | Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")


def test_apply_journal_records_post_apply_project_hash(tmp_path: Path) -> None:
    root = make_patch_project(tmp_path)

    PatchService.apply(root, "agent_001", "approval_001")

    assert read_journal(root)["post_apply_hash"] == ProjectStore(root).hash()


@pytest.mark.parametrize("intervening_change", ["edit", "analysis_result"])
def test_rollback_rejects_intervening_changes_without_overwriting_them(tmp_path: Path, intervening_change: str) -> None:
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    if intervening_change == "edit":
        changed = root / "results" / "run_001.json"
        changed.write_text('{"status":"edited"}', encoding="utf-8")
    else:
        changed = root / "results" / "run_002.json"
        changed.write_text('{"status":"succeeded","analysis":"pca"}', encoding="utf-8")
    changed_bytes = changed.read_bytes()

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "baseline_conflict"
    assert caught.value.details == {
        "expected_hash": read_journal(root)["post_apply_hash"],
        "actual_hash": ProjectStore(root).hash(),
    }
    assert changed.read_bytes() == changed_bytes
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"


def test_apply_rejects_active_snapshot_task_with_snapshot_busy(tmp_path: Path) -> None:
    root = make_patch_project(tmp_path)

    with SnapshotLock(root, "agent_001"), pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "snapshot_busy"
    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()


def test_rollback_rejects_active_snapshot_task_with_snapshot_busy(tmp_path: Path) -> None:
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    with SnapshotLock(root, "agent_001"), pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "snapshot_busy"
    assert (root / "results" / "run_001.json").is_file()
    assert ProjectStore(root).load().manifest["revision"] == 2


def test_snapshot_lock_survives_project_root_swap(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    staging = tmp_path / "staging"
    old_root = tmp_path / "old-root"
    shutil.copytree(root, staging, symlinks=True)
    old_lock = SnapshotLock(root, "agent_001")
    old_lock.acquire()
    try:
        PatchService._swap(root, staging, old_root)
        new_lock = SnapshotLock(root, "agent_001")
        with pytest.raises(AgentError) as caught:
            new_lock.acquire()
        assert caught.value.code == "snapshot_busy"
    finally:
        old_lock.release()

    new_lock = SnapshotLock(root, "agent_001")
    new_lock.acquire()
    new_lock.release()


def test_rollback_preserves_persistent_job_state(tmp_path: Path) -> None:
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    JobStore(root).create("job_done", {"status": "succeeded", "created_at": 1.0})

    PatchService.rollback(root, "agent_001", "approval_002")

    assert JobStore(root).get("job_done")["status"] == "succeeded"


def test_rollback_rejects_active_persisted_job(tmp_path: Path) -> None:
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    owner = JobOwnerLock(root, "live_owner")
    owner.acquire()
    try:
        JobStore(root).create(
            "job_active",
            {"status": "running", "created_at": 1.0, "owner_instance_id": "live_owner"},
        )

        with pytest.raises(AgentError) as caught:
            PatchService.rollback(root, "agent_001", "approval_002")

        assert caught.value.code == "snapshot_busy"
        assert JobStore(root).get("job_active")["status"] == "running"
        assert (root / "results" / "run_001.json").is_file()
    finally:
        owner.release()


@pytest.mark.parametrize("operation", ["apply", "rollback"])
@pytest.mark.parametrize("status", ["queued", "running"])
def test_patch_transactions_recover_stale_jobs(tmp_path: Path, operation: str, status: str) -> None:
    root = make_patch_project(tmp_path)
    if operation == "rollback":
        PatchService.apply(root, "agent_001", "approval_001")
    jobs = JobStore(root)
    jobs.create("job_stale", {"status": status, "created_at": 1.0})

    if operation == "apply":
        result = PatchService.apply(root, "agent_001", "approval_001")
        assert result["status"] == "applied"
    else:
        result = PatchService.rollback(root, "agent_001", "approval_002")
        assert result["status"] == "rolled_back"

    record = jobs.get("job_stale")
    assert record["status"] == "failed"
    assert record["error"]["code"] == "job_interrupted"
    assert record["error"]["retryable"] is True


def test_hash_tree_detects_directory_symlink_and_target_changes(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    target_file = target / "value.txt"
    target_file.write_text("first", encoding="utf-8")
    before = hash_tree(tmp_path)
    link = tmp_path / "linked"
    symlink_or_skip(link, "target", target_is_directory=True)

    linked = hash_tree(tmp_path)
    assert linked != before

    target_file.write_text("second", encoding="utf-8")
    assert hash_tree(tmp_path) != linked

    other = tmp_path / "other"
    other.mkdir()
    (other / "value.txt").write_text("second", encoding="utf-8")
    link.unlink()
    symlink_or_skip(link, "other", target_is_directory=True)
    assert hash_tree(tmp_path) != linked


def test_patch_create_and_apply_preserve_directory_symlink(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    symlink_or_skip(work / "linked", "data", target_is_directory=True)

    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    change = next(item for item in patch["changes"] if item["path"] == "linked")
    assert change["op"] == "add"
    assert change["link_target"] == "data"
    assert change["link_is_directory"] is True

    PatchService.apply(root, "agent_001", "approval_001")

    applied = root / "linked"
    assert applied.is_symlink()
    assert applied.resolve() == root / "data"


@pytest.mark.skipif(os.name != "nt", reason="Windows directory reparse attributes are platform-specific")
def test_patch_create_and_apply_preserve_dangling_directory_symlink(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    symlink_or_skip(work / "dangling", "later", target_is_directory=True)
    assert not (work / "dangling").exists()

    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    change = next(item for item in patch["changes"] if item["path"] == "dangling")
    assert change["link_target"] == "later"
    assert change["link_is_directory"] is True

    PatchService.apply(root, "agent_001", "approval_001")

    applied = root / "dangling"
    assert applied.is_symlink()
    assert not applied.exists()
    (root / "later").mkdir()
    (root / "later" / "value.txt").write_text("available", encoding="utf-8")
    assert (applied / "value.txt").read_text(encoding="utf-8") == "available"


def test_apply_rejects_patch_link_target_outside_project(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    symlink_or_skip(work / "linked", "data", target_is_directory=True)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    change = next(item for item in patch["changes"] if item["path"] == "linked")
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "marker.txt"
    marker.write_text("outside", encoding="utf-8")
    change["link_target"] = str(outside)
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "invalid_patch"
    assert marker.read_text(encoding="utf-8") == "outside"
    assert not (root / "linked").exists()
    assert not (root / "linked").is_symlink()


@pytest.mark.parametrize("input_hash", ["", "a" * 63, "a" * 65, "g" * 64, None, 123])
def test_compare_rejects_invalid_input_hash(input_hash: object) -> None:
    left = make_manifest()
    right = make_manifest()
    right["run_id"] = "run_002"
    right["input_hash"] = input_hash

    with pytest.raises(AgentError) as caught:
        compare_manifests(left, right)

    assert caught.value.code == "invalid_manifest"
    assert caught.value.details["side"] == "right"


def test_compare_rejects_empty_stable_status() -> None:
    left = make_manifest()
    right = make_manifest()
    right["run_id"] = "run_002"
    right["status"] = ""

    with pytest.raises(AgentError) as caught:
        compare_manifests(left, right)

    assert caught.value.code == "invalid_manifest"


def test_hash_tree_ignores_link_targets_inside_excluded_directories(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    symlink_or_skip(root / "data" / "runtime", "../snapshots", target_is_directory=True)
    before = ProjectStore(root).hash()

    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")

    assert ProjectStore(root).hash() == before
    assert snapshots.hash("base_001") == before


def test_patch_apply_verifies_links_after_all_targets_are_materialized(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "zdir").mkdir()
    (work / "zdir" / "value.txt").write_text("value", encoding="utf-8")
    symlink_or_skip(work / "alink", "zdir", target_is_directory=True)
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    applied = root / "alink"
    assert applied.is_symlink()
    assert applied.resolve() == root / "zdir"
    assert (applied / "value.txt").read_text(encoding="utf-8") == "value"


def test_patch_apply_materializes_managed_matrix_symlink(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    shutil.copy2(root / "data" / "matrix.json", root / "data" / "matrix_copy.json")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "data" / "matrix.json").unlink()
    symlink_or_skip(work / "data" / "matrix.json", "matrix_copy.json")
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    matrix_path = root / "data" / "matrix.json"
    assert matrix_path.is_file()
    assert not matrix_path.is_symlink()
    assert ProjectStore(root).load().matrix.n_samples == 2


def test_patch_create_rejects_absolute_link_target(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    symlink_or_skip(work / "linked", work / "data", target_is_directory=True)

    with pytest.raises(AgentError) as caught:
        PatchService.create(root, "base_001", "agent_001", "agent_001")

    assert caught.value.code == "invalid_patch"


def test_patch_load_rejects_absolute_link_target(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    symlink_or_skip(work / "linked", "data", target_is_directory=True)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    change = next(item for item in patch["changes"] if item["path"] == "linked")
    change["link_target"] = str(work / "data")
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "invalid_patch"
