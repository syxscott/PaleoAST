from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.audit import AuditLog
from paleoast_agent.errors import AgentError
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def applied_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    return root


def transaction_dirs(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob(".demo-agent-*")) + sorted(tmp_path.glob(".demo-rollback-*"))


def read_journal(root: Path) -> dict:
    return json.loads((root / ".paleoast" / "apply-journal.json").read_text(encoding="utf-8"))


def test_apply_requires_gui_approval(tmp_path):
    root = applied_project(tmp_path)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "")

    assert caught.value.code == "approval_required"
    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "snapshots" / "before_apply_agent_001").exists()


def test_apply_approved_patch_updates_project_and_audit(tmp_path):
    root = applied_project(tmp_path)

    result = PatchService.apply(root, "agent_001", "approval_001")

    assert result == {"status": "applied", "patch_id": "agent_001", "revision": 2}
    assert (root / "results" / "run_001.json").exists()
    project = ProjectStore(root).load()
    assert project.manifest["revision"] == 2
    assert project.manifest["history"][-1] == {
        "patch_id": "agent_001",
        "approval_id": "approval_001",
        "status": "applied",
    }
    assert (root / "snapshots" / "before_apply_agent_001").is_dir()
    assert (root / "patches" / "agent_001.json").is_file()
    audit_entries = [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    apply_entry = next(entry for entry in audit_entries if entry["tool"] == "patch_apply")
    assert apply_entry["status"] == "succeeded"
    assert apply_entry["approval_id"] == "approval_001"
    assert "token" not in json.dumps(apply_entry).lower()


def test_apply_rejects_changed_baseline_without_creating_backup(tmp_path):
    root = applied_project(tmp_path)
    project = ProjectStore(root).load()
    project.matrix.data[0, 0] = 99
    ProjectStore(root).save(project)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "baseline_conflict"
    assert not (root / "snapshots" / "before_apply_agent_001").exists()
    assert not (root / "results" / "run_001.json").exists()


def test_apply_rejects_content_mismatch_before_creating_backup(tmp_path):
    root = applied_project(tmp_path)
    source = root / "snapshots" / "agent_001" / "results" / "run_001.json"
    source.write_text('{"status":"tampered"}', encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "patch_content_mismatch"
    assert not (root / "snapshots" / "before_apply_agent_001").exists()


def test_rollback_restores_backup_and_preserves_history(tmp_path):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    result = PatchService.rollback(root, "agent_001", "approval_002")

    assert result == {"status": "rolled_back", "patch_id": "agent_001"}
    assert not (root / "results" / "run_001.json").exists()
    project = ProjectStore(root).load()
    assert project.manifest["revision"] == 3
    assert project.manifest["history"][-2:] == [
        {"patch_id": "agent_001", "approval_id": "approval_001", "status": "applied"},
        {"patch_id": "agent_001", "approval_id": "approval_002", "status": "rolled_back"},
    ]
    assert (root / "patches" / "agent_001.json").is_file()
    assert (root / "snapshots" / "base_001").is_dir()
    assert (root / "snapshots" / "agent_001").is_dir()
    assert (root / "snapshots" / "before_apply_agent_001").is_dir()
    assert read_journal(root)["status"] == "rolled_back"
    audit_entries = [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    rollback_entry = next(entry for entry in audit_entries if entry["tool"] == "patch_rollback")
    assert rollback_entry["approval_id"] == "approval_002"


def test_rollback_requires_gui_approval(tmp_path):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "")

    assert caught.value.code == "approval_required"
    assert ProjectStore(root).load().manifest["revision"] == 2


def test_repeated_rollback_is_rejected(tmp_path):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    PatchService.rollback(root, "agent_001", "approval_002")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_003")

    assert caught.value.code == "already_rolled_back"
    assert ProjectStore(root).load().manifest["revision"] == 3


def test_failed_apply_is_retryable(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    original_swap = getattr(PatchService, "_swap", None)
    swap_calls = 0

    def fail_first_swap(project_root, staging, old_root):
        nonlocal swap_calls
        swap_calls += 1
        if swap_calls == 1:
            raise RuntimeError("swap failed")
        return original_swap(project_root, staging, old_root)

    monkeypatch.setattr(PatchService, "_swap", fail_first_swap, raising=False)

    with pytest.raises(RuntimeError, match="swap failed"):
        PatchService.apply(root, "agent_001", "approval_001")

    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()
    assert not (root / "snapshots" / "before_apply_agent_001").exists()
    assert transaction_dirs(tmp_path) == []

    assert PatchService.apply(root, "agent_001", "approval_001")["status"] == "applied"
    assert ProjectStore(root).load().manifest["revision"] == 2


def test_apply_rejects_staging_symlink_escape(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to("target")
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    probe.unlink()
    original_create = SnapshotService.create

    def create_then_add_escape(snapshots, snapshot_id):
        result = original_create(snapshots, snapshot_id)
        if snapshot_id == "before_apply_agent_001":
            (snapshots.store.root / "staging-escape").symlink_to(
                f"../{snapshots.store.root.name}/snapshots/agent_001/results/run_001.json"
            )
        return result

    monkeypatch.setattr(SnapshotService, "create", create_then_add_escape)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "path_escape"
    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()
    assert not (root / "snapshots" / "before_apply_agent_001").exists()
    assert transaction_dirs(tmp_path) == []


def test_apply_restores_root_when_swap_fails_after_move(tmp_path, monkeypatch):
    root = applied_project(tmp_path)

    def fail_after_move(project_root, staging, old_root):
        project_root.rename(old_root)
        raise RuntimeError("swap failed after moving root")

    monkeypatch.setattr(PatchService, "_swap", fail_after_move, raising=False)

    with pytest.raises(RuntimeError, match="swap failed after moving root"):
        PatchService.apply(root, "agent_001", "approval_001")

    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()
    assert not (root / "snapshots" / "before_apply_agent_001").exists()
    assert transaction_dirs(tmp_path) == []


def test_apply_restores_root_when_post_swap_audit_fails(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    original_record = AuditLog.record

    def fail_apply_audit(self, tool, actor, status, details=None, approval_id=None):
        if tool == "patch_apply":
            raise RuntimeError("audit failed")
        return original_record(self, tool, actor, status, details, approval_id)

    monkeypatch.setattr(AuditLog, "record", fail_apply_audit)

    with pytest.raises(RuntimeError, match="audit failed"):
        PatchService.apply(root, "agent_001", "approval_001")

    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()
    assert not (root / ".paleoast" / "apply-journal.json").exists()
    assert not (root / "snapshots" / "before_apply_agent_001").exists()
    assert transaction_dirs(tmp_path) == []


def test_rollback_cleans_transaction_when_staging_save_fails(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    original_save = ProjectStore.save

    def fail_staging_save(self, project):
        if project.root.name == "staging":
            raise RuntimeError("staging save failed")
        return original_save(self, project)

    monkeypatch.setattr(ProjectStore, "save", fail_staging_save)

    with pytest.raises(RuntimeError, match="staging save failed"):
        PatchService.rollback(root, "agent_001", "approval_002")

    assert (root / "results" / "run_001.json").exists()
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"
    assert transaction_dirs(tmp_path) == []


def test_rollback_restores_applied_root_when_post_swap_audit_fails(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    original_record = AuditLog.record

    def fail_rollback_audit(self, tool, actor, status, details=None, approval_id=None):
        if tool == "patch_rollback":
            raise RuntimeError("rollback audit failed")
        return original_record(self, tool, actor, status, details, approval_id)

    monkeypatch.setattr(AuditLog, "record", fail_rollback_audit)

    with pytest.raises(RuntimeError, match="rollback audit failed"):
        PatchService.rollback(root, "agent_001", "approval_002")

    assert (root / "results" / "run_001.json").exists()
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"
    assert transaction_dirs(tmp_path) == []


def test_apply_preserves_transaction_when_restoration_is_unrecoverable(tmp_path, monkeypatch):
    root = applied_project(tmp_path)

    def fail_restore(project_root, old_root, transaction):
        project_root.rename(transaction / "failed-root")
        raise RuntimeError("restore failed")

    def fail_audit(self, tool, actor, status, details=None, approval_id=None):
        raise RuntimeError("audit failed")

    monkeypatch.setattr(PatchService, "_restore_root", fail_restore, raising=False)
    monkeypatch.setattr(AuditLog, "record", fail_audit)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "transaction_recovery_required"
    preserved = transaction_dirs(tmp_path)
    assert len(preserved) == 1
    assert (preserved[0] / "old-root").is_dir()
    assert (preserved[0] / "failed-root").is_dir()
    assert not root.exists()
    assert (preserved[0] / "failed-root" / "results" / "run_001.json").exists()
    assert ProjectStore(preserved[0] / "failed-root").load().manifest["revision"] == 2


def test_rollback_preserves_transaction_when_restoration_is_unrecoverable(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    def fail_restore(project_root, old_root, transaction):
        project_root.rename(transaction / "failed-root")
        raise RuntimeError("restore failed")

    def fail_audit(self, tool, actor, status, details=None, approval_id=None):
        raise RuntimeError("audit failed")

    monkeypatch.setattr(PatchService, "_restore_root", fail_restore, raising=False)
    monkeypatch.setattr(AuditLog, "record", fail_audit)

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "transaction_recovery_required"
    preserved = transaction_dirs(tmp_path)
    assert len(preserved) == 1
    assert (preserved[0] / "old-root").is_dir()
    assert (preserved[0] / "failed-root").is_dir()
    assert not root.exists()
    assert not (preserved[0] / "failed-root" / "results" / "run_001.json").exists()
    assert ProjectStore(preserved[0] / "failed-root").load().manifest["revision"] == 3
    assert read_journal(preserved[0] / "failed-root")["status"] == "rolled_back"
