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


def applied_project(tmp_path: Path, patch_id: str = "agent_001", working_snapshot_id: str = "agent_001") -> Path:
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", working_snapshot_id)
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", working_snapshot_id, patch_id)
    return root


def backup_snapshot_ids(root: Path) -> list[str]:
    return sorted(path.name for path in (root / "snapshots").glob("before_apply_*"))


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
    backup_id = read_journal(root)["backup_snapshot"]
    assert backup_id != "before_apply_agent_001"
    assert len(backup_id) <= 64
    assert (root / "snapshots" / backup_id).is_dir()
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
    assert backup_snapshot_ids(root) == []
    assert not (root / "results" / "run_001.json").exists()


def test_apply_rejects_content_mismatch_before_creating_backup(tmp_path):
    root = applied_project(tmp_path)
    source = root / "snapshots" / "agent_001" / "results" / "run_001.json"
    source.write_text('{"status":"tampered"}', encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "patch_content_mismatch"
    assert backup_snapshot_ids(root) == []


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
    assert (root / "snapshots" / read_journal(root)["backup_snapshot"]).is_dir()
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
    assert backup_snapshot_ids(root) == []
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
        if snapshot_id.startswith("before_apply_"):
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
    assert backup_snapshot_ids(root) == []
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
    assert backup_snapshot_ids(root) == []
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
    assert backup_snapshot_ids(root) == []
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


def test_apply_preserves_preexisting_deterministic_backup_snapshot(tmp_path):
    root = applied_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("before_apply_agent_001")
    marker = root / "snapshots" / "before_apply_agent_001" / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    PatchService.apply(root, "agent_001", "approval_001")

    assert marker.read_text(encoding="utf-8") == "keep"
    assert read_journal(root)["backup_snapshot"] != "before_apply_agent_001"


def test_apply_supports_working_snapshot_named_like_deterministic_backup(tmp_path):
    root = applied_project(tmp_path, working_snapshot_id="before_apply_agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    assert (root / "snapshots" / "before_apply_agent_001" / "results" / "run_001.json").is_file()
    assert read_journal(root)["backup_snapshot"] != "before_apply_agent_001"


def test_retry_creates_new_backup_when_orphan_cleanup_fails(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    original_create = SnapshotService.create
    original_swap = PatchService._swap
    created_backup_ids = []
    swap_calls = 0

    def record_create(snapshots, snapshot_id):
        created_backup_ids.append(snapshot_id)
        return original_create(snapshots, snapshot_id)

    def fail_first_swap(project_root, staging, old_root):
        nonlocal swap_calls
        swap_calls += 1
        if swap_calls == 1:
            raise RuntimeError("swap failed")
        return original_swap(project_root, staging, old_root)

    monkeypatch.setattr(SnapshotService, "create", record_create)
    monkeypatch.setattr(PatchService, "_discard_apply_backup", lambda store, backup_id: None)
    monkeypatch.setattr(PatchService, "_swap", fail_first_swap)

    with pytest.raises(RuntimeError, match="swap failed"):
        PatchService.apply(root, "agent_001", "approval_001")

    assert len(created_backup_ids) == 1
    assert (root / "snapshots" / created_backup_ids[0]).is_dir()

    assert PatchService.apply(root, "agent_001", "approval_001")["status"] == "applied"
    assert len(created_backup_ids) == 2
    assert created_backup_ids[0] != created_backup_ids[1]
    assert all((root / "snapshots" / backup_id).is_dir() for backup_id in created_backup_ids)


def test_apply_supports_maximum_length_patch_id(tmp_path):
    patch_id = "p" * 64
    root = applied_project(tmp_path, patch_id=patch_id)

    PatchService.apply(root, patch_id, "approval_001")

    backup_id = read_journal(root)["backup_snapshot"]
    assert len(backup_id) <= 64
    assert (root / "snapshots" / backup_id).is_dir()


def test_apply_restores_root_on_keyboard_interrupt_after_swap(tmp_path, monkeypatch):
    root = applied_project(tmp_path)

    def interrupt_apply(self, tool, actor, status, details=None, approval_id=None):
        raise KeyboardInterrupt("interrupted")

    monkeypatch.setattr(AuditLog, "record", interrupt_apply)

    with pytest.raises(KeyboardInterrupt):
        PatchService.apply(root, "agent_001", "approval_001")

    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / "results" / "run_001.json").exists()
    assert backup_snapshot_ids(root) == []
    assert transaction_dirs(tmp_path) == []


def test_rollback_restores_root_on_system_exit_after_swap(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    def interrupt_rollback(self, tool, actor, status, details=None, approval_id=None):
        raise SystemExit("interrupted")

    monkeypatch.setattr(AuditLog, "record", interrupt_rollback)

    with pytest.raises(SystemExit):
        PatchService.rollback(root, "agent_001", "approval_002")

    assert (root / "results" / "run_001.json").exists()
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"
    assert transaction_dirs(tmp_path) == []


def test_apply_preserves_evidence_and_reraises_keyboard_interrupt(tmp_path, monkeypatch):
    root = applied_project(tmp_path)

    def fail_restore(project_root, old_root, transaction):
        project_root.rename(transaction / "failed-root")
        raise RuntimeError("restore failed")

    def interrupt_apply(self, tool, actor, status, details=None, approval_id=None):
        raise KeyboardInterrupt("interrupted")

    monkeypatch.setattr(PatchService, "_restore_root", fail_restore)
    monkeypatch.setattr(AuditLog, "record", interrupt_apply)

    with pytest.raises(KeyboardInterrupt):
        PatchService.apply(root, "agent_001", "approval_001")

    preserved = transaction_dirs(tmp_path)
    assert len(preserved) == 1
    assert (preserved[0] / "old-root").is_dir()
    assert (preserved[0] / "failed-root").is_dir()
    assert not root.exists()


def test_swap_restores_root_on_keyboard_interrupt(tmp_path, monkeypatch):
    root = tmp_path / "root"
    staging = tmp_path / "staging"
    transaction = tmp_path / "transaction"
    old_root = transaction / "old-root"
    root.mkdir()
    staging.mkdir()
    transaction.mkdir()
    (root / "old.txt").write_text("old", encoding="utf-8")
    (staging / "new.txt").write_text("new", encoding="utf-8")
    original_rename = Path.rename

    def interrupt_staging_rename(self, target):
        if self == staging:
            raise KeyboardInterrupt("interrupted")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", interrupt_staging_rename)

    with pytest.raises(KeyboardInterrupt):
        PatchService._swap(root, staging, old_root)

    assert (root / "old.txt").is_file()
    assert not old_root.exists()
    assert (staging / "new.txt").is_file()


def test_apply_delete_unlinks_symlink_without_deleting_target(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    target = root / "data" / "target.txt"
    link = root / "data" / "link.txt"
    target.write_text("target", encoding="utf-8")
    link.write_text("target", encoding="utf-8")
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "data" / "link.txt").unlink()
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    link.unlink()
    try:
        link.symlink_to("target.txt")
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    PatchService.apply(root, "agent_001", "approval_001")

    assert not link.exists()
    assert not link.is_symlink()
    assert target.read_text(encoding="utf-8") == "target"


def test_apply_preserves_preexisting_snapshot_when_generated_backup_id_collides(tmp_path, monkeypatch):
    root = applied_project(tmp_path)
    backup_id = "before_apply_agent_001_deadbeef"
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create(backup_id)
    marker = root / "snapshots" / backup_id / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    class FixedUUID:
        hex = "deadbeef" + "0" * 24

    monkeypatch.setattr("paleoast_agent.patches.uuid4", lambda: FixedUUID())

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "snapshot_exists"
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (root / "snapshots" / backup_id).is_dir()
    assert ProjectStore(root).load().manifest["revision"] == 1
