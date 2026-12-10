from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

import paleoast_agent.paths as paths_module
import paleoast_agent.snapshots as snapshots_module
from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.hashing import hash_file, hash_tree, is_hash_excluded
from paleoast_agent.jsoncodec import dumps_canonical, to_jsonable
from paleoast_agent.locking import SnapshotLock
from paleoast_agent.matrix_codec import encode_matrix
from paleoast_agent.patches import PatchService
from paleoast_agent.paths import append_no_follow, is_protected_project_path
from paleoast_agent.project import HASH_EXCLUDES, ProjectStore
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


def legacy_hash_tree(root: Path) -> str:
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if is_hash_excluded(relative, HASH_EXCLUDES) or not path.is_file():
            continue
        entries.append((relative.as_posix(), hash_file(path)))
    return hashlib.sha256(dumps_canonical(entries).encode("utf-8")).hexdigest()


def symlink_or_skip(link: Path, target: str, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")


def make_legacy_patch_project(tmp_path: Path) -> Path:
    root = make_project(tmp_path)
    target = root / "data" / "target.txt"
    target.write_text("target", encoding="utf-8")
    symlink_or_skip(root / "data" / "link.txt", "target.txt")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    base = root / "snapshots" / "base_001"
    base_hash = legacy_hash_tree(base)
    assert base_hash != snapshots.hash("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    result = work / "results" / "run_001.json"
    result.write_text('{"status":"succeeded"}', encoding="utf-8")
    patch = {
        "format": "paleoast_patch_v1",
        "patch_id": "agent_001",
        "base_snapshot_id": "base_001",
        "working_snapshot_id": "agent_001",
        "base_hash": base_hash,
        "input_hash": hash_file(work / "data" / "matrix.json"),
        "changes": [{"op": "add", "path": "results/run_001.json", "sha256": hash_file(result)}],
    }
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)
    return root


def make_legacy_applied_project(tmp_path: Path) -> Path:
    root = make_legacy_patch_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    backup_id = "legacy_backup"
    snapshots.create(backup_id)
    shutil.copy2(root / "snapshots" / "agent_001" / "results" / "run_001.json", root / "results" / "run_001.json")
    project = ProjectStore(root).load()
    project.manifest["revision"] = 2
    project.manifest["history"].append({"patch_id": "agent_001", "approval_id": "approval_001", "status": "applied"})
    ProjectStore(root).save(project)
    journal = {
        "patch_id": "agent_001",
        "approval_id": "approval_001",
        "backup_snapshot": backup_id,
        "backup_hash": legacy_hash_tree(root / "snapshots" / backup_id),
        "status": "applied",
    }
    write_journal(root, journal)
    return root


def read_journal(root: Path) -> dict:
    return json.loads((root / ".paleoast" / "apply-journal.json").read_text(encoding="utf-8"))


def write_journal(root: Path, journal: dict) -> None:
    ProjectStore.write_json(root / ".paleoast" / "apply-journal.json", journal)


@pytest.mark.parametrize(
    "relative",
    ["Audit.JSONL", "SNAPSHOTS/evil.txt", "Patches/evil.json", ".PALEOAST/evil.json", "AGENT-BRIDGE.JSON"],
)
def test_protected_root_paths_reject_case_aliases_on_posix(monkeypatch, relative):
    monkeypatch.setattr(paths_module, "os", SimpleNamespace(name="posix", path=posixpath))

    assert is_protected_project_path(relative) is True


def test_hash_tree_excludes_only_root_level_names(tmp_path):
    nested = tmp_path / "results" / "snapshots" / "keep.json"
    nested.parent.mkdir(parents=True)
    nested.write_text("first", encoding="utf-8")
    first = hash_tree(tmp_path, HASH_EXCLUDES)

    nested.write_text("second", encoding="utf-8")

    assert hash_tree(tmp_path, HASH_EXCLUDES) != first


def test_snapshot_retains_nested_directory_named_like_runtime_exclude(tmp_path):
    root = make_project(tmp_path)
    nested = root / "results" / "snapshots" / "keep.json"
    nested.parent.mkdir(parents=True)
    nested.write_text("keep", encoding="utf-8")

    SnapshotService(ProjectStore(root)).create("base_001")

    assert (root / "snapshots" / "base_001" / "results" / "snapshots" / "keep.json").read_text(
        encoding="utf-8"
    ) == "keep"


def test_rollback_rejects_nested_directory_changed_after_apply(tmp_path):
    root = make_project(tmp_path)
    live = root / "results" / "snapshots" / "keep.json"
    live.parent.mkdir(parents=True)
    live.write_text("before", encoding="utf-8")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "snapshots").mkdir(parents=True, exist_ok=True)
    (work / "results" / "snapshots" / "keep.json").write_text("after", encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    PatchService.apply(root, "agent_001", "approval_001")
    live.write_text("tampered", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "baseline_conflict"
    assert live.read_text(encoding="utf-8") == "tampered"


def test_append_no_follow_rejects_hardlink_without_writing(tmp_path):
    original = tmp_path / "original.bin"
    hardlink = tmp_path / "hardlink.bin"
    original.write_bytes(b"original")

    os.link(original, hardlink)

    with pytest.raises(AgentError) as caught:
        append_no_follow(hardlink, b"attacker")
    assert caught.value.code == "path_escape"
    assert original.read_bytes() == b"original"


def test_snapshot_lock_rejects_hardlinked_lock_file(tmp_path):
    root = make_project(tmp_path)
    lock = SnapshotLock(root, "agent_001")
    original = tmp_path / "original.lock"
    original.write_bytes(b"lock")
    os.link(original, lock.path)

    with pytest.raises(AgentError) as caught:
        lock.acquire()
    assert caught.value.code == "path_escape"
    assert original.read_bytes() == b"lock"


@pytest.mark.parametrize("operation", ["create", "create_working_copy"])
def test_concurrent_snapshot_creation_never_removes_winner(tmp_path, monkeypatch, operation):
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    if operation == "create_working_copy":
        snapshots.create("base_001")
    barrier = Barrier(2)
    original_copytree = shutil.copytree
    source_root = root if operation == "create" else root / "snapshots" / "base_001"

    def synchronized_copytree(source, destination, *args, **kwargs):
        if Path(source) == source_root:
            barrier.wait(timeout=10)
        return original_copytree(source, destination, *args, **kwargs)

    monkeypatch.setattr("paleoast_agent.snapshots.shutil.copytree", synchronized_copytree)

    def run():
        try:
            if operation == "create":
                return snapshots.create("same_001")
            return snapshots.create_working_copy("base_001", "same_001")
        except AgentError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _index: run(), range(2)))

    successes = [result for result in results if not isinstance(result, AgentError)]
    failures = [result for result in results if isinstance(result, AgentError)]
    assert len(successes) == 1, results
    assert [failure.code for failure in failures] == ["snapshot_exists"]
    assert (root / "snapshots" / "same_001" / "project.json").is_file()
    assert sorted(path.name for path in (root / "snapshots").iterdir()) == (
        ["base_001", "same_001"] if operation == "create_working_copy" else ["same_001"]
    )


def test_snapshot_hash_failure_does_not_publish_target(tmp_path, monkeypatch):
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))

    def fail_hash(*args, **kwargs):
        raise OSError("hash failed")

    monkeypatch.setattr("paleoast_agent.snapshots.hash_tree", fail_hash)

    with pytest.raises(OSError, match="hash failed"):
        snapshots.create("base_001")

    assert not (root / "snapshots" / "base_001").exists()
    assert list((root / "snapshots").iterdir()) == []


def test_apply_does_not_leave_backup_when_snapshot_hash_fails(tmp_path, monkeypatch):
    root = make_patch_project(tmp_path)
    original_hash_tree = snapshots_module.hash_tree

    def hash_or_fail(path, *args, **kwargs):
        if Path(path).name.startswith("before_apply_") or Path(path).parent.name.startswith(".before_apply_"):
            raise OSError("hash failed")
        return original_hash_tree(path, *args, **kwargs)

    monkeypatch.setattr(snapshots_module, "hash_tree", hash_or_fail)

    with pytest.raises(OSError, match="hash failed"):
        PatchService.apply(root, "agent_001", "approval_001")

    assert list((root / "snapshots").glob("before_apply_*")) == []


def test_to_jsonable_rejects_stringified_mapping_key_collision():
    with pytest.raises(AgentError) as caught:
        to_jsonable({1: "integer", "1": "string"})
    assert caught.value.code == "key_collision"


def test_canonical_json_rejects_nested_mapping_key_collision():
    with pytest.raises(AgentError) as caught:
        dumps_canonical({"nested": {1: "integer", "1": "string"}})
    assert caught.value.code == "key_collision"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", 123),
        ("row_labels", [1]),
        ("col_labels", [None]),
        ("row_labels", []),
        ("col_labels", ["x", "extra"]),
    ],
)
def test_encode_matrix_rejects_invalid_names_labels_and_shapes(field, value):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    if field == "name":
        matrix._name = value
    else:
        setattr(matrix, f"_{field}", value)

    with pytest.raises(AgentError) as caught:
        encode_matrix(matrix)
    assert caught.value.code == "invalid_matrix"


def test_project_create_rejects_matrix_that_would_decode_as_invalid(tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    matrix._name = 123

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).create(name="demo", matrix=matrix)
    assert caught.value.code == "invalid_matrix"
    assert not root.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows case-only rename and path aliases are platform-specific")
def test_windows_case_only_rename_is_a_valid_delete_add_pair(tmp_path, monkeypatch):
    root = make_project(tmp_path)
    (root / "notes.txt").write_text("notes", encoding="utf-8")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "notes.txt").rename(work / "NOTES.txt")

    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    assert {(change["op"], change["path"]) for change in patch["changes"]} == {
        ("delete", "notes.txt"),
        ("add", "NOTES.txt"),
    }
    assert PatchService.validate(root, "agent_001")["valid"] is True

    events = []
    original_remove = PatchService._remove_path
    original_copy = shutil.copy2

    def record_remove(path):
        if path.name.lower() == "notes.txt":
            events.append("delete")
        return original_remove(path)

    def record_copy(source, destination, **kwargs):
        if Path(destination).name.lower() == "notes.txt":
            events.append("add")
        return original_copy(source, destination, **kwargs)

    monkeypatch.setattr(PatchService, "_remove_path", staticmethod(record_remove))
    monkeypatch.setattr("paleoast_agent.patches.shutil.copy2", record_copy)
    PatchService.apply(root, "agent_001", "approval_001")

    assert "delete" in events and "add" in events
    assert events.index("delete") < events.index("add")
    assert "NOTES.txt" in os.listdir(root)
    assert "notes.txt" not in os.listdir(root)
    assert (root / "NOTES.txt").read_text(encoding="utf-8") == "notes"


def test_identical_delete_add_path_pair_remains_invalid(tmp_path):
    root = make_patch_project(tmp_path)
    patch_path = root / "patches" / "agent_001.json"
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    change = next(item for item in patch["changes"] if item["op"] == "add")
    patch["changes"].append({"op": "delete", "path": change["path"], "sha256": change["sha256"]})
    ProjectStore.write_json(patch_path, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")
    assert caught.value.code == "invalid_patch"


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("root_existed", [False, True])
def test_project_create_cleans_partial_root_on_base_exception(tmp_path, monkeypatch, exception_type, root_existed):
    root = tmp_path / "demo"
    if root_existed:
        root.mkdir()
    original_write = ProjectStore.write_json

    def interrupted_write(path, payload):
        if path.name == "matrix.json":
            raise exception_type("interrupted")
        return original_write(path, payload)

    monkeypatch.setattr(ProjectStore, "write_json", staticmethod(interrupted_write))

    with pytest.raises(exception_type):
        ProjectStore(root).create(name="demo", matrix=DataMatrix([[1.0]], col_labels=["x"]))

    assert not root.exists() or list(root.iterdir()) == []


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("operation", ["create", "create_working_copy"])
def test_snapshot_creation_cleans_partial_target_on_base_exception(tmp_path, monkeypatch, exception_type, operation):
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    if operation == "create_working_copy":
        snapshots.create("base_001")

    def interrupted_copytree(source, destination, **kwargs):
        Path(destination).mkdir(parents=True, exist_ok=True)
        (Path(destination) / "partial.txt").write_text("partial", encoding="utf-8")
        raise exception_type("interrupted")

    monkeypatch.setattr("paleoast_agent.snapshots.shutil.copytree", interrupted_copytree)
    with pytest.raises(exception_type):
        if operation == "create":
            snapshots.create("same_001")
        else:
            snapshots.create_working_copy("base_001", "same_001")

    assert not (root / "snapshots" / "same_001").exists()
    assert sorted(path.name for path in (root / "snapshots").iterdir()) == (
        ["base_001"] if operation == "create_working_copy" else []
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows 8.3 short names are platform-specific")
def test_windows_short_name_cannot_bypass_patch_load_protection(tmp_path):
    root = make_patch_project(tmp_path)
    if not (root / "SNAPSH~1").samefile(root / "snapshots"):
        pytest.skip("8.3 short names are disabled on this volume")
    patch_path = root / "patches" / "agent_001.json"
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    patch["changes"].append(
        {"op": "add", "path": "SNAPSH~1/base/results/run.json", "sha256": hashlib.sha256(b"attack").hexdigest()}
    )
    ProjectStore.write_json(patch_path, patch)

    with pytest.raises(AgentError) as caught:
        PatchService._load(root, "agent_001")
    assert caught.value.code == "invalid_patch"


@pytest.mark.skipif(os.name != "nt", reason="Windows 8.3 short names are platform-specific")
def test_windows_short_name_cannot_bypass_patch_validate_protection(tmp_path):
    root = make_patch_project(tmp_path)
    if not (root / "SNAPSH~1").samefile(root / "snapshots"):
        pytest.skip("8.3 short names are disabled on this volume")
    patch_path = root / "patches" / "agent_001.json"
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    patch["changes"].append(
        {"op": "add", "path": "SNAPSH~1/base/results/run.json", "sha256": hashlib.sha256(b"attack").hexdigest()}
    )
    ProjectStore.write_json(patch_path, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")
    assert caught.value.code == "invalid_patch"


@pytest.mark.skipif(os.name != "nt", reason="Windows 8.3 short names are platform-specific")
def test_windows_short_name_cannot_overwrite_snapshot_during_apply(tmp_path, monkeypatch):
    root = make_patch_project(tmp_path)
    if not (root / "SNAPSH~1").samefile(root / "snapshots"):
        pytest.skip("8.3 short names are disabled on this volume")
    source = root / "snapshots" / "agent_001" / "SNAPSH~1" / "base" / "results" / "run.json"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"attack")
    protected = root / "snapshots" / "base_001" / "results" / "run.json"
    protected.write_bytes(b"original")
    patch_path = root / "patches" / "agent_001.json"
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    patch["changes"].append({"op": "add", "path": "SNAPSH~1/base/results/run.json", "sha256": hash_file(source)})
    ProjectStore.write_json(patch_path, patch)
    monkeypatch.setattr(PatchService, "validate", staticmethod(lambda *args, **kwargs: {"valid": True}))

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")
    assert caught.value.code == "invalid_patch"
    assert protected.read_bytes() == b"original"


def test_patch_hash_matches_raw_patch_bytes_and_changes_with_content(tmp_path):
    root = make_patch_project(tmp_path)
    patch_path = root / "patches" / "agent_001.json"
    expected = hashlib.sha256(patch_path.read_bytes()).hexdigest()

    assert PatchService.patch_hash(root, "agent_001") == expected
    patch_path.write_bytes(patch_path.read_bytes() + b"\n")
    assert PatchService.patch_hash(root, "agent_001") != expected


def test_preview_includes_patch_hash(tmp_path):
    root = make_patch_project(tmp_path)

    preview = PatchService.preview(root, "agent_001")

    assert preview["patch_hash"] == PatchService.patch_hash(root, "agent_001")


def test_apply_with_current_expected_patch_hash_succeeds(tmp_path):
    root = make_patch_project(tmp_path)
    expected = PatchService.patch_hash(root, "agent_001")

    result = PatchService.apply(root, "agent_001", "approval_001", expected_patch_hash=expected)

    assert result["status"] == "applied"


def test_apply_rejects_stale_patch_hash_before_load(tmp_path, monkeypatch):
    root = make_patch_project(tmp_path)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("patch must not be loaded after approval became stale")

    monkeypatch.setattr(PatchService, "_load", staticmethod(unexpected_load))
    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001", expected_patch_hash="0" * 64)
    assert caught.value.code == "stale_approval"
    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / ".paleoast" / "apply-journal.json").exists()


def test_apply_rechecks_patch_hash_before_commit(tmp_path, monkeypatch):
    root = make_patch_project(tmp_path)
    expected = PatchService.patch_hash(root, "agent_001")
    original_validate = PatchService.validate
    validate_calls = 0

    def validate_then_change_patch(project_root, patch_id, current_hash=None):
        nonlocal validate_calls
        result = original_validate(project_root, patch_id, current_hash)
        validate_calls += 1
        if validate_calls == 1:
            patch_path = root / "patches" / "agent_001.json"
            patch_path.write_bytes(patch_path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(PatchService, "validate", staticmethod(validate_then_change_patch))
    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001", expected_patch_hash=expected)
    assert caught.value.code == "stale_approval"
    assert validate_calls == 2
    assert ProjectStore(root).load().manifest["revision"] == 1
    assert not (root / ".paleoast" / "apply-journal.json").exists()
    assert not list((root / "snapshots").glob("before_apply_*"))


def test_apply_journal_records_backup_snapshot_hash(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    journal = read_journal(root)
    backup_hash = SnapshotService(ProjectStore(root)).hash(journal["backup_snapshot"])
    assert journal["backup_hash"] == backup_hash


def test_new_patch_and_journal_record_hash_version(tmp_path):
    root = make_patch_project(tmp_path)
    patch = json.loads((root / "patches" / "agent_001.json").read_text(encoding="utf-8"))
    assert patch["hash_version"] == 2

    PatchService.apply(root, "agent_001", "approval_001")

    journal = read_journal(root)
    assert journal["hash_version"] == 2
    assert journal["post_apply_hash"] == ProjectStore(root).hash()


def test_legacy_patch_without_hash_version_validates_applies_and_rolls_back(tmp_path):
    root = make_legacy_patch_project(tmp_path)
    patch = json.loads((root / "patches" / "agent_001.json").read_text(encoding="utf-8"))
    assert "hash_version" not in patch

    assert PatchService.validate(root, "agent_001")["valid"] is True
    assert PatchService.apply(root, "agent_001", "approval_001")["status"] == "applied"
    journal = read_journal(root)
    assert journal["hash_version"] == 2
    assert journal["post_apply_hash"] == ProjectStore(root).hash()
    assert PatchService.rollback(root, "agent_001", "approval_002")["status"] == "rolled_back"
    assert not (root / "results" / "run_001.json").exists()


def test_legacy_journal_without_hash_version_rebuilds_legacy_post_apply_hash(tmp_path):
    root = make_legacy_applied_project(tmp_path)
    journal = read_journal(root)
    assert "hash_version" not in journal
    assert "post_apply_hash" not in journal

    result = PatchService.rollback(root, "agent_001", "approval_002")

    assert result["status"] == "rolled_back"
    assert not (root / "results" / "run_001.json").exists()


def test_rollback_without_expected_hash_allows_legacy_journal_without_backup_hash(tmp_path):
    root = make_legacy_applied_project(tmp_path)
    journal = read_journal(root)
    del journal["backup_hash"]
    write_journal(root, journal)

    result = PatchService.rollback(root, "agent_001", "approval_002")

    assert result["status"] == "rolled_back"
    assert not (root / "results" / "run_001.json").exists()


def test_rollback_rejects_tampered_backup_using_recorded_hash(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    journal = read_journal(root)
    backup_file = root / "snapshots" / journal["backup_snapshot"] / "project.json"
    backup_file.write_bytes(backup_file.read_bytes() + b"\n")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "stale_approval"
    assert caught.value.details["expected_hash"] == journal["backup_hash"]
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"
    assert (root / "results" / "run_001.json").is_file()


def test_rollback_with_expected_backup_hash_succeeds(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    expected = read_journal(root)["backup_hash"]

    result = PatchService.rollback(root, "agent_001", "approval_002", expected_backup_hash=expected)

    assert result["status"] == "rolled_back"
    assert not (root / "results" / "run_001.json").exists()


def test_rollback_rejects_stale_expected_backup_hash_without_changes(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002", expected_backup_hash="0" * 64)
    assert caught.value.code == "stale_approval"
    assert ProjectStore(root).load().manifest["revision"] == 2
    assert read_journal(root)["status"] == "applied"
    assert (root / "results" / "run_001.json").is_file()


def test_rollback_rejects_changed_backup_snapshot(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    journal = read_journal(root)
    backup_file = root / "snapshots" / journal["backup_snapshot"] / "project.json"
    backup_file.write_bytes(backup_file.read_bytes() + b"\n")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002", expected_backup_hash=journal["backup_hash"])
    assert caught.value.code == "stale_approval"
    assert ProjectStore(root).load().manifest["revision"] == 2


def test_rollback_with_expected_hash_fails_closed_for_legacy_journal(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    journal = read_journal(root)
    del journal["backup_hash"]
    write_journal(root, journal)

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002", expected_backup_hash="0" * 64)
    assert caught.value.code == "stale_approval"
    assert ProjectStore(root).load().manifest["revision"] == 2


def test_rollback_without_expected_hash_remains_compatible_with_legacy_journal(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    journal = read_journal(root)
    del journal["post_apply_hash"]
    write_journal(root, journal)

    result = PatchService.rollback(root, "agent_001", "approval_002")

    assert result["status"] == "rolled_back"


def test_rollback_rejects_changed_content_with_legacy_journal(tmp_path):
    root = make_patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    journal = read_journal(root)
    del journal["post_apply_hash"]
    write_journal(root, journal)
    (root / "results" / "run_001.json").write_text('{"status":"edited"}', encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.rollback(root, "agent_001", "approval_002")

    assert caught.value.code == "baseline_conflict"
    assert (root / "results" / "run_001.json").read_text(encoding="utf-8") == '{"status":"edited"}'
