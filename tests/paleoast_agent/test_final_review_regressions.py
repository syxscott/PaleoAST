from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.artifacts import ArtifactService
from paleoast_agent.audit import AuditLog, audited_call
from paleoast_agent.errors import AgentError
from paleoast_agent.jobs import JobManager
from paleoast_agent.matrix_codec import decode_matrix, encode_matrix
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.job_worker_fixture import snapshot_marker_sleep_worker

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    return root


def make_snapshots(tmp_path: Path) -> Path:
    root = make_project(tmp_path)
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    snapshots.create_working_copy("base_001", "agent_001")
    return root


def submit_snapshot_worker(jobs: JobManager, snapshot_id: str, marker: Path) -> str:
    return jobs._submit(
        snapshot_marker_sleep_worker,
        (str(marker), "30"),
        None,
        working_snapshot_id=snapshot_id,
    )


def make_symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip(f"symlink creation is not permitted on this host: {link}")


def test_safe_json_write_does_not_follow_predictable_temp_symlink(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("unchanged", encoding="utf-8")
    temporary_link = root / "agent-bridge.json.tmp"
    make_symlink(temporary_link, outside)

    ProjectStore.write_json(root / "agent-bridge.json", {"token": "bridge-secret"})

    assert outside.read_text(encoding="utf-8") == "unchanged"
    assert not (root / "agent-bridge.json").is_symlink()
    assert json.loads((root / "agent-bridge.json").read_text(encoding="utf-8"))["token"] == "bridge-secret"


@pytest.mark.parametrize("directory_name", ["results", "figures"])
def test_analysis_rejects_symlinked_output_directory(tmp_path: Path, directory_name: str) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    outside = tmp_path / f"outside-{directory_name}"
    outside.mkdir()
    output_directory = work / directory_name
    shutil.rmtree(output_directory)
    make_symlink(output_directory, outside, directory=True)

    with pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "pca", {"n_components": 2})

    assert caught.value.code == "path_escape"
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(
    "relative",
    [
        "audit.jsonl",
        "Audit.JSONL",
        "agent-bridge.json",
        "snapshots/evil.txt",
        "patches/evil.json",
        ".paleoast/evil.json",
    ],
)
def test_patch_loader_rejects_root_infrastructure_paths(tmp_path: Path, relative: str) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    source = work / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("ATTACKER", encoding="utf-8")
    patch["changes"].append({"op": "add", "path": relative, "sha256": hashlib.sha256(b"ATTACKER").hexdigest()})
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "invalid_patch"


def test_patch_apply_rejects_hand_built_audit_overwrite(tmp_path: Path) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    (work / "audit.jsonl").write_text("ATTACKER-AUDIT\n", encoding="utf-8")
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch["changes"].append(
        {
            "op": "add",
            "path": "audit.jsonl",
            "sha256": hashlib.sha256(b"ATTACKER-AUDIT\n").hexdigest(),
        }
    )
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "invalid_patch"
    assert not (root / "audit.jsonl").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows filesystem aliases are platform-specific")
@pytest.mark.parametrize("relative", ["audit.jsonl.", "audit.jsonl ", "AUDIT.JSONL."])
def test_patch_validate_rejects_windows_protected_file_aliases(tmp_path: Path, relative: str) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    source = work / relative
    source.write_text("ATTACKER", encoding="utf-8")
    assert source.samefile(work / "audit.jsonl")
    patch["changes"].append({"op": "add", "path": relative, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "invalid_patch"


@pytest.mark.skipif(os.name != "nt", reason="Windows filesystem aliases are platform-specific")
def test_patch_apply_rejects_windows_audit_alias_without_overwriting(tmp_path: Path) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    source = work / "audit.jsonl."
    source.write_text("ATTACKER-AUDIT\n", encoding="utf-8")
    assert source.samefile(work / "audit.jsonl")
    patch["changes"].append(
        {
            "op": "add",
            "path": "audit.jsonl.",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    )
    ProjectStore.write_json(root / "patches" / "agent_001.json", patch)
    audit_path = root / "audit.jsonl"
    audit_path.write_text("ORIGINAL-AUDIT\n", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "invalid_patch"
    assert audit_path.read_text(encoding="utf-8") == "ORIGINAL-AUDIT\n"


def test_apply_rejects_content_changed_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"
    source = work / "results" / "run_001.json"
    source.write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    original_copy2 = shutil.copy2

    def tamper_then_copy(source_path, destination_path, *args, **kwargs):
        if Path(source_path) == source:
            source.write_text("TAMPERED-AFTER-VALIDATE", encoding="utf-8")
        return original_copy2(source_path, destination_path, *args, **kwargs)

    monkeypatch.setattr("paleoast_agent.patches.shutil.copy2", tamper_then_copy)

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "approval_001")

    assert caught.value.code == "patch_content_mismatch"
    assert not (root / "results" / "run_001.json").exists()
    assert ProjectStore(root).load().manifest["revision"] == 1


def test_apply_handles_directory_to_file_replacement(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    (root / "foo").mkdir()
    (root / "foo" / "bar").write_text("old", encoding="utf-8")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "foo" / "bar").unlink()
    (work / "foo").rmdir()
    (work / "foo").write_text("new", encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    assert (root / "foo").is_file()
    assert (root / "foo").read_text(encoding="utf-8") == "new"


def test_apply_handles_file_to_directory_replacement(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    (root / "foo").write_text("old", encoding="utf-8")
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "foo").unlink()
    (work / "foo").mkdir()
    (work / "foo" / "bar").write_text("new", encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    assert (root / "foo").is_dir()
    assert (root / "foo" / "bar").read_text(encoding="utf-8") == "new"


def test_snapshot_jobs_are_case_insensitive_within_one_manager(tmp_path: Path) -> None:
    root = make_snapshots(tmp_path)
    jobs = JobManager(root)
    try:
        first_job = submit_snapshot_worker(jobs, "agent_001", tmp_path / "first.started")
        assert first_job
        if os.name == "nt":
            with pytest.raises(AgentError) as caught:
                submit_snapshot_worker(jobs, "AGENT_001", tmp_path / "second.started")
            assert caught.value.code == "snapshot_busy"
        else:
            second_job = submit_snapshot_worker(jobs, "AGENT_001", tmp_path / "second.started")
            assert second_job
    finally:
        jobs.close()


def test_snapshot_jobs_are_exclusive_across_processes(tmp_path: Path) -> None:
    root = make_snapshots(tmp_path)
    marker = tmp_path / "child.started"
    script = """
import sys
import time
from pathlib import Path
from paleoast_agent.jobs import JobManager
from tests.paleoast_agent.job_worker_fixture import snapshot_marker_sleep_worker
jobs = JobManager(Path(sys.argv[1]))
jobs._submit(snapshot_marker_sleep_worker, (sys.argv[2], "30"), None, working_snapshot_id="agent_001")
time.sleep(30)
"""
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(root), str(marker)],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and time.monotonic() < deadline:
            if child.poll() is not None:
                stdout, stderr = child.communicate()
                pytest.fail(f"child exited before acquiring snapshot: {stdout} {stderr}")
            time.sleep(0.02)
        assert marker.exists(), "child did not acquire the snapshot lock"
        jobs = JobManager(root)
        try:
            with pytest.raises(AgentError) as caught:
                jobs._submit(
                    snapshot_marker_sleep_worker,
                    (str(tmp_path / "parent.started"), "30"),
                    None,
                    working_snapshot_id="agent_001",
                )
            assert caught.value.code == "snapshot_busy"
        finally:
            jobs.close()
    finally:
        child.terminate()
        try:
            child.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate(timeout=10)


def test_artifact_failure_leaves_failed_run_and_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_snapshots(tmp_path)
    work = root / "snapshots" / "agent_001"

    def fail_artifacts(*args, **kwargs):
        raise OSError("artifact disk full")

    monkeypatch.setattr(ArtifactService, "save", fail_artifacts)
    with pytest.raises((AgentError, OSError)):
        AnalysisService().run(work, "pca", {"n_components": 2})

    result_paths = list((work / "results").glob("*.json"))
    assert len(result_paths) == 1
    result = json.loads(result_paths[0].read_text(encoding="utf-8"))
    manifest = json.loads((work / "manifests" / f"{result['run_id']}.json").read_text(encoding="utf-8"))
    history = ProjectStore(work).load().manifest["history"]
    assert result["status"] == "failed"
    assert manifest["status"] == "failed"
    assert history[-1]["status"] == "failed"
    assert not list((work / "figures").glob("*"))


def test_audit_failure_does_not_turn_created_snapshot_into_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path)
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("paleoast_agent.audit")
    previous_level = logger.level
    handler = Capture(level=logging.WARNING)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:

        def fail_audit(*args, **kwargs):
            raise OSError("audit disk full")

        monkeypatch.setattr(AuditLog, "record", fail_audit)
        result = audited_call(
            root,
            "snapshot_create",
            "cli",
            SnapshotService(ProjectStore(root)).create,
            "base_001",
        )

        assert result["snapshot_id"] == "base_001"
        assert (root / "snapshots" / "base_001").is_dir()
        assert any(
            record.levelno == logging.WARNING
            and "Audit write failed for snapshot_create (succeeded): OSError" in record.getMessage()
            for record in records
        )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", True),
        ("name", 3),
        ("created_at", "not-a-timestamp"),
        ("updated_at", None),
        ("revision", 0),
        ("revision", True),
        ("revision", "1"),
        ("history", {}),
        ("history", [1]),
        ("current_state", {"matrix": 123}),
    ],
)
def test_project_loader_rejects_malformed_manifest_fields(tmp_path: Path, field: str, value: object) -> None:
    root = make_project(tmp_path)
    path = root / "project.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).load()

    assert caught.value.code in {"invalid_project", "unsupported_project_version"}


def test_matrix_decoder_requires_object_payload() -> None:
    with pytest.raises(AgentError) as caught:
        decode_matrix([])

    assert caught.value.code == "invalid_matrix"


def test_matrix_decoder_wraps_datamatrix_construction_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = encode_matrix(DataMatrix([[1.0]], col_labels=["x"]))

    def fail_construction(*args, **kwargs):
        raise ValueError("bad matrix")

    monkeypatch.setattr("paleoast_agent.matrix_codec.DataMatrix", fail_construction)
    with pytest.raises(AgentError) as caught:
        decode_matrix(payload)

    assert caught.value.code == "invalid_matrix"


def test_gui_cache_keys_survive_export_apply_and_restore(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    initial_results = {"pca_result": {"score": 1}, "bad/key": {"score": 2}}
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]), initial_results=initial_results)
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    PatchService.apply(root, "agent_001", "approval_001")

    restored = ProjectStore(root).load_results()
    assert restored["pca_result"] == {"score": 1}
    assert restored["bad/key"] == {"score": 2}
    assert restored["run_001"] == {"status": "succeeded"}
    assert "gui_pca_result" not in restored
