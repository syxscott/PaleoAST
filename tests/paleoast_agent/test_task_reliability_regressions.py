from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent import jobs as jobs_module
from paleoast_agent import locking as locking_module
from paleoast_agent.cli import main
from paleoast_agent.errors import AgentError
from paleoast_agent.job_store import JobStore
from paleoast_agent.jobs import JobManager, _analysis_worker, _locked_snapshot_worker
from paleoast_agent.locking import SnapshotLock, project_activity
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.job_worker_fixture import sleep_worker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ERROR_KEYS = {"code", "message", "details", "retryable", "traceback"}


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    snapshots = SnapshotService(ProjectStore(root))
    snapshots.create("base_001")
    snapshots.create_working_copy("base_001", "agent_001")
    return root


def _wait_for_path(path: Path, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {path}")


def _wait_for_running(manager: JobManager, job_id: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if manager.status(job_id)["status"] == "running":
            return
        time.sleep(0.02)
    raise AssertionError(f"Job did not start: {manager.status(job_id)}")


def test_callable_job_holds_project_activity_lock(tmp_path: Path) -> None:
    root = _project(tmp_path)
    with JobManager(root) as manager:
        job_id = manager.submit_callable(sleep_worker, 1.0)
        _wait_for_running(manager, job_id)
        with pytest.raises(AgentError) as caught, project_activity(root, exclusive=True):
            pass
        assert caught.value.code == "snapshot_busy"
        assert manager.wait(job_id)["status"] == "succeeded"

    with project_activity(root, exclusive=True):
        pass


class _Record:
    def to_dict(self) -> dict[str, Any]:
        return {"run_id": "blocked", "status": "succeeded"}


def _blocking_analysis_worker(project_root: str, snapshot_id: str, marker_path: str, output: Any) -> None:
    from paleoast_agent.analysis import AnalysisService

    def blocking_run(self, working_root, analysis, params, seed, lock_held=True):
        Path(marker_path).write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        time.sleep(30.0)
        return _Record()

    AnalysisService.run = blocking_run
    _analysis_worker(project_root, snapshot_id, "pca", {}, None, output)


def _handoff_marker_worker(project_root: str, snapshot_id: str, marker_path: str, output: Any) -> None:
    Path(marker_path).write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    time.sleep(30.0)
    output.put({"status": "succeeded", "result": {"pid": os.getpid()}})


def _probed_locked_snapshot_worker(*args: Any, **kwargs: Any) -> None:
    Path(os.environ["PALEOAST_HANDOFF_PROBE_PATH"]).write_text(str(os.getpid()), encoding="utf-8")
    _locked_snapshot_worker(*args, **kwargs)


def _crash_manager_after_process_start(project_root: str, marker_path: str, ready_path: str) -> None:
    import threading
    from multiprocessing.synchronize import Event

    def block_handoff(event: Event) -> None:
        threading.Event().wait()

    Event.set = block_handoff
    manager = JobManager(Path(project_root), recover_interrupted=False)
    jobs_module._locked_snapshot_worker = _probed_locked_snapshot_worker
    manager._submit(
        _handoff_marker_worker,
        (project_root, "agent_001", marker_path),
        None,
        working_snapshot_id="agent_001",
    )
    _wait_for_path(Path(ready_path))
    os._exit(0)


def _crash_manager(project_root: str, marker_path: str, ready_path: str) -> None:
    manager = JobManager(Path(project_root), recover_interrupted=False)
    job_id = manager._submit(
        _blocking_analysis_worker,
        (project_root, "agent_001", marker_path),
        None,
        working_snapshot_id="agent_001",
    )
    _wait_for_path(Path(marker_path))
    Path(ready_path).write_text(job_id, encoding="utf-8")
    os._exit(0)


def _pid_is_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def _terminate_pid(pid: int) -> None:
    if os.name != "nt":
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        return

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x0001 | 0x00100000, False, pid)
    if not handle:
        return
    try:
        kernel32.TerminateProcess(handle, 1)
        kernel32.WaitForSingleObject(handle, 5000)
    finally:
        kernel32.CloseHandle(handle)


def _stop_orphan(project_root: Path, pid: int) -> None:
    _terminate_pid(pid)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            lock = SnapshotLock(project_root, "agent_001")
            lock.acquire()
            lock.release()
            return
        except AgentError as exc:
            if exc.code != "snapshot_busy":
                raise
        time.sleep(0.02)
    raise AssertionError(f"Orphan worker {pid} did not release the snapshot lock")


def test_orphan_worker_keeps_snapshot_locked_after_manager_crash(tmp_path: Path) -> None:
    root = _project(tmp_path)
    marker = tmp_path / "orphan.started"
    ready = tmp_path / "manager.ready"
    log_path = tmp_path / "crash.log"
    command = [
        sys.executable,
        "-c",
        textwrap.dedent(
            """
            import sys
            from tests.paleoast_agent.test_task_reliability_regressions import _crash_manager
            _crash_manager(sys.argv[1], sys.argv[2], sys.argv[3])
            """
        ),
        str(root),
        str(marker),
        str(ready),
    ]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for_path(ready)
        completed.wait(timeout=20)
        assert completed.returncode == 0, log_path.read_text(encoding="utf-8")
        worker_pid = json.loads(marker.read_text(encoding="utf-8"))["pid"]
        assert _pid_is_alive(worker_pid)

        with JobManager(root, recover_interrupted=False) as replacement:
            with pytest.raises(AgentError) as caught:
                replacement.submit("agent_001", "pca", {"n_components": 1})
            assert caught.value.code == "snapshot_busy"
    finally:
        if completed.poll() is None:
            completed.kill()
            completed.wait(timeout=10)
        if marker.is_file():
            _stop_orphan(root, json.loads(marker.read_text(encoding="utf-8"))["pid"])


def test_worker_acquires_snapshot_after_manager_dies_during_handoff(tmp_path: Path) -> None:
    root = _project(tmp_path)
    marker = tmp_path / "handoff.started"
    ready = tmp_path / "handoff.ready"
    handoff_path = SnapshotLock(root, "agent_001").path.with_suffix(".handoff")
    log_path = tmp_path / "handoff-crash.log"
    command = [
        sys.executable,
        "-c",
        textwrap.dedent(
            """
            import sys
            from tests.paleoast_agent.test_task_reliability_regressions import _crash_manager_after_process_start
            _crash_manager_after_process_start(sys.argv[1], sys.argv[2], sys.argv[3])
            """
        ),
        str(root),
        str(marker),
        str(ready),
    ]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PALEOAST_HANDOFF_PROBE_PATH"] = str(ready)
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for_path(ready)
        _wait_for_path(handoff_path, timeout=5.0)
        assert int(handoff_path.read_text(encoding="ascii")) == int(ready.read_text(encoding="ascii"))
        completed.wait(timeout=20)
        assert completed.returncode == 0, log_path.read_text(encoding="utf-8")
        _wait_for_path(marker, timeout=10.0)
        assert _pid_is_alive(json.loads(marker.read_text(encoding="utf-8"))["pid"])
        assert not handoff_path.exists()
    finally:
        if completed.poll() is None:
            completed.kill()
            completed.wait(timeout=10)
        if ready.is_file():
            _stop_orphan(root, int(ready.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("error_type", "expected_type"),
    [(OSError, AgentError), (PermissionError, AgentError), (KeyboardInterrupt, KeyboardInterrupt)],
)
def test_submit_lock_failure_always_releases_project_activity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
    expected_type: type[BaseException],
) -> None:
    root = _project(tmp_path)

    def fail_acquire(self: SnapshotLock) -> None:
        raise error_type("injected snapshot lock acquisition failure")

    monkeypatch.setattr(SnapshotLock, "acquire", fail_acquire)
    with JobManager(root, recover_interrupted=False) as manager:
        with pytest.raises(expected_type) as caught:
            manager.submit("agent_001", "pca", {})
        if expected_type is AgentError:
            assert caught.value.code == "job_submit_failed"
        assert manager.list()["total"] == 0
        with project_activity(root, exclusive=True):
            pass


@pytest.mark.parametrize("stage", ["create", "executor_submit"])
@pytest.mark.parametrize(
    ("error_type", "expected_type"),
    [(OSError, AgentError), (KeyboardInterrupt, KeyboardInterrupt), (SystemExit, SystemExit)],
)
def test_submit_persistence_or_executor_failure_releases_locks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    error_type: type[BaseException],
    expected_type: type[BaseException],
) -> None:
    root = _project(tmp_path)
    injected = error_type(f"injected {stage} failure")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise injected

    with JobManager(root, recover_interrupted=False) as manager:
        if stage == "create":
            monkeypatch.setattr(manager._store, "create", fail)
        else:
            monkeypatch.setattr(manager._executor, "submit", fail)

        with pytest.raises(expected_type) as caught:
            manager.submit("agent_001", "pca", {})

        if expected_type is AgentError:
            assert caught.value.code == "job_submit_failed"
        else:
            assert caught.value is injected
        assert manager.list()["total"] == 0
        assert manager._active_snapshots == set()
        with project_activity(root, exclusive=True):
            pass
        lock = SnapshotLock(root, "agent_001")
        lock.acquire()
        lock.release()


def test_legacy_lock_files_fail_closed(tmp_path: Path) -> None:
    root = _project(tmp_path)
    legacy_directory = root / ".paleoast" / "locks"
    legacy_directory.mkdir(parents=True)
    (legacy_directory / "legacy.lock").write_bytes(b"\0")

    with pytest.raises(AgentError) as caught:
        SnapshotLock(root, "agent_001")

    assert caught.value.code == "snapshot_busy"
    message = str(caught.value).lower()
    assert "legacy" in message
    assert "upgrade" in message
    assert not (root.parent / ".paleoast-locks").exists()


def test_empty_legacy_lock_directory_does_not_block_new_locks(tmp_path: Path) -> None:
    root = _project(tmp_path)
    (root / ".paleoast" / "locks").mkdir(parents=True)

    with SnapshotLock(root, "agent_001"):
        pass


def test_lock_root_environment_override_uses_stable_external_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    configured = tmp_path / "shared-locks"
    monkeypatch.setenv("PALEOAST_LOCK_ROOT", str(configured))

    lock = SnapshotLock(root, "agent_001")

    assert lock.path.parent == configured.resolve()
    assert configured.is_dir()
    assert not (root.parent / ".paleoast-locks").exists()


@pytest.mark.parametrize("configured", ["relative-locks", "", "inside-project"])
def test_lock_root_environment_rejects_unstable_or_internal_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: str
) -> None:
    root = _project(tmp_path)
    value = str(root / "locks") if configured == "inside-project" else configured
    monkeypatch.setenv("PALEOAST_LOCK_ROOT", value)

    with pytest.raises(AgentError) as caught:
        SnapshotLock(root, "agent_001")

    assert caught.value.code == "invalid_lock_root"
    assert "PALEOAST_LOCK_ROOT" in str(caught.value)


def test_lock_directory_io_error_points_to_configurable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _project(tmp_path)
    default_directory = root.parent / ".paleoast-locks"
    original_mkdir = Path.mkdir

    def fail_default_directory(self: Path, *args: Any, **kwargs: Any) -> None:
        if Path(self) == default_directory:
            raise PermissionError("parent directory is read-only")
        original_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_default_directory)

    with pytest.raises(AgentError) as caught:
        SnapshotLock(root, "agent_001")

    assert "PALEOAST_LOCK_ROOT" in str(caught.value)


class _RecordingOutput:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def put(self, item: dict[str, Any]) -> None:
        self.items.append(item)

    def close(self) -> None:
        pass

    def join_thread(self) -> None:
        pass


class _ReadyEvent:
    def wait(self, timeout: float | None = None) -> bool:
        return True


def _handoff_worker_process(project_root: str, start: Any, acquired_path: str, release: Any) -> None:
    if not start.wait(10.0):
        raise RuntimeError("handoff worker was not started")
    lock = SnapshotLock(Path(project_root), "agent_001")
    lock.acquire()
    try:
        Path(acquired_path).write_text(str(os.getpid()), encoding="ascii")
        if not release.wait(10.0):
            raise RuntimeError("handoff worker was not released")
    finally:
        lock.release()


def _snapshot_competitor_process(project_root: str, start: Any, result_path: str) -> None:
    if not start.wait(10.0):
        raise RuntimeError("snapshot competitor was not started")
    try:
        with SnapshotLock(Path(project_root), "agent_001"):
            pass
    except BaseException as exc:
        result = {"code": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
    else:
        result = {"acquired": True}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")


def _snapshot_competitor_after_check_process(project_root: str, checked: Any, resume: Any, result_path: str) -> None:
    original_check = locking_module._check_handoff

    def delayed_check(path: Path) -> None:
        original_check(path)
        if path.suffix == ".handoff":
            checked.set()
            if not resume.wait(10.0):
                raise RuntimeError("competitor was not resumed")

    locking_module._check_handoff = delayed_check
    try:
        with SnapshotLock(Path(project_root), "agent_001"):
            pass
    except BaseException as exc:
        result = {"code": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
    else:
        result = {"acquired": True}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")


def test_handoff_marker_blocks_competitor_that_passed_first_check(tmp_path: Path) -> None:
    root = _project(tmp_path)
    context = mp.get_context("spawn")
    checked = context.Event()
    resume = context.Event()
    result_path = tmp_path / "handoff-race-competitor.json"
    competitor = context.Process(
        target=_snapshot_competitor_after_check_process,
        args=(str(root), checked, resume, str(result_path)),
    )
    parent_lock = SnapshotLock(root, "agent_001")
    handoff_path = parent_lock.path.with_suffix(".handoff")
    competitor.start()
    try:
        parent_lock.acquire()
        assert checked.wait(10.0)
        handoff_path.write_text(str(os.getpid()), encoding="ascii")
        parent_lock.release()
        resume.set()
        _wait_for_path(result_path, timeout=10.0)
        assert json.loads(result_path.read_text(encoding="utf-8")).get("code") == "snapshot_busy"
    finally:
        resume.set()
        parent_lock.release()
        handoff_path.unlink(missing_ok=True)
        if competitor.is_alive():
            competitor.terminate()
        competitor.join(timeout=10.0)
        if competitor.is_alive():
            competitor.kill()
            competitor.join(timeout=10.0)
        competitor.close()


def test_handoff_marker_blocks_competitor_after_parent_unlock(tmp_path: Path) -> None:
    root = _project(tmp_path)
    context = mp.get_context("spawn")
    worker_start = context.Event()
    worker_release = context.Event()
    competitor_start = context.Event()
    acquired_path = tmp_path / "handoff-worker.acquired"
    competitor_result = tmp_path / "handoff-competitor.json"
    worker = context.Process(
        target=_handoff_worker_process,
        args=(str(root), worker_start, str(acquired_path), worker_release),
    )
    competitor = context.Process(
        target=_snapshot_competitor_process,
        args=(str(root), competitor_start, str(competitor_result)),
    )
    worker.start()
    competitor.start()
    parent_lock = SnapshotLock(root, "agent_001")
    handoff_path = parent_lock.path.with_suffix(".handoff")
    try:
        parent_lock.acquire()
        handoff_path.write_text(str(worker.pid), encoding="ascii")
        parent_lock.release()

        competitor_start.set()
        _wait_for_path(competitor_result, timeout=10.0)
        assert json.loads(competitor_result.read_text(encoding="utf-8")).get("code") == "snapshot_busy"
        with pytest.raises(AgentError) as caught, project_activity(root, exclusive=True):
            pass
        assert caught.value.code == "snapshot_busy"

        worker_start.set()
        _wait_for_path(acquired_path, timeout=10.0)
        assert not handoff_path.exists()
    finally:
        parent_lock.release()
        worker_start.set()
        worker_release.set()
        competitor_start.set()
        for process in (worker, competitor):
            if process.is_alive():
                process.terminate()
            process.join(timeout=10.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=10.0)
            process.close()


def test_worker_retries_snapshot_busy_during_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _project(tmp_path)

    class RetryingLock:
        attempts = 0

        def __init__(self, project_root: Path, snapshot_id: str) -> None:
            pass

        def acquire(self) -> None:
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise AgentError("snapshot_busy", "Snapshot already has an active job")

        def release(self) -> None:
            pass

        def __enter__(self) -> RetryingLock:
            self.acquire()
            return self

        def __exit__(self, exception_type: Any, exception: Any, traceback: Any) -> None:
            self.release()

    monkeypatch.setattr(jobs_module, "SnapshotLock", RetryingLock)
    output = _RecordingOutput()

    def target(result_output: Any) -> None:
        result_output.put({"status": "succeeded", "result": {"ok": True}})

    _locked_snapshot_worker(str(root), "agent_001", target, (), _ReadyEvent(), output)

    assert RetryingLock.attempts == 2
    assert output.items[-1] == {"status": "succeeded", "result": {"ok": True}}


@pytest.mark.parametrize("error", [PermissionError("denied"), AgentError("snapshot_busy", "busy")])
def test_worker_reports_lock_acquisition_failure_as_structured_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    root = _project(tmp_path)
    monkeypatch.setattr(jobs_module, "_SNAPSHOT_LOCK_TIMEOUT_S", 0.0, raising=False)

    class FailingLock:
        def __init__(self, project_root: Path, snapshot_id: str) -> None:
            pass

        def acquire(self) -> None:
            raise error

        def release(self) -> None:
            pass

        def __enter__(self) -> FailingLock:
            self.acquire()
            return self

        def __exit__(self, exception_type: Any, exception: Any, traceback: Any) -> None:
            self.release()

    monkeypatch.setattr(jobs_module, "SnapshotLock", FailingLock)
    output = _RecordingOutput()

    _locked_snapshot_worker(str(root), "agent_001", lambda result_output: None, (), _ReadyEvent(), output)

    result = output.items[-1]
    assert result["status"] == "failed"
    assert set(result["error"]) == ERROR_KEYS
    assert result["error"]["code"] == ("snapshot_busy" if isinstance(error, AgentError) else "job_failed")


def test_retention_failure_restores_records_and_cancel_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path, max_records=2)
    for index in range(2):
        job_id = f"old_{index}"
        store.create(job_id, {"status": "succeeded", "created_at": float(index + 1)})
        store.request_cancel(job_id)
    store.max_records = 1

    original_unlink = Path.unlink

    def fail_second_marker(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.name == "old_1.cancel":
            raise OSError("injected cancellation marker deletion failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_second_marker)

    with pytest.raises(AgentError) as caught:
        store.create("new", {"status": "queued", "created_at": 3.0})

    assert caught.value.code == "job_store_io_error"
    for index in range(2):
        job_id = f"old_{index}"
        assert store.get(job_id)["status"] == "succeeded"
        assert (tmp_path / ".paleoast" / "jobs" / f"{job_id}.cancel").is_file()
    with pytest.raises(AgentError) as missing:
        store.get("new")
    assert missing.value.code == "job_not_found"


def test_retention_recovery_restores_backup_and_discards_partial_staging(tmp_path: Path) -> None:
    store = JobStore(tmp_path, max_records=1)
    store.create("old", {"status": "succeeded", "created_at": 1.0})
    jobs_root = tmp_path / ".paleoast" / "jobs"
    record_path = jobs_root / "old.json"
    backup_root = jobs_root / ".prune-crashed"
    backup_root.mkdir()
    (backup_root / "old.json").write_bytes(record_path.read_bytes())
    (backup_root / ".old.json.partial.tmp").write_text("partial", encoding="utf-8")
    record_path.unlink()

    assert store.get("old")["status"] == "succeeded"
    assert not backup_root.exists()
    assert not (jobs_root / ".old.json.partial.tmp").exists()


def test_job_list_missing_project_root_returns_typed_error_without_creating_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "missing"

    exit_code = main(["job", "list", "--root", str(root)])

    assert exit_code == 2
    streams = capsys.readouterr()
    assert streams.out == ""
    error = json.loads(streams.err)
    assert set(error) == ERROR_KEYS
    assert error["code"] == "project_not_found"
    assert not root.exists()


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed_is_rejected_before_job_creation(tmp_path: Path, seed: Any) -> None:
    root = _project(tmp_path)
    with JobManager(root, recover_interrupted=False) as manager:
        with pytest.raises(AgentError) as caught:
            manager.submit("agent_001", "pca", {"n_components": 1}, seed=seed)
        assert caught.value.code == "invalid_seed"
        assert manager.list()["total"] == 0


def test_invalid_workflow_seed_is_rejected_before_job_creation(tmp_path: Path) -> None:
    root = _project(tmp_path)
    with JobManager(root, recover_interrupted=False) as manager:
        with pytest.raises(AgentError) as caught:
            manager.submit_workflow("agent_001", [{"analysis": "pca", "params": {}}], seed=-1)
        assert caught.value.code == "invalid_seed"
        assert manager.list()["total"] == 0


def test_cli_invalid_seed_uses_argument_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _project(tmp_path)

    exit_code = main(
        [
            "analysis",
            "run",
            "--root",
            str(root),
            "--work",
            "agent_001",
            "--analysis",
            "pca",
            "--seed",
            "-1",
        ]
    )

    assert exit_code == 2
    streams = capsys.readouterr()
    assert streams.out == ""
    error = json.loads(streams.err)
    assert error["code"] == "invalid_seed"
    assert error["retryable"] is False


def test_interrupted_job_error_has_complete_contract(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("queued", {"status": "queued", "created_at": 1.0})
    store.create("running", {"status": "running", "created_at": 2.0, "error": {"code": "old"}})

    assert store.mark_interrupted() == 2

    for job_id in ("queued", "running"):
        error = store.get(job_id)["error"]
        assert set(error) == ERROR_KEYS
        assert error["code"] == "job_interrupted"
        assert error["message"]
        assert isinstance(error["details"], dict)
        assert error["retryable"] is True
        assert error["traceback"] is None


def test_cli_audit_write_failure_keeps_stderr_empty(tmp_path: Path) -> None:
    root = _project(tmp_path)
    script = textwrap.dedent(
        """
        import sys
        from paleoast_agent.audit import AuditLog
        from paleoast_agent.cli import main

        def fail_record(*args, **kwargs):
            raise OSError("audit unavailable")

        AuditLog.record = fail_record
        raise SystemExit(main(["project", "inspect", "--root", sys.argv[1]]))
        """
    )
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    completed = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["name"] == "demo"


@pytest.mark.parametrize("action", ["status", "list"])
@pytest.mark.parametrize("contents", ["{not json", json.dumps({"job_id": "other", "created_at": 1.0})])
def test_corrupt_job_record_uses_invalid_job_record_argument_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], action: str, contents: str
) -> None:
    root = _project(tmp_path)
    path = root / ".paleoast" / "jobs" / "job-1.json"
    path.parent.mkdir(parents=True)
    path.write_text(contents, encoding="utf-8")
    arguments = ["job", action, "--root", str(root)]
    if action == "status":
        arguments.extend(["--id", "job-1"])

    exit_code = main(arguments)

    assert exit_code == 2
    streams = capsys.readouterr()
    assert streams.out == ""
    error = json.loads(streams.err)
    assert error["code"] == "invalid_job_record"


def test_cli_wait_timeout_is_retryable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _project(tmp_path)
    JobStore(root).create("job-1", {"status": "running", "created_at": 1.0})

    exit_code = main(["job", "wait", "--root", str(root), "--id", "job-1", "--timeout", "0.01"])

    assert exit_code == 1
    streams = capsys.readouterr()
    assert streams.out == ""
    error = json.loads(streams.err)
    assert error["code"] == "job_wait_timeout"
    assert error["retryable"] is True
    assert error["details"] == {"job_id": "job-1", "timeout_s": 0.01}


def test_manager_wait_timeout_is_retryable(tmp_path: Path) -> None:
    root = _project(tmp_path)
    with JobManager(root, recover_interrupted=False) as manager:
        job_id = manager.submit_callable(sleep_worker, 30.0)
        _wait_for_running(manager, job_id)
        with pytest.raises(AgentError) as caught:
            manager.wait(job_id, timeout_s=0.01)
        assert caught.value.code == "job_wait_timeout"
        assert caught.value.retryable is True
        assert caught.value.details == {"job_id": job_id, "timeout_s": 0.01}
        manager.cancel(job_id)
