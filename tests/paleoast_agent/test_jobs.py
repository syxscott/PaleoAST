from __future__ import annotations

import json
import multiprocessing as mp
import queue
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.job_store import JobStore
from paleoast_agent.jobs import JobManager, _analysis_worker, _Job, _workflow_worker
from paleoast_agent.paths import normalized_path_key
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.figure_artifact_fixture import assert_figure_artifacts_not_blank, figure_artifact_plugin
from tests.paleoast_agent.job_worker_fixture import (
    fail_worker,
    final_result_then_sleep_worker,
    marker_sleep_worker,
    return_worker,
    sleep_worker,
    snapshot_marker_sleep_worker,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("error::ResourceWarning")


def project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    snapshots.create_working_copy("base_001", "agent_001")
    return root


@contextmanager
def job_manager(tmp_path: Path, max_workers: int = 2) -> Iterator[JobManager]:
    jobs = JobManager(project(tmp_path), max_workers=max_workers)
    try:
        yield jobs
    finally:
        jobs.close()


def wait_for(job_manager: JobManager, job_id: str, states: set[str], timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    status = job_manager.status(job_id)
    while time.monotonic() < deadline:
        if status["status"] in states:
            return status
        time.sleep(0.02)
        status = job_manager.status(job_id)
    raise AssertionError(f"job did not reach {states}: {status}")


def wait_for_message(job_manager: JobManager, job_id: str, message: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    status = job_manager.status(job_id)
    while time.monotonic() < deadline:
        if status["message"] == message:
            return status
        time.sleep(0.02)
        status = job_manager.status(job_id)
    raise AssertionError(f"job did not report {message!r}: {status}")


def wait_for_file(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.02)
    raise AssertionError(f"worker did not create {path}")


def wait_for_pending_result(jobs: JobManager, job_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with jobs._lock:
            pending = jobs._jobs[job_id].pending_result
        if pending is not None:
            return pending
        time.sleep(0.01)
    raise AssertionError(f"job did not publish a final result: {jobs.status(job_id)}")


def submit_snapshot_worker(jobs: JobManager, snapshot_id: str, marker: Path, seconds: float = 30.0) -> str:
    return jobs._submit(
        snapshot_marker_sleep_worker,
        (str(marker), seconds),
        None,
        working_snapshot_id=snapshot_id,
    )


def child_pids() -> set[int]:
    return {child.pid for child in mp.active_children()}


def assert_no_new_children(previous: set[int]) -> None:
    assert child_pids() <= previous


def test_job_succeeds_and_writes_run(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit("agent_001", "pca", {"n_components": 2})
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "succeeded"
        assert status["record"]["analysis"] == "pca"
        assert status["progress"] == 1.0
        assert status["message"] == "artifacts_finished"
        work = jobs.project_root / "snapshots" / "agent_001"
        run_id = status["record"]["run_id"]
        assert (work / "results" / f"{run_id}.json").is_file()
        assert (work / "manifests" / f"{run_id}.json").is_file()
        assert list((work / "figures").glob("*.png"))


def test_job_failure_is_not_success(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit("agent_001", "not_an_analysis", {})
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "analysis_not_found"
        assert status["record"] is None


def test_submit_failure_removes_persisted_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with job_manager(tmp_path) as jobs:

        def fail_submit(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("executor unavailable")

        monkeypatch.setattr(jobs._executor, "submit", fail_submit)

        with pytest.raises(AgentError) as caught:
            jobs.submit_callable(return_worker, 1)

        assert caught.value.code == "job_submit_failed"
        assert JobStore(jobs.project_root).list()["total"] == 0


def test_finish_persist_failure_keeps_state_consistent_and_releases_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with job_manager(tmp_path) as jobs:
        job = _Job(
            job_id="finish-failure",
            status="running",
            created_at=time.time(),
            started_at=time.time(),
            working_snapshot_id="agent_001",
        )
        job.started_monotonic = time.monotonic()
        jobs._store.create(job.job_id, {"status": "running", "created_at": job.created_at})
        jobs._jobs[job.job_id] = job
        snapshot_key = normalized_path_key(job.working_snapshot_id)
        jobs._active_snapshots.add(snapshot_key)

        class RecordingLock:
            released = False

            def release(self) -> None:
                self.released = True

        snapshot_lock = RecordingLock()
        job.snapshot_lock = snapshot_lock  # type: ignore[assignment]

        def fail_update(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(jobs._store, "update", fail_update)
            with pytest.raises(AgentError) as caught:
                jobs._finish(job, "succeeded", result={"value": 1})

            assert caught.value.code == "job_persist_failed"
            assert job.status == "running"
            assert jobs._store.get(job.job_id)["status"] == "running"
            assert snapshot_lock.released is True
            assert jobs._active_snapshots == set()
            with pytest.raises(AgentError) as status_error:
                jobs.status(job.job_id)
            assert status_error.value.code == "job_persist_failed"
            with pytest.raises(AgentError) as wait_error:
                jobs.wait(job.job_id, timeout_s=0.01)
            assert wait_error.value.code == "job_persist_failed"

        job.status = "cancelled"
        job.persistence_error = None


def test_job_timestamps_use_wall_clock_and_match_persisted_values(tmp_path: Path) -> None:
    before = time.time()
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(return_worker, 1)
        created_at = jobs.status(job_id)["created_at"]
        after_submit = time.time()
        status = wait_for(jobs, job_id, {"succeeded", "failed"})
        after_finish = time.time()

        assert before <= created_at <= after_submit
        assert status["started_at"] is not None
        assert status["finished_at"] is not None
        assert created_at <= status["started_at"] <= status["finished_at"] <= after_finish
        stored = JobStore(jobs.project_root).get(job_id)
        for field in ("created_at", "started_at", "finished_at"):
            assert stored[field] == status[field]


def test_timeout_uses_internal_monotonic_deadline(tmp_path: Path) -> None:
    class EmptyOutput:
        def get_nowait(self) -> dict[str, Any]:
            raise queue.Empty

        def get(self, timeout: float) -> dict[str, Any]:
            raise queue.Empty

    class OneTickProcess:
        calls = 0

        def is_alive(self) -> bool:
            self.calls += 1
            return self.calls == 1

        def join(self, timeout: float | None = None) -> None:
            return None

    with job_manager(tmp_path) as jobs:
        job = _Job(
            job_id="monotonic-timeout",
            status="running",
            started_at=time.time(),
            timeout_s=0.01,
            output=EmptyOutput(),
        )
        job.started_monotonic = time.monotonic() - 1.0

        outcome = jobs._supervise(job, OneTickProcess())

        assert outcome[0] == "failed"
        assert outcome[1] is not None
        assert outcome[1]["code"] == "job_timeout"


def test_running_job_can_be_cancelled(tmp_path: Path) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, job_id, {"running"})
        jobs.cancel(job_id)
        cancelled = wait_for(jobs, job_id, {"cancelled"})

        assert cancelled["status"] == "cancelled"
        assert cancelled["error"] is None
        assert_no_new_children(previous)


def test_job_timeout_terminates_worker(tmp_path: Path) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(sleep_worker, 30, timeout_s=0.2)
        status = wait_for(jobs, job_id, {"failed", "cancelled"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_timeout"
        assert_no_new_children(previous)


def test_progress_is_visible_and_quick_result_is_not_lost(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        progress_job = jobs.submit_callable(sleep_worker, 1.0)
        running = wait_for_message(jobs, progress_job, "callable_started")
        assert running["status"] == "running"
        assert running["progress"] == 0.0
        completed = wait_for(jobs, progress_job, {"succeeded", "failed"})
        assert completed["status"] == "succeeded"
        assert completed["result"] == {"slept": 1.0}
        assert completed["progress"] == 1.0
        assert completed["message"] == "callable_finished"

        job_ids = [jobs.submit_callable(return_worker, index) for index in range(4)]
        for index, job_id in enumerate(job_ids):
            status = wait_for(jobs, job_id, {"succeeded", "failed"})
            assert status["status"] == "succeeded"
            assert status["result"] == {"value": index}
            assert status["progress"] == 1.0
            assert status["message"] == "callable_finished"


@pytest.mark.parametrize(
    ("final_result", "expected_status"),
    [
        ({"status": "succeeded", "result": {"value": 7}}, "succeeded"),
        (
            {
                "status": "failed",
                "error": {
                    "code": "worker_reported_failure",
                    "message": "worker failed",
                    "details": {},
                    "retryable": False,
                    "traceback": None,
                },
            },
            "failed",
        ),
    ],
)
def test_final_result_survives_cancel_race(tmp_path: Path, final_result: dict[str, Any], expected_status: str) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs._submit(final_result_then_sleep_worker, (final_result, 30.0), None)
        wait_for_pending_result(jobs, job_id)

        jobs.cancel(job_id)
        status = wait_for(jobs, job_id, {"succeeded", "failed", "cancelled"})

        assert status["status"] == expected_status
        if expected_status == "succeeded":
            assert status["result"] == {"value": 7}
            assert status["error"] is None
        else:
            assert status["error"]["code"] == "worker_reported_failure"
        assert_no_new_children(previous)


def test_final_result_survives_close_race(tmp_path: Path) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs._submit(
            final_result_then_sleep_worker,
            ({"status": "succeeded", "result": {"value": 8}}, 30.0),
            None,
        )
        wait_for_pending_result(jobs, job_id)

        jobs.close()
        status = jobs.status(job_id)

        assert status["status"] == "succeeded"
        assert status["result"] == {"value": 8}
        assert status["error"] is None
        assert_no_new_children(previous)


def test_final_result_survives_timeout_race(tmp_path: Path) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs._submit(
            final_result_then_sleep_worker,
            ({"status": "succeeded", "result": {"value": 9}}, 30.0),
            2.0,
        )
        wait_for_pending_result(jobs, job_id)
        status = wait_for(jobs, job_id, {"succeeded", "failed", "cancelled"})

        assert status["status"] == "succeeded"
        assert status["result"] == {"value": 9}
        assert status["error"] is None
        assert_no_new_children(previous)


@pytest.mark.parametrize(
    ("final_result", "expected_status"),
    [
        ({"status": "succeeded", "result": {"value": 10}}, "succeeded"),
        (
            {
                "status": "failed",
                "error": {
                    "code": "late_worker_failure",
                    "message": "late failure",
                    "details": {},
                    "retryable": False,
                    "traceback": None,
                },
            },
            "failed",
        ),
    ],
)
def test_final_drain_result_overrides_job_no_result(
    tmp_path: Path,
    final_result: dict[str, Any],
    expected_status: str,
) -> None:
    class LateResultOutput:
        def __init__(self) -> None:
            self.calls = 0
            self.closed = False

        def get_nowait(self) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 2:
                return final_result
            raise queue.Empty

        def get(self, timeout: float) -> dict[str, Any]:
            raise queue.Empty

        def close(self) -> None:
            self.closed = True

        def join_thread(self) -> None:
            return None

    class FakeProcess:
        pid = None

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float | None = None) -> None:
            return None

        def close(self) -> None:
            return None

    class FakeContext:
        def __init__(self, output: LateResultOutput) -> None:
            self.output = output

        def Queue(self) -> LateResultOutput:
            return self.output

        def Process(self, target: Any, args: tuple[Any, ...]) -> FakeProcess:
            return FakeProcess()

    with job_manager(tmp_path) as jobs:
        output = LateResultOutput()
        jobs._context = FakeContext(output)
        job = _Job(job_id="late-result")
        jobs._store.create(job.job_id, {"created_at": time.time()})
        jobs._jobs[job.job_id] = job

        jobs._run(job, return_worker, ())
        status = jobs.status(job.job_id)

        assert status["status"] == expected_status
        if expected_status == "succeeded":
            assert status["result"] == {"value": 10}
            assert status["error"] is None
        else:
            assert status["error"]["code"] == "late_worker_failure"
        assert output.closed


def test_callable_failure_is_not_success(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(fail_worker)
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_failed"
        assert status["result"] is None


def test_process_start_failure_returns_typed_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_start(process: BaseProcess) -> None:
        raise OSError("spawn unavailable")

    monkeypatch.setattr(BaseProcess, "start", fail_start)
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(return_worker, 1)
        status = wait_for(jobs, job_id, {"failed", "cancelled"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_start_failed"
        assert status["result"] is None


def test_cleanup_failure_does_not_leave_job_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with job_manager(tmp_path) as jobs:
        original_cleanup = jobs._cleanup

        def fail_after_cleanup(job: object, process: object) -> None:
            original_cleanup(job, process)
            raise OSError("cleanup failed")

        monkeypatch.setattr(jobs, "_cleanup", fail_after_cleanup)
        job_id = jobs.submit_callable(return_worker, 1)
        status = wait_for(jobs, job_id, {"failed", "cancelled"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_failed"


def test_cancelling_queued_job_never_starts_process(tmp_path: Path) -> None:
    marker = tmp_path / "queued-worker.started"
    with job_manager(tmp_path, max_workers=1) as jobs:
        running_job = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, running_job, {"running"})
        queued_job = jobs.submit_callable(marker_sleep_worker, str(marker), 30)
        assert jobs.status(queued_job)["status"] == "queued"

        cancelled = jobs.cancel(queued_job)

        assert cancelled["status"] == "cancelled"
        assert cancelled["started_at"] is None
        assert cancelled["finished_at"] is not None
        assert not marker.exists()


def test_external_cancel_marker_cancels_queued_job_before_worker_starts(tmp_path: Path) -> None:
    marker = tmp_path / "externally-cancelled.started"
    with job_manager(tmp_path, max_workers=1) as jobs:
        blocker = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, blocker, {"running"})
        queued = jobs.submit_callable(marker_sleep_worker, str(marker), 30)
        assert jobs.status(queued)["status"] == "queued"

        JobStore(jobs.project_root).request_cancel(queued)
        cancelled = wait_for(jobs, queued, {"cancelled"}, timeout=2.0)

        assert cancelled["started_at"] is None
        assert not marker.exists()
        assert not (jobs.project_root / ".paleoast" / "jobs" / f"{queued}.cancel").exists()
        jobs.cancel(blocker)
        wait_for(jobs, blocker, {"cancelled"})


def test_run_consumes_queued_cancel_marker_before_process_start(tmp_path: Path) -> None:
    marker = tmp_path / "run-marker-cancelled.started"
    with job_manager(tmp_path, max_workers=1) as jobs:
        blocker = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, blocker, {"running"})
        jobs._watcher_stop.set()
        jobs._watcher.join(timeout=2.0)
        queued = jobs.submit_callable(marker_sleep_worker, str(marker), 30)

        JobStore(jobs.project_root).request_cancel(queued)
        jobs.cancel(blocker)
        cancelled = wait_for(jobs, queued, {"cancelled"}, timeout=3.0)

        assert cancelled["started_at"] is None
        assert not marker.exists()
        assert not (jobs.project_root / ".paleoast" / "jobs" / f"{queued}.cancel").exists()


def test_close_cleans_up_when_terminal_persist_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with job_manager(tmp_path) as jobs:
        job = _Job(job_id="close-failure", created_at=time.time())
        jobs._store.create(job.job_id, {"status": "queued", "created_at": job.created_at})
        jobs._jobs[job.job_id] = job

        def fail_update(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(jobs._store, "update", fail_update)

        with pytest.raises(AgentError) as caught:
            jobs.close()

        assert caught.value.code == "job_persist_failed"
        assert jobs._shutdown_complete is True
        assert jobs._active_snapshots == set()


def test_close_is_idempotent_and_cancels_active_work(tmp_path: Path) -> None:
    previous = child_pids()
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, job_id, {"running"})

        jobs.close()
        jobs.close()

        assert jobs.status(job_id)["status"] == "cancelled"
        assert_no_new_children(previous)
        with pytest.raises(AgentError) as caught:
            jobs.submit_callable(return_worker, 1)
        assert caught.value.code == "job_manager_closed"


def test_close_cancels_queued_jobs_without_starting_them(tmp_path: Path) -> None:
    marker = tmp_path / "closed-queued-worker.started"
    with job_manager(tmp_path, max_workers=1) as jobs:
        running_job = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, running_job, {"running"})
        queued_job = jobs.submit_callable(marker_sleep_worker, str(marker), 30)

        jobs.close()

        assert jobs.status(running_job)["status"] == "cancelled"
        assert jobs.status(queued_job)["status"] == "cancelled"
        assert jobs.status(queued_job)["started_at"] is None
        assert not marker.exists()


def test_timeout_preserves_written_log_and_leaves_no_child(tmp_path: Path) -> None:
    previous = child_pids()
    log_path = tmp_path / "timeout.log"
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(marker_sleep_worker, str(log_path), 30, timeout_s=10.0)
        wait_for_file(log_path)
        status = wait_for(jobs, job_id, {"failed", "cancelled"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_timeout"
        assert log_path.read_text(encoding="utf-8") == "started\n"
        assert_no_new_children(previous)


def test_cancellation_preserves_written_log_and_leaves_no_child(tmp_path: Path) -> None:
    previous = child_pids()
    log_path = tmp_path / "cancelled.log"
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(marker_sleep_worker, str(log_path), 30)
        wait_for_file(log_path)
        jobs.cancel(job_id)
        status = wait_for(jobs, job_id, {"cancelled"})

        assert status["status"] == "cancelled"
        assert log_path.read_text(encoding="utf-8") == "started\n"
        assert_no_new_children(previous)


def test_workflow_success_returns_records(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_workflow(
            "agent_001",
            [
                {"analysis": "pca", "params": {"n_components": 1}},
                {"analysis": "pca", "params": {"n_components": 2}},
            ],
        )
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "succeeded"
        assert [record["analysis"] for record in status["records"]] == ["pca", "pca"]
        assert all(record["status"] == "succeeded" for record in status["records"])


def test_workflow_failure_preserves_completed_step_artifacts(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_workflow(
            "agent_001",
            [
                {"analysis": "pca", "params": {"n_components": 1, "method": "covariance"}},
                {"analysis": "pca", "params": {"n_components": 1, "method": "invalid"}},
            ],
        )
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "failed"
        assert status["error"]["code"] == "analysis_failed"
        work = jobs.project_root / "snapshots" / "agent_001"
        results = [json.loads(path.read_text(encoding="utf-8")) for path in (work / "results").glob("*.json")]
        assert sorted(record["status"] for record in results) == ["failed", "succeeded"]
        assert len(list((work / "results").glob("*.log"))) == 1
        succeeded = next(record for record in results if record["status"] == "succeeded")
        assert (work / "manifests" / f"{succeeded['run_id']}.json").is_file()
        assert list((work / "figures").glob(f"{succeeded['run_id']}_*.png"))


def test_snapshot_busy_rejects_second_running_job(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        marker = tmp_path / "snapshot-running.started"
        first_job = submit_snapshot_worker(jobs, "agent_001", marker)
        wait_for_file(marker)

        with pytest.raises(AgentError) as caught:
            jobs.submit("agent_001", "pca", {"n_components": 1})

        assert caught.value.code == "snapshot_busy"
        jobs.cancel(first_job)
        wait_for(jobs, first_job, {"cancelled"})


def test_snapshot_busy_rejects_second_queued_job(tmp_path: Path) -> None:
    with job_manager(tmp_path, max_workers=1) as jobs:
        blocker = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, blocker, {"running"})
        first_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        assert jobs.status(first_job)["status"] == "queued"

        with pytest.raises(AgentError) as caught:
            jobs.submit_workflow("agent_001", [{"analysis": "pca", "params": {"n_components": 1}}])

        assert caught.value.code == "snapshot_busy"
        jobs.cancel(first_job)
        jobs.cancel(blocker)


def test_snapshot_released_after_completion(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        first_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        wait_for(jobs, first_job, {"succeeded"})

        second_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        status = wait_for(jobs, second_job, {"succeeded", "failed"})

        assert status["status"] == "succeeded"


def test_snapshot_released_after_failure(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        first_job = jobs.submit("agent_001", "not_an_analysis", {})
        wait_for(jobs, first_job, {"failed"})

        second_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        status = wait_for(jobs, second_job, {"succeeded", "failed"})

        assert status["status"] == "succeeded"


def test_snapshot_released_after_cancel(tmp_path: Path) -> None:
    with job_manager(tmp_path, max_workers=1) as jobs:
        blocker = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, blocker, {"running"})
        first_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        jobs.cancel(first_job)
        wait_for(jobs, first_job, {"cancelled"})
        jobs.cancel(blocker)
        wait_for(jobs, blocker, {"cancelled"})

        second_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        status = wait_for(jobs, second_job, {"succeeded", "failed"})

        assert status["status"] == "succeeded"


def test_snapshot_released_after_start_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_start(process: BaseProcess) -> None:
        raise OSError("spawn unavailable")

    with job_manager(tmp_path) as jobs:
        with monkeypatch.context() as patch:
            patch.setattr(BaseProcess, "start", fail_start)
            first_job = jobs.submit("agent_001", "pca", {"n_components": 1})
            wait_for(jobs, first_job, {"failed"})

        second_job = jobs.submit("agent_001", "pca", {"n_components": 1})
        status = wait_for(jobs, second_job, {"succeeded", "failed"})

        assert status["status"] == "succeeded"


def test_snapshot_released_after_close(tmp_path: Path) -> None:
    with job_manager(tmp_path, max_workers=1) as jobs:
        blocker = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, blocker, {"running"})
        first_job = jobs.submit("agent_001", "pca", {"n_components": 1})

        jobs.close()

        assert jobs.status(blocker)["status"] == "cancelled"
        assert jobs.status(first_job)["status"] == "cancelled"
        assert jobs._active_snapshots == set()


def test_different_snapshots_run_concurrently(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        SnapshotService(ProjectStore(jobs.project_root)).create_working_copy("base_001", "agent_002")
        first_marker = tmp_path / "snapshot-one.started"
        second_marker = tmp_path / "snapshot-two.started"
        first_job = submit_snapshot_worker(jobs, "agent_001", first_marker)
        second_job = submit_snapshot_worker(jobs, "agent_002", second_marker)

        wait_for_file(first_marker)
        wait_for_file(second_marker)
        assert jobs.status(first_job)["status"] == "running"
        assert jobs.status(second_job)["status"] == "running"

        jobs.cancel(first_job)
        jobs.cancel(second_job)
        wait_for(jobs, first_job, {"cancelled"})
        wait_for(jobs, second_job, {"cancelled"})


@pytest.mark.parametrize("recover_interrupted", [True, False])
def test_manager_initialization_does_not_pollute_empty_root(tmp_path: Path, recover_interrupted: bool) -> None:
    root = tmp_path / "empty"
    root.mkdir()

    with JobManager(root, recover_interrupted=recover_interrupted):
        assert list(root.iterdir()) == []

    assert list(root.iterdir()) == []


def test_manager_initialized_on_empty_root_can_submit_after_project_creation(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()

    with JobManager(root) as jobs:
        assert list(root.iterdir()) == []
        ProjectStore(root).create(
            name="demo",
            matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
        )

        job_id = jobs.submit_callable(return_worker, 7)
        status = wait_for(jobs, job_id, {"succeeded", "failed"})

        assert status["status"] == "succeeded"
        assert status["result"] == {"value": 7}


@pytest.mark.parametrize("max_workers", [0, -1, 1.5, True])
def test_invalid_max_workers_returns_typed_error(tmp_path: Path, max_workers: object) -> None:
    with pytest.raises(AgentError) as caught:
        JobManager(tmp_path / "demo", max_workers=max_workers)
    assert caught.value.code == "invalid_max_workers"


@pytest.mark.parametrize("timeout_s", [0, -0.1, float("nan"), float("inf"), "1", True, 10**1000])
def test_invalid_timeout_returns_typed_error(tmp_path: Path, timeout_s: object) -> None:
    with job_manager(tmp_path) as jobs:
        with pytest.raises(AgentError) as caught:
            jobs.submit_callable(return_worker, 1, timeout_s=timeout_s)
        assert caught.value.code == "invalid_timeout"


def test_unknown_job_returns_typed_error(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        with pytest.raises(AgentError) as status_error:
            jobs.status("missing")
        with pytest.raises(AgentError) as cancel_error:
            jobs.cancel("missing")
        assert status_error.value.code == "job_not_found"
        assert cancel_error.value.code == "job_not_found"


def test_jobs_import_is_qt_free_in_fresh_process() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import sys

            import paleoast_agent.jobs

            qt_modules = sorted(
                name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
            )
            assert not qt_modules, qt_modules
            assert "models.state_manager" not in sys.modules
            assert "utils.event_bus" not in sys.modules
            """),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr


class RecordingOutput:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def put(self, item: dict[str, Any]) -> None:
        self.items.append(item)

    def close(self) -> None:
        pass

    def join_thread(self) -> None:
        pass


def test_analysis_worker_saves_figure_artifacts_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = project(tmp_path)
    output = RecordingOutput()

    with figure_artifact_plugin(monkeypatch) as plugin:
        _analysis_worker(str(root), "agent_001", plugin.analysis, {}, None, output)

    result = output.items[-1]
    assert result["status"] == "succeeded"
    record = result["record"]
    work = root / "snapshots" / "agent_001"
    assert_figure_artifacts_not_blank(work, record["run_id"])
    assert len(plugin.save_calls) == 1


def test_workflow_worker_saves_figure_artifacts_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = project(tmp_path)
    output = RecordingOutput()

    with figure_artifact_plugin(monkeypatch) as plugin:
        _workflow_worker(str(root), "agent_001", [{"analysis": plugin.analysis, "params": {}}], None, output)

    result = output.items[-1]
    assert result["status"] == "succeeded"
    record = result["records"][0]
    work = root / "snapshots" / "agent_001"
    assert_figure_artifacts_not_blank(work, record["run_id"])
    assert len(plugin.save_calls) == 1


def test_job_status_is_persisted(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(return_worker, 7)
        status = wait_for(jobs, job_id, {"succeeded", "failed"})
        assert status["status"] == "succeeded"

        stored = JobStore(jobs.project_root).get(job_id)
        assert stored["status"] == "succeeded"
        assert stored["result"] == {"value": 7}


def test_stale_running_job_is_marked_interrupted(tmp_path: Path) -> None:
    root = project(tmp_path)
    JobStore(root).create("stale", {"status": "running", "created_at": time.time()})

    with JobManager(root) as jobs:
        status = jobs.status("stale")
        assert status["status"] == "failed"
        assert status["error"]["code"] == "job_interrupted"


def test_recovery_does_not_interrupt_job_owned_by_live_manager(tmp_path: Path) -> None:
    root = project(tmp_path)
    with JobManager(root) as first:
        job_id = first.submit_callable(sleep_worker, 30)
        wait_for(first, job_id, {"running"})

        with JobManager(root) as second:
            assert second.status(job_id)["status"] == "running"
            assert JobStore(root).get(job_id)["status"] == "running"

        assert first.status(job_id)["status"] == "running"
        first.cancel(job_id)
        wait_for(first, job_id, {"cancelled"})


def test_recovery_false_preserves_active_records(tmp_path: Path) -> None:
    root = project(tmp_path)
    JobStore(root).create("active", {"status": "running", "created_at": time.time()})

    with JobManager(root, recover_interrupted=False) as jobs:
        assert jobs.status("active")["status"] == "running"


def test_job_list_uses_persisted_pagination(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        first = jobs.submit_callable(return_worker, 1)
        second = jobs.submit_callable(return_worker, 2)
        wait_for(jobs, first, {"succeeded", "failed"})
        wait_for(jobs, second, {"succeeded", "failed"})

        page = jobs.list(limit=1)
        assert page["total"] == 2
        assert len(page["items"]) == 1
        assert page["next_offset"] == 1


def test_external_cancel_marker_is_consumed(tmp_path: Path) -> None:
    with job_manager(tmp_path) as jobs:
        job_id = jobs.submit_callable(sleep_worker, 30)
        wait_for(jobs, job_id, {"running"})
        JobStore(jobs.project_root).request_cancel(job_id)

        status = wait_for(jobs, job_id, {"cancelled"})
        assert status["status"] == "cancelled"
