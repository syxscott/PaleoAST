from __future__ import annotations

import json
import multiprocessing as mp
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
from paleoast_agent.jobs import JobManager
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from tests.paleoast_agent.job_worker_fixture import fail_worker, marker_sleep_worker, return_worker, sleep_worker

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
        job_id = jobs.submit_callable(marker_sleep_worker, str(log_path), 30, timeout_s=2.0)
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
