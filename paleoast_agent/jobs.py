from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analysis import AnalysisService
from .errors import AgentError
from .job_store import JobOwnerLock, JobStore
from .locking import ProjectActivityLock, SnapshotLock, _process_is_alive
from .paths import normalized_path_key
from .project import ProjectStore
from .snapshots import checked_identifier

_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
_FINAL_RESULT_DRAIN_S = 0.2
_SNAPSHOT_HANDOFF_TIMEOUT_S = 30.0
_SNAPSHOT_LOCK_TIMEOUT_S = 30.0
_SNAPSHOT_LOCK_RETRY_S = 0.05


def _error_payload(exc: BaseException) -> dict[str, Any]:
    to_dict = getattr(exc, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return {
        "code": "job_failed",
        "message": str(exc),
        "details": {},
        "retryable": False,
        "traceback": None,
    }


def _job_error(code: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "details": {},
        "retryable": retryable,
        "traceback": None,
    }


def _validated_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise AgentError("invalid_seed", "seed must be an integer between 0 and 2**32 - 1")
    return seed


def _analysis_worker(
    project_root: str,
    working_snapshot_id: str,
    analysis: str,
    params: dict[str, Any],
    seed: int | None,
    output: Any,
) -> None:
    try:
        snapshot_id = checked_identifier(working_snapshot_id)
        working_root = ProjectStore(Path(project_root)).root / "snapshots" / snapshot_id
        output.put({"type": "progress", "value": 0.1, "message": "analysis_started"})
        record = AnalysisService().run(working_root, analysis, params, seed, lock_held=True)
        output.put({"type": "progress", "value": 0.8, "message": "analysis_finished"})
        output.put({"type": "progress", "value": 1.0, "message": "artifacts_finished"})
        output.put({"status": "succeeded", "record": record.to_dict()})
    except Exception as exc:
        output.put({"status": "failed", "error": _error_payload(exc)})
    finally:
        output.close()
        output.join_thread()


def _workflow_worker(
    project_root: str,
    working_snapshot_id: str,
    steps: list[dict[str, Any]],
    seed: int | None,
    output: Any,
) -> None:
    records: list[dict[str, Any]] = []
    try:
        snapshot_id = checked_identifier(working_snapshot_id)
        working_root = ProjectStore(Path(project_root)).root / "snapshots" / snapshot_id

        def collect_record(record: Any) -> None:
            records.append(record.to_dict())
            output.put(
                {
                    "type": "progress",
                    "value": len(records) / max(len(steps), 1),
                    "message": "workflow_step_finished",
                }
            )

        AnalysisService().run_workflow(working_root, steps, seed, on_record=collect_record, lock_held=True)
        output.put({"status": "succeeded", "records": records})
    except Exception as exc:
        output.put({"status": "failed", "error": _error_payload(exc), "records": records})
    finally:
        output.close()
        output.join_thread()


def _callable_worker(func: Callable[..., dict[str, Any]], args: tuple[Any, ...], output: Any) -> None:
    try:
        output.put({"type": "progress", "value": 0.0, "message": "callable_started"})
        result = func(*args)
        output.put({"type": "progress", "value": 1.0, "message": "callable_finished"})
        output.put({"status": "succeeded", "result": result})
    except Exception as exc:
        output.put({"status": "failed", "error": _error_payload(exc)})
    finally:
        output.close()
        output.join_thread()


def _wait_for_snapshot_handoff(ready: Any) -> None:
    parent_pid = os.getppid()
    deadline = time.monotonic() + _SNAPSHOT_HANDOFF_TIMEOUT_S
    while not ready.wait(timeout=_SNAPSHOT_LOCK_RETRY_S):
        if not _process_is_alive(parent_pid) or time.monotonic() >= deadline:
            return


def _acquire_snapshot_lock(lock: SnapshotLock) -> None:
    deadline = time.monotonic() + _SNAPSHOT_LOCK_TIMEOUT_S
    while True:
        try:
            lock.acquire()
            return
        except AgentError as exc:
            if exc.code != "snapshot_busy" or time.monotonic() >= deadline:
                raise
            time.sleep(_SNAPSHOT_LOCK_RETRY_S)


def _locked_snapshot_worker(
    project_root: str,
    snapshot_id: str,
    process_target: Callable[..., None],
    process_args: tuple[Any, ...],
    ready: Any,
    output: Any,
) -> None:
    try:
        _wait_for_snapshot_handoff(ready)
        lock = SnapshotLock(Path(project_root), snapshot_id)
        _acquire_snapshot_lock(lock)
    except BaseException as exc:
        output.put({"status": "failed", "error": _error_payload(exc)})
        output.close()
        output.join_thread()
        return
    try:
        process_target(*process_args, output)
    finally:
        lock.release()


@dataclass
class _Job:
    job_id: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    started_monotonic: float | None = field(default_factory=time.monotonic)
    finished_at: float | None = None
    timeout_s: float | None = None
    working_snapshot_id: str | None = None
    future: Future | None = None
    process: Any = None
    output: Any = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    progress: float | None = None
    message: str | None = None
    pending_result: dict[str, Any] | None = None
    snapshot_lock: SnapshotLock | None = None
    activity_lock: ProjectActivityLock | None = None
    persistence_error: AgentError | None = None


class JobManager:
    """Manage spawn-based jobs with cross-process snapshot exclusivity."""

    def __init__(self, project_root: Path, max_workers: int = 2, *, recover_interrupted: bool = True) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise AgentError("invalid_max_workers", "max_workers must be an integer greater than or equal to 1")
        self.project_root = Path(project_root).resolve()
        self._context = mp.get_context("spawn")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="paleoast-agent-job")
        self._store = JobStore(self.project_root)
        self._jobs: dict[str, _Job] = {}
        self._active_snapshots: set[str] = set()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._closed = False
        self._shutdown_complete = False
        self._instance_id = uuid.uuid4().hex
        self._owner_lock = JobOwnerLock(self.project_root, self._instance_id)
        try:
            if recover_interrupted:
                self._store.mark_interrupted()
        except BaseException:
            self._owner_lock.release()
            self._executor.shutdown(wait=False, cancel_futures=True)
            raise
        self._watcher_stop = threading.Event()
        self._watcher = threading.Thread(
            target=self._watch_cancel_markers,
            name="paleoast-agent-job-cancel",
            daemon=True,
        )
        self._watcher.start()

    def submit(
        self,
        working_snapshot_id: str,
        analysis: str,
        params: dict[str, Any],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> str:
        seed = self._validated_seed(seed)
        return self._submit(
            _analysis_worker,
            (str(self.project_root), working_snapshot_id, analysis, params, seed),
            timeout_s,
            working_snapshot_id=working_snapshot_id,
        )

    def submit_workflow(
        self,
        working_snapshot_id: str,
        steps: list[dict[str, Any]],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> str:
        seed = self._validated_seed(seed)
        return self._submit(
            _workflow_worker,
            (str(self.project_root), working_snapshot_id, steps, seed),
            timeout_s,
            working_snapshot_id=working_snapshot_id,
        )

    def submit_callable(
        self,
        func: Callable[..., dict[str, Any]],
        *args: Any,
        timeout_s: float | None = None,
    ) -> str:
        """Submit trusted code for internal testing; never expose this through MCP or CLI."""
        return self._submit(_callable_worker, (func, args), timeout_s)

    @staticmethod
    def _validated_timeout(timeout_s: float | None) -> float | None:
        if timeout_s is None:
            return None
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise AgentError("invalid_timeout", "timeout_s must be a positive finite number")
        try:
            normalized = float(timeout_s)
        except (OverflowError, TypeError, ValueError) as exc:
            raise AgentError("invalid_timeout", "timeout_s must be a positive finite number") from exc
        if not math.isfinite(normalized) or normalized <= 0:
            raise AgentError("invalid_timeout", "timeout_s must be a positive finite number")
        return normalized

    @staticmethod
    def _validated_seed(seed: int | None) -> int | None:
        return _validated_seed(seed)

    def _submit(
        self,
        process_target: Callable[..., None],
        process_args: tuple[Any, ...],
        timeout_s: float | None,
        *,
        working_snapshot_id: str | None = None,
    ) -> str:
        timeout_s = self._validated_timeout(timeout_s)
        if working_snapshot_id is not None:
            checked_identifier(working_snapshot_id)
        snapshot_key = normalized_path_key(working_snapshot_id) if working_snapshot_id is not None else None
        job_id = uuid.uuid4().hex
        job = _Job(job_id=job_id, timeout_s=timeout_s, working_snapshot_id=working_snapshot_id)
        with self._lock:
            if self._closed:
                raise AgentError("job_manager_closed", "Job manager is closed")
            if snapshot_key is not None and snapshot_key in self._active_snapshots:
                raise AgentError("snapshot_busy", f"Snapshot already has an active job: {working_snapshot_id}")
            try:
                self._owner_lock.acquire()
            except AgentError as exc:
                raise AgentError("job_submit_failed", str(exc)) from exc
            job.activity_lock = ProjectActivityLock(self.project_root)
            try:
                job.activity_lock.acquire(exclusive=False)
                if working_snapshot_id is not None:
                    job.snapshot_lock = SnapshotLock(self.project_root, working_snapshot_id)
                    job.snapshot_lock.acquire()
            except BaseException as exc:
                if job.snapshot_lock is not None:
                    try:
                        job.snapshot_lock.release()
                    except OSError as release_exc:
                        exc.add_note(f"Failed to release snapshot lock: {release_exc}")
                    job.snapshot_lock = None
                if job.activity_lock is not None:
                    try:
                        job.activity_lock.release()
                    except OSError as release_exc:
                        exc.add_note(f"Failed to release project activity lock: {release_exc}")
                    job.activity_lock = None
                if isinstance(exc, AgentError) and exc.code == "snapshot_busy":
                    raise
                if isinstance(exc, Exception):
                    raise AgentError("job_submit_failed", str(exc)) from exc
                raise
            record_created = False
            try:
                self._store.create(
                    job_id,
                    {
                        "status": "queued",
                        "created_at": job.created_at,
                        "owner_pid": os.getpid(),
                        "owner_instance_id": self._instance_id,
                        "working_snapshot_id": working_snapshot_id,
                        "timeout_s": timeout_s,
                    },
                )
                record_created = True
                self._jobs[job_id] = job
                if snapshot_key is not None:
                    self._active_snapshots.add(snapshot_key)
                job.future = self._executor.submit(self._run, job, process_target, process_args)
            except BaseException as exc:
                self._jobs.pop(job_id, None)
                if record_created:
                    try:
                        self._store.delete(job_id)
                    except BaseException as cleanup_exc:
                        exc.add_note(f"Failed to remove persisted job {job_id}: {cleanup_exc}")
                if snapshot_key is not None:
                    self._active_snapshots.discard(snapshot_key)
                if job.snapshot_lock is not None:
                    try:
                        job.snapshot_lock.release()
                    except OSError as release_exc:
                        exc.add_note(f"Failed to release snapshot lock: {release_exc}")
                    job.snapshot_lock = None
                if job.activity_lock is not None:
                    try:
                        job.activity_lock.release()
                    except OSError as release_exc:
                        exc.add_note(f"Failed to release project activity lock: {release_exc}")
                    job.activity_lock = None
                if isinstance(exc, Exception):
                    raise AgentError("job_submit_failed", str(exc)) from exc
                raise
        return job_id

    def _run(self, job: _Job, process_target: Callable[..., None], process_args: tuple[Any, ...]) -> None:
        process = None
        outcome: tuple[str, dict[str, Any] | None, dict[str, Any] | None] | None = None
        try:
            with self._lock:
                if job.status in _TERMINAL_STATES or job.cancel_event.is_set():
                    return
                if self._store.consume_cancel(job.job_id):
                    job.cancel_event.set()
                    self._finish(job, "cancelled")
                    return
                started_at = time.time()
                started_monotonic = time.monotonic()
                if self._store.update(job.job_id, status="running", started_at=started_at) is False:
                    self._adopt_terminal(job)
                    return
                job.status = "running"
                job.started_at = started_at
                job.started_monotonic = started_monotonic
                self._condition.notify_all()
            job.output = self._context.Queue()
            snapshot_ready = self._context.Event() if job.working_snapshot_id is not None else None
            if job.working_snapshot_id is not None:
                wrapped_target = _locked_snapshot_worker
                process_args = (
                    str(self.project_root),
                    job.working_snapshot_id,
                    process_target,
                    process_args,
                    snapshot_ready,
                )
                process_target = wrapped_target
            process = self._context.Process(target=process_target, args=(*process_args, job.output))
            with self._lock:
                job.process = process
            if job.cancel_event.is_set() or self._store.consume_cancel(job.job_id):
                job.cancel_event.set()
                outcome = ("cancelled", None, None)
            else:
                try:
                    process.start()
                except Exception as exc:
                    outcome = ("failed", _job_error("job_start_failed", str(exc)), None)
                else:
                    if snapshot_ready is not None:
                        if job.snapshot_lock is None or process.pid is None:
                            raise AgentError("job_start_failed", "Snapshot worker did not receive a handoff lock")
                        job.snapshot_lock.create_handoff(process.pid)
                    try:
                        if snapshot_ready is not None:
                            snapshot_ready.set()
                    finally:
                        if job.snapshot_lock is not None:
                            job.snapshot_lock.release()
                    outcome = self._supervise(job, process)
        except Exception as exc:
            outcome = ("failed", _error_payload(exc), None)
        finally:
            cleanup_error: Exception | None = None
            try:
                self._drain_progress(job)
            except Exception as exc:
                cleanup_error = exc
            if (
                job.pending_result is None
                and outcome is not None
                and (outcome[0] == "cancelled" or (outcome[1] or {}).get("code") in {"job_timeout", "job_no_result"})
            ):
                try:
                    self._drain_progress(job, timeout=_FINAL_RESULT_DRAIN_S)
                except Exception as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
            if job.pending_result is not None and outcome is not None:
                if outcome[0] == "cancelled" or (outcome[1] or {}).get("code") in {"job_timeout", "job_no_result"}:
                    outcome = self._result_outcome(job.pending_result)
            try:
                self._cleanup(job, process)
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
            if cleanup_error is not None and (outcome is None or outcome[0] == "succeeded"):
                outcome = ("failed", _error_payload(cleanup_error), outcome[2] if outcome is not None else None)
            if outcome is not None:
                self._finish(job, *outcome)

    def _supervise(
        self,
        job: _Job,
        process: Any,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        while process.is_alive():
            self._drain_progress(job)
            if job.pending_result is not None:
                return self._result_outcome(job.pending_result)
            if self._store.consume_cancel(job.job_id):
                job.cancel_event.set()
            if job.cancel_event.is_set():
                self._drain_progress(job, timeout=_FINAL_RESULT_DRAIN_S)
                if job.pending_result is not None:
                    return self._result_outcome(job.pending_result)
                return "cancelled", None, None
            if (
                job.timeout_s is not None
                and job.started_monotonic is not None
                and time.monotonic() - job.started_monotonic > job.timeout_s
            ):
                self._drain_progress(job, timeout=_FINAL_RESULT_DRAIN_S)
                if job.pending_result is not None:
                    return self._result_outcome(job.pending_result)
                return "failed", _job_error("job_timeout", "Job timed out", retryable=True), None
            job.cancel_event.wait(0.02)
        process.join(timeout=5)
        self._drain_progress(job)
        result = job.pending_result
        if result is None:
            try:
                result = job.output.get(timeout=1)
            except queue.Empty:
                if job.cancel_event.is_set():
                    return "cancelled", None, None
                return "failed", _job_error("job_no_result", "Worker exited without a result"), None
        return self._result_outcome(result)

    @staticmethod
    def _result_outcome(result: dict[str, Any]) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        if result.get("status") == "succeeded":
            return "succeeded", None, result
        return "failed", result.get("error") or _job_error("job_failed", "Worker failed"), result

    def _drain_progress(self, job: _Job, timeout: float = 0.0) -> None:
        output = job.output
        if output is None:
            return
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            try:
                item = output.get_nowait()
            except queue.Empty:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                try:
                    item = output.get(timeout=remaining)
                except queue.Empty:
                    return
            if item.get("type") == "progress":
                with self._lock:
                    job.progress = float(item["value"])
                    job.message = str(item.get("message", ""))
                    self._store.update(job.job_id, progress=job.progress, message=job.message)
            else:
                with self._lock:
                    job.pending_result = item
                return

    @staticmethod
    def _stop_process(process: Any) -> None:
        if process is None or process.pid is None:
            return
        try:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        except (OSError, ValueError):
            pass

    def _cleanup(self, job: _Job, process: Any) -> None:
        self._stop_process(process)
        if process is not None:
            try:
                process.close()
            except (OSError, ValueError):
                pass
        output = job.output
        if output is not None:
            try:
                output.close()
                output.join_thread()
            except (OSError, ValueError):
                pass
        with self._lock:
            job.process = None
            job.output = None

    def _release_snapshot(self, job: _Job) -> None:
        if job.working_snapshot_id is not None:
            self._active_snapshots.discard(normalized_path_key(job.working_snapshot_id))
        if job.snapshot_lock is not None:
            snapshot_lock = job.snapshot_lock
            job.snapshot_lock = None
            try:
                snapshot_lock.release()
            except OSError:
                pass
        if job.activity_lock is not None:
            activity_lock = job.activity_lock
            job.activity_lock = None
            try:
                activity_lock.release()
            except OSError:
                pass

    def _consume_cancel_marker(self, job: _Job) -> None:
        try:
            self._store.consume_cancel(job.job_id)
        except AgentError:
            pass

    def _adopt_terminal(self, job: _Job) -> None:
        stored = self._store.get(job.job_id)
        status = stored.get("status")
        if status not in _TERMINAL_STATES:
            raise AgentError("job_state_conflict", f"Job is not terminal in persistent storage: {job.job_id}")
        job.status = status
        job.error = stored.get("error")
        job.result = {key: stored[key] for key in ("record", "records", "result") if key in stored}
        job.progress = stored.get("progress")
        job.message = stored.get("message")
        job.finished_at = stored.get("finished_at")
        job.persistence_error = None
        self._release_snapshot(job)
        self._consume_cancel_marker(job)
        self._condition.notify_all()

    def _finish(
        self,
        job: _Job,
        status: str,
        error: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if job.status in _TERMINAL_STATES:
                self._release_snapshot(job)
                self._consume_cancel_marker(job)
                return
            finished_at = time.time()
            record = (result or {}).get("record")
            records = (result or {}).get("records")
            if isinstance(record, dict):
                record = {key: value for key, value in record.items() if key != "data"}
            if isinstance(records, list):
                records = [
                    {key: value for key, value in item.items() if key != "data"} if isinstance(item, dict) else item
                    for item in records
                ]
            try:
                persisted = self._store.update(
                    job.job_id,
                    status=status,
                    finished_at=finished_at,
                    record=record,
                    records=records,
                    result=(result or {}).get("result"),
                    error=error,
                    progress=1.0,
                    message=job.message,
                )
                if persisted is False:
                    self._adopt_terminal(job)
                    return
            except Exception as exc:
                persist_error = AgentError(
                    "job_persist_failed",
                    f"Could not persist terminal state for job {job.job_id}: {exc}",
                )
                job.persistence_error = persist_error
                self._condition.notify_all()
                raise persist_error from exc
            else:
                job.status = status
                job.error = error
                job.result = result
                job.progress = 1.0
                job.finished_at = finished_at
                job.persistence_error = None
                self._consume_cancel_marker(job)
                self._condition.notify_all()
            finally:
                self._release_snapshot(job)

    def _status_unlocked(self, job: _Job) -> dict[str, Any]:
        return {
            "job_id": job.job_id,
            "status": job.status,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "record": (job.result or {}).get("record"),
            "records": (job.result or {}).get("records"),
            "result": (job.result or {}).get("result"),
            "error": job.error,
            "progress": job.progress,
            "message": job.message,
        }

    def status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return self._store.get(job_id)
            if job.persistence_error is not None:
                raise job.persistence_error
            return self._status_unlocked(job)

    def list(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._store.list(limit=limit, offset=offset)

    def wait(self, job_id: str, timeout_s: float | None = None) -> dict[str, Any]:
        timeout_s = self._validated_timeout(timeout_s)
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._condition:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    status = self._store.get(job_id)
                    wait_s = 0.05
                else:
                    if job.persistence_error is not None:
                        raise job.persistence_error
                    status = self._status_unlocked(job)
                    wait_s = None
                if status.get("status") in _TERMINAL_STATES:
                    return status
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AgentError(
                            "job_wait_timeout",
                            f"Job did not finish within {timeout_s} seconds",
                            {"job_id": job_id, "timeout_s": timeout_s},
                            retryable=True,
                        )
                    wait_s = remaining if wait_s is None else min(wait_s, remaining)
                self._condition.wait(wait_s)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                stored = self._store.get(job_id)
                if stored.get("status") in _TERMINAL_STATES:
                    return stored
                self._store.request_cancel(job_id)
                return self._store.get(job_id)
            if job.status in _TERMINAL_STATES:
                return self._status_unlocked(job)
            if job.persistence_error is not None:
                raise job.persistence_error
            self._store.request_cancel(job_id)
            job.cancel_event.set()
            if job.future is not None:
                job.future.cancel()
            if job.status == "queued":
                self._finish(job, "cancelled")
                self._store.consume_cancel(job_id)
            return self._status_unlocked(job)

    def _watch_cancel_markers(self) -> None:
        # This watcher wakes, takes the lock and builds a list even when no job
        # is queued.  A fixed 20 ms sleep therefore cost every idle project 50
        # wake-ups a second, forever -- three projects meant 150/s of pure
        # overhead.  Only a *queued* job can be cancelled through this path, so
        # the fast interval is only needed while something is actually queued.
        active_interval = 0.02
        idle_interval = 0.5
        interval = idle_interval
        while not self._watcher_stop.wait(interval):
            with self._lock:
                job_ids = [
                    job.job_id
                    for job in self._jobs.values()
                    if job.status == "queued" and job.persistence_error is None
                ]
            interval = active_interval if job_ids else idle_interval
            for job_id in job_ids:
                try:
                    if self._store.has_cancel(job_id):
                        self.cancel(job_id)
                except Exception as exc:
                    error = (
                        exc
                        if isinstance(exc, AgentError)
                        else AgentError("job_cancel_watch_failed", str(exc) or "Job cancellation watch failed")
                    )
                    with self._condition:
                        job = self._jobs.get(job_id)
                        if job is not None and job.persistence_error is None:
                            job.persistence_error = error
                            self._condition.notify_all()

    def close(self) -> None:
        with self._close_lock:
            close_error: AgentError | None = None
            with self._lock:
                if self._closed and self._shutdown_complete:
                    return
                self._closed = True
                self._watcher_stop.set()
                for job in self._jobs.values():
                    if job.status in _TERMINAL_STATES:
                        continue
                    if job.persistence_error is not None and close_error is None:
                        close_error = job.persistence_error
                    try:
                        self._store.request_cancel(job.job_id)
                    except AgentError as exc:
                        if close_error is None:
                            close_error = exc
                    job.cancel_event.set()
                    if job.future is not None:
                        job.future.cancel()
                    if job.status == "queued":
                        try:
                            self._finish(job, "cancelled")
                            self._store.consume_cancel(job.job_id)
                        except AgentError as exc:
                            if close_error is None:
                                close_error = exc
            try:
                self._executor.shutdown(wait=True, cancel_futures=True)
            except Exception as exc:
                if close_error is None:
                    close_error = AgentError("job_shutdown_failed", str(exc) or "Job executor shutdown failed")
            finally:
                with self._lock:
                    for job in self._jobs.values():
                        self._release_snapshot(job)
                        if job.persistence_error is not None and close_error is None:
                            close_error = job.persistence_error
                    self._active_snapshots.clear()
                    self._shutdown_complete = True
                    self._condition.notify_all()
                self._watcher.join(timeout=2.0)
                try:
                    self._owner_lock.release()
                except AgentError as exc:
                    if close_error is None:
                        close_error = exc
            if close_error is not None:
                raise close_error

    def __enter__(self) -> JobManager:
        return self

    def __exit__(
        self, exception_type: type[BaseException] | None, exception: BaseException | None, traceback: Any
    ) -> None:
        self.close()
