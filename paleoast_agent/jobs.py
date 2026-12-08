from __future__ import annotations

import math
import multiprocessing as mp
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
from .locking import SnapshotLock
from .paths import normalized_path_key
from .project import ProjectStore
from .snapshots import checked_identifier

_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
_FINAL_RESULT_DRAIN_S = 0.2


def _error_payload(exc: Exception) -> dict[str, Any]:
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


def _analysis_worker(
    project_root: str,
    working_snapshot_id: str,
    analysis: str,
    params: dict[str, Any],
    seed: int | None,
    output: Any,
) -> None:
    try:
        working_root = ProjectStore(Path(project_root)).root / "snapshots" / checked_identifier(working_snapshot_id)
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
        working_root = ProjectStore(Path(project_root)).root / "snapshots" / checked_identifier(working_snapshot_id)

        def collect_record(record: Any) -> None:
            records.append(record.to_dict())
            output.put(
                {"type": "progress", "value": len(records) / max(len(steps), 1), "message": "workflow_step_finished"}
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


@dataclass
class _Job:
    job_id: str
    status: str = "queued"
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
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


class JobManager:
    """Manage spawn-based jobs with cross-process snapshot exclusivity."""

    def __init__(self, project_root: Path, max_workers: int = 2) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise AgentError("invalid_max_workers", "max_workers must be an integer greater than or equal to 1")
        self.project_root = Path(project_root).resolve()
        self._context = mp.get_context("spawn")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="paleoast-agent-job")
        self._jobs: dict[str, _Job] = {}
        self._active_snapshots: set[str] = set()
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._shutdown_complete = False

    def submit(
        self,
        working_snapshot_id: str,
        analysis: str,
        params: dict[str, Any],
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> str:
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
            if working_snapshot_id is not None:
                job.snapshot_lock = SnapshotLock(self.project_root, working_snapshot_id)
                job.snapshot_lock.acquire()
            self._jobs[job_id] = job
            if snapshot_key is not None:
                self._active_snapshots.add(snapshot_key)
            try:
                job.future = self._executor.submit(self._run, job, process_target, process_args)
            except Exception as exc:
                self._jobs.pop(job_id, None)
                if snapshot_key is not None:
                    self._active_snapshots.discard(snapshot_key)
                if job.snapshot_lock is not None:
                    job.snapshot_lock.release()
                    job.snapshot_lock = None
                raise AgentError("job_submit_failed", str(exc)) from exc
        return job_id

    def _run(self, job: _Job, process_target: Callable[..., None], process_args: tuple[Any, ...]) -> None:
        process = None
        outcome: tuple[str, dict[str, Any] | None, dict[str, Any] | None] | None = None
        try:
            with self._lock:
                if job.status in _TERMINAL_STATES or job.cancel_event.is_set():
                    return
                job.status = "running"
                job.started_at = time.monotonic()
            job.output = self._context.Queue()
            process = self._context.Process(target=process_target, args=(*process_args, job.output))
            with self._lock:
                job.process = process
            if job.cancel_event.is_set():
                outcome = ("cancelled", None, None)
            else:
                try:
                    process.start()
                except Exception as exc:
                    outcome = ("failed", _job_error("job_start_failed", str(exc)), None)
                else:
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
            if job.cancel_event.is_set():
                self._drain_progress(job, timeout=_FINAL_RESULT_DRAIN_S)
                if job.pending_result is not None:
                    return self._result_outcome(job.pending_result)
                return "cancelled", None, None
            if job.timeout_s is not None and time.monotonic() - job.started_at > job.timeout_s:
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

    def _finish(
        self,
        job: _Job,
        status: str,
        error: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if job.status in _TERMINAL_STATES:
                return
            job.status = status
            job.error = error
            job.result = result
            job.progress = 1.0
            job.finished_at = time.monotonic()
            if job.working_snapshot_id is not None:
                self._active_snapshots.discard(normalized_path_key(job.working_snapshot_id))
            if job.snapshot_lock is not None:
                snapshot_lock = job.snapshot_lock
                job.snapshot_lock = None
                try:
                    snapshot_lock.release()
                except OSError:
                    pass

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
                raise AgentError("job_not_found", f"Unknown job: {job_id}")
            return self._status_unlocked(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise AgentError("job_not_found", f"Unknown job: {job_id}")
            if job.status in _TERMINAL_STATES:
                return self._status_unlocked(job)
            job.cancel_event.set()
            if job.future is not None:
                job.future.cancel()
            if job.status == "queued":
                self._finish(job, "cancelled")
            return self._status_unlocked(job)

    def close(self) -> None:
        with self._close_lock:
            with self._lock:
                if self._closed and self._shutdown_complete:
                    return
                self._closed = True
                for job in self._jobs.values():
                    if job.status in _TERMINAL_STATES:
                        continue
                    job.cancel_event.set()
                    if job.future is not None:
                        job.future.cancel()
                    if job.status == "queued":
                        self._finish(job, "cancelled")
            self._executor.shutdown(wait=True, cancel_futures=True)
            with self._lock:
                self._active_snapshots.clear()
                self._shutdown_complete = True
