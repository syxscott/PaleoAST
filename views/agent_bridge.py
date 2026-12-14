from __future__ import annotations

import copy
import hashlib
import json
import secrets
import threading
import uuid
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtNetwork import QHostAddress, QTcpServer, QTcpSocket

from models.data_matrix import DataMatrix
from paleoast_agent.audit import AuditLog
from paleoast_agent.errors import AgentError
from paleoast_agent.jsoncodec import dumps_canonical, loads_strict, to_jsonable
from paleoast_agent.matrix_codec import encode_matrix
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService

MAX_REQUEST_LINE_BYTES = 1024 * 1024
_ALLOWED_METHODS = {
    "project_inspect",
    "preview_patch",
    "request_apply_patch",
    "request_rollback_patch",
    "approval_status",
}


class _DaemonExecutor:
    """Single-worker executor whose thread never blocks interpreter shutdown."""

    def __init__(self, *, max_workers: int, thread_name_prefix: str) -> None:
        if max_workers != 1:
            raise ValueError("_DaemonExecutor supports exactly one worker")
        self._condition = threading.Condition()
        self._pending: deque[tuple[Future, Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = deque()
        self._shutdown_requested = False
        self._thread = threading.Thread(
            target=self._worker,
            name=f"{thread_name_prefix}-0",
            daemon=True,
        )
        self._thread.start()

    def submit(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        with self._condition:
            if self._shutdown_requested:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._pending.append((future, work, args, kwargs))
            self._condition.notify()
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._condition:
            self._shutdown_requested = True
            if cancel_futures:
                while self._pending:
                    future, _work, _args, _kwargs = self._pending.popleft()
                    future.cancel()
            self._condition.notify_all()
        if wait:
            self._thread.join()

    def _worker(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._shutdown_requested:
                    self._condition.wait()
                if not self._pending:
                    return
                future, work, args, kwargs = self._pending.popleft()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = work(*args, **kwargs)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)


class _BridgeSignalRelay(QObject):
    """Parentless signal relay used by workers and deferred GUI callbacks.

    The Bridge owns this object, but it deliberately has no QObject parent. A
    worker can therefore finish after the Bridge's C++ object is deleted: the
    relay stays alive, while Qt automatically removes its connections to the
    deleted Bridge.
    """

    request_completed = pyqtSignal(object, object, int)
    approval_work_finished = pyqtSignal(str, object, int)
    approval_requested = pyqtSignal(str, dict)
    worker_approval_requested = pyqtSignal(str, dict, int)
    async_task_finished = pyqtSignal(object, object, object, int)


class AgentBridgeServer(QObject):
    approval_requested = pyqtSignal(str, dict)
    project_updated = pyqtSignal(object, dict)

    #: How long close() waits for a patch write that is already running. The GUI
    #: closes the Bridge while the user quits, so this wait has a ceiling.
    _SIDE_EFFECT_CLOSE_WAIT_S = 2.0

    def __init__(
        self,
        project_provider: Callable[[], tuple[DataMatrix | None, dict[str, Any]]],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._project_provider = project_provider
        self._signal_relay = _BridgeSignalRelay()
        self._signal_relay.request_completed.connect(self._on_request_completed, Qt.ConnectionType.QueuedConnection)
        self._signal_relay.approval_work_finished.connect(
            self._on_approval_work_finished, Qt.ConnectionType.QueuedConnection
        )
        self._signal_relay.approval_requested.connect(self.approval_requested)
        self._signal_relay.worker_approval_requested.connect(
            self._relay_approval_requested, Qt.ConnectionType.QueuedConnection
        )
        self._approval_signal_connected = True
        self._signal_relay.async_task_finished.connect(self._on_async_task_finished, Qt.ConnectionType.QueuedConnection)
        self._server = QTcpServer(self)
        self._server.newConnection.connect(self._on_new_connection)
        self._clients: dict[QTcpSocket, bytearray] = {}
        self._client_request_queues: dict[QTcpSocket, deque[bytes]] = {}
        self._client_busy: set[QTcpSocket] = set()
        self._client_futures: dict[Future, QTcpSocket] = {}
        self._executor: _DaemonExecutor | None = None
        self._project_root: Path | None = None
        self._gui_state_hash: str | None = None
        self._gui_state_revision = 0
        self._exported_gui_state_hash: str | None = None
        self._approvals: dict[str, dict[str, Any]] = {}
        self._approval_callbacks: dict[str, Callable[[str, dict[str, Any]], None]] = {}
        self._approval_futures: dict[str, Future] = {}
        self._async_futures: set[Future] = set()
        self._shutdown_executor: _DaemonExecutor | None = None
        self._shutdown_futures: list[Future] = []
        self._executor_shutdown = False
        self._export_lock = threading.Lock()
        # Guards the "decide, then write" step of an approved patch.  The
        # decision to apply and the application itself have to be one atomic
        # step with respect to close(): otherwise close() could land between
        # them, mark the approval failed, and leave the patch written anyway.
        self._approval_side_effect_lock = threading.Lock()
        # Approvals whose side effect is running right now. close() must not
        # mark these as failed: their write may still land, and claiming
        # otherwise is the state-versus-fact mismatch this path is about.
        self._approvals_being_written: set[str] = set()
        self._lock = threading.RLock()
        self._closed = False
        self._generation = 0
        self.token = secrets.token_urlsafe(32)
        self.port = 0

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._server.isListening():
                return self._connection_info()
            if not self._server.listen(QHostAddress.SpecialAddress.LocalHost, 0):
                raise AgentError("bridge_listen_failed", "GUI Bridge could not listen on loopback")
            if self._executor is None:
                self._executor = _DaemonExecutor(max_workers=1, thread_name_prefix="paleoast-agent-bridge")
            if not self._approval_signal_connected:
                self._signal_relay.approval_requested.connect(self.approval_requested)
                self._approval_signal_connected = True
            if self._closed:
                self._fail_in_progress_approvals()
            self._closed = False
            self.port = self._server.serverPort()
            return self._connection_info()

    def _is_current_generation(self, generation: int) -> bool:
        with self._lock:
            return not self._closed and generation == self._generation

    def _fail_in_progress_approvals(self) -> None:
        for approval_id, approval in self._approvals.items():
            if approval["status"] != "in_progress":
                continue
            if approval_id in self._approvals_being_written:
                # This approval is writing right now. Marking it failed would
                # claim that nothing happened while its patch lands on disk.
                # Leave it alone; the worker publishes the real status when
                # the write finishes.
                continue
            approval["status"] = "failed"
            approval["error"] = AgentError(
                "bridge_closed",
                "GUI Bridge closed before the approval completed",
                {"retryable": True},
            ).to_dict()

    def _approval_side_effect_cancelled(self) -> dict[str, Any] | None:
        """Return an error when an approval must not touch the project any more.

        ``close()`` flips ``_closed`` and marks in-flight approvals as failed
        while a worker thread is already past its status check, so the check has
        to happen again immediately before ``PatchService.apply``/``rollback``.
        Taken under the lock, this either sees a live bridge or a closed one --
        never the half state that let a "failed" approval write to disk.
        """

        with self._lock:
            if not self._closed:
                return None
        return AgentError(
            "bridge_closed",
            "GUI Bridge closed before the approval was applied; nothing was written",
            {"retryable": True, "applied": False},
        ).to_dict()

    def bind_project(self, project_root: Path, *, expected_gui_state_hash: str | None = None) -> None:
        self._bind_project(project_root, expected_gui_state_hash=expected_gui_state_hash)

    def _bind_project(
        self,
        project_root: Path,
        *,
        expected_gui_state_hash: str | None = None,
        generation: int | None = None,
    ) -> bool:
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if self._closed:
                raise AgentError("bridge_closed", "GUI Bridge is closed")
        root = Path(project_root).resolve()
        ProjectStore(root).load()
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if self._closed:
                raise AgentError("bridge_closed", "GUI Bridge is closed")
            if any(approval["status"] == "in_progress" for approval in self._approvals.values()):
                raise AgentError("approval_in_progress", "Cannot rebind the project while an approval is being applied")
            current_gui_state_hash = self._current_gui_state_hash()
            if expected_gui_state_hash is not None and current_gui_state_hash != expected_gui_state_hash:
                raise AgentError(
                    "stale_approval",
                    "GUI data changed while the Agent project was being exported",
                    {
                        "reason": "gui_data_changed",
                        "expected_gui_state_hash": expected_gui_state_hash,
                        "actual_gui_state_hash": current_gui_state_hash,
                    },
                )
            ProjectStore(root).write_json_at(
                "agent-bridge.json",
                {
                    "version": 1,
                    "project_root": str(root),
                    "host": "127.0.0.1",
                    "port": self.port,
                    "token": self.token,
                },
            )
            previous_root = self._project_root
            previous_gui_state_hash = self._gui_state_hash
            self._project_root = root
            if previous_root is not None and previous_root != root:
                self._invalidate_pending_approvals(previous_root)
                self._remove_connection_file(previous_root)
            elif current_gui_state_hash != previous_gui_state_hash:
                self._invalidate_pending_approvals(root, "gui_data_changed")
            if current_gui_state_hash != previous_gui_state_hash:
                self._gui_state_revision += 1
            self._gui_state_hash = current_gui_state_hash
            self._exported_gui_state_hash = current_gui_state_hash
        return True

    @staticmethod
    def _gui_state_digest(matrix: DataMatrix | None, results: dict[str, Any]) -> str | None:
        if matrix is None:
            return None
        payload = {"matrix": encode_matrix(matrix), "results": to_jsonable(results)}
        return hashlib.sha256(dumps_canonical(payload).encode("utf-8")).hexdigest()

    def _current_gui_state_hash(self) -> str | None:
        matrix, results = self._project_provider()
        return self._gui_state_digest(matrix, results)

    def _sync_gui_state(self, *, update_export_baseline: bool = False) -> str | None:
        current_hash = self._current_gui_state_hash()
        return self._record_gui_state_hash(current_hash, update_export_baseline=update_export_baseline)

    def _record_gui_state_hash(self, current_hash: str | None, *, update_export_baseline: bool = False) -> str | None:
        if current_hash != self._gui_state_hash:
            self._gui_state_hash = current_hash
            self._gui_state_revision += 1
            if self._project_root is not None:
                self._invalidate_pending_approvals(self._project_root, "gui_data_changed")
        if update_export_baseline:
            self._exported_gui_state_hash = current_hash
        return current_hash

    def _invalidate_pending_approvals(self, previous_root: Path, reason: str = "project_rebound") -> None:
        for approval_id, approval in self._approvals.items():
            if approval["status"] != "pending":
                continue
            error = self._stale_approval_error(approval, reason)
            approval["status"] = "rejected"
            approval["error"] = error.to_dict()
            audit_error = self._write_audit(
                previous_root,
                "patch_approval",
                "gui",
                "rejected",
                {"patch_id": approval["patch_id"], "reason": reason},
                approval_id,
            )
            if audit_error is not None:
                approval["audit_error"] = audit_error

    def _stale_approval_error(self, approval: dict[str, Any], reason: str = "project_rebound") -> AgentError:
        return AgentError(
            "stale_approval",
            "Approval belongs to a previous project binding"
            if reason == "project_rebound"
            else "GUI data changed after the Agent project was exported",
            {
                "reason": reason,
                "approval_project_root": approval["project_root"],
                "current_project_root": str(self._project_root) if self._project_root is not None else None,
                "expected_gui_state_hash": approval.get("gui_state_hash"),
                "actual_gui_state_hash": self._gui_state_hash,
            },
        )

    def _commit_approval_status(self, approval_id: str, status: str, error: dict[str, Any] | None = None) -> None:
        """Publish an approval status to the stored record.

        The stored record is what ``close()`` reads when it decides which
        in-flight approvals to fail.  The worker used to update it only after
        the work had finished, so an approval whose patch had already landed
        was still recorded as "in_progress" and close() marked it failed --
        the same state-versus-fact mismatch this whole path is about.
        """

        with self._lock:
            current = self._approvals.get(approval_id)
            if current is None:
                return
            current["status"] = status
            if error is not None:
                current["error"] = error
            else:
                current.pop("error", None)

    def _approval_content_error(self, approval: dict[str, Any]) -> AgentError | None:
        project_root = Path(approval["project_root"])
        try:
            if approval["action"] == "rollback":
                expected = approval["backup_hash"]
                actual = SnapshotService(ProjectStore(project_root)).hash(approval["preview"]["backup_snapshot"])
                reason = "backup_content_changed"
                hash_field = "backup_hash"
            else:
                expected = approval["patch_hash"]
                actual = PatchService.patch_hash(project_root, approval["patch_id"])
                reason = "patch_content_changed"
                hash_field = "patch_hash"
        except (AgentError, OSError) as exc:
            return AgentError(
                "stale_approval",
                "Approved content is no longer available",
                {
                    "reason": "approval_content_unavailable",
                    "error": self._error_dict(exc),
                },
            )
        if actual == expected:
            return None
        return AgentError(
            "stale_approval",
            "Approved content changed after approval was requested",
            {
                "reason": reason,
                "approval_project_root": approval["project_root"],
                "expected": {hash_field: expected},
                "actual": {hash_field: actual},
            },
        )

    def _connection_info(self) -> dict[str, Any]:
        return {"host": "127.0.0.1", "port": self.port, "token": self.token}

    def _on_new_connection(self) -> None:
        while self._server.hasPendingConnections():
            client = self._server.nextPendingConnection()
            self._clients[client] = bytearray()
            self._client_request_queues[client] = deque()
            client.readyRead.connect(lambda socket=client: self._on_ready_read(socket))
            client.disconnected.connect(lambda socket=client: self._on_client_disconnected(socket))

    def _on_client_disconnected(self, client: QTcpSocket) -> None:
        self._clients.pop(client, None)
        self._client_request_queues.pop(client, None)
        self._client_busy.discard(client)
        for future, socket in list(self._client_futures.items()):
            if socket is client:
                self._client_futures.pop(future, None)
                future.cancel()

    def _on_ready_read(self, client: QTcpSocket) -> None:
        buffer = self._clients.get(client)
        if buffer is None:
            return
        queue = self._client_request_queues.setdefault(client, deque())
        while True:
            newline = buffer.find(b"\n")
            if newline >= 0:
                if newline > MAX_REQUEST_LINE_BYTES:
                    self._disconnect_client(client)
                    return
                line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                queue.append(line)
                continue
            if len(buffer) > MAX_REQUEST_LINE_BYTES:
                self._disconnect_client(client)
                return
            if client.bytesAvailable() <= 0:
                break
            chunk = bytes(client.read(MAX_REQUEST_LINE_BYTES + 1 - len(buffer)))
            if not chunk:
                break
            buffer.extend(chunk)
        self._start_next_request(client)

    def _start_next_request(self, client: QTcpSocket) -> None:
        if self._closed or client in self._client_busy or client not in self._clients:
            return
        queue = self._client_request_queues.get(client)
        while queue:
            line = queue.popleft()
            response, close_after_response, prepared = self._prepare_line(line)
            if prepared is None:
                self._write_response(client, response, close_after_response)
                if close_after_response:
                    return
                continue
            executor = self._executor
            if executor is None:
                self._write_response(client, self._failure(AgentError("bridge_closed", "GUI Bridge is closed")), False)
                return
            generation = self._generation
            self._client_busy.add(client)
            try:
                future = executor.submit(self._execute_prepared_request, prepared)
            except RuntimeError:
                self._client_busy.discard(client)
                self._write_response(client, self._failure(AgentError("bridge_closed", "GUI Bridge is closed")), False)
                return
            self._client_futures[future] = client
            relay = self._signal_relay
            future.add_done_callback(
                lambda done, socket=client, relay=relay, generation=generation: relay.request_completed.emit(
                    socket, done, generation
                )
            )
            return

    def _on_request_completed(self, client: QTcpSocket, future: Future, generation: int | None = None) -> None:
        if generation is not None and not self._is_current_generation(generation):
            return
        self._client_futures.pop(future, None)
        self._client_busy.discard(client)
        if self._closed or client not in self._clients:
            return
        try:
            response, approval = future.result()
        except Exception as exc:
            response = {"ok": False, "error": self._error_dict(exc)}
            approval = None
        error_code = response.get("error", {}).get("code")
        self._write_response(client, response, error_code == "invalid_request")
        self._start_next_request(client)
        if approval is not None:
            self._queue_approval_notification(approval, generation)

    def _queue_approval_notification(self, approval: tuple[str, dict[str, Any]], generation: int | None = None) -> None:
        if generation is None:
            generation = self._generation
        if not self._is_current_generation(generation):
            return
        relay = self._signal_relay
        bridge_ref = weakref.ref(self)

        def deliver() -> None:
            bridge = bridge_ref()
            if bridge is not None and bridge._is_current_generation(generation):
                relay.approval_requested.emit(*approval)

        QTimer.singleShot(0, deliver)

    def _relay_approval_requested(
        self, approval_id: str, preview: dict[str, Any], generation: int | None = None
    ) -> None:
        if generation is None:
            generation = self._generation
        if self._is_current_generation(generation):
            self.approval_requested.emit(approval_id, preview)

    def _write_response(self, client: QTcpSocket, response: dict[str, Any], close_after_response: bool) -> None:
        if self._closed or client not in self._clients:
            return
        client.write(json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        client.flush()
        if close_after_response:
            self._disconnect_client(client)

    def _prepare_line(self, line: bytes) -> tuple[dict[str, Any] | None, bool, dict[str, Any] | None]:
        try:
            request = loads_strict(line.decode("utf-8"))
        except UnicodeDecodeError:
            return self._failure(AgentError("invalid_request", "Bridge request must be UTF-8 JSON")), True, None
        except AgentError as exc:
            return self._failure(exc), True, None
        except RecursionError:
            return self._failure(AgentError("invalid_request", "Bridge request JSON is nested too deeply")), True, None
        response, close_after_response, prepared = self._prepare_request(request, actor="agent")
        if prepared is not None:
            return None, False, prepared
        error_code = response.get("error", {}).get("code")
        return response, close_after_response or error_code == "invalid_request", None

    def _response_for_line(self, line: bytes) -> tuple[dict[str, Any], bool]:
        response, close_after_response, prepared = self._prepare_line(line)
        if prepared is None:
            return response, close_after_response
        generation = self._generation
        response, approval = self._execute_prepared_request(prepared)
        if approval is not None:
            self._queue_approval_notification(approval, generation)
        error_code = response.get("error", {}).get("code")
        return response, close_after_response or error_code == "invalid_request"

    def _disconnect_client(self, client: QTcpSocket) -> None:
        self._clients.pop(client, None)
        self._client_request_queues.pop(client, None)
        self._client_busy.discard(client)
        client.disconnectFromHost()

    def _prepare_request(
        self, request: Any, *, actor: str
    ) -> tuple[dict[str, Any] | None, bool, dict[str, Any] | None]:
        with self._lock:
            if self._closed:
                return self._failure(AgentError("bridge_closed", "GUI Bridge is closed")), False, None
            if not self._server.isListening():
                return self._failure(AgentError("bridge_not_listening", "GUI Bridge is not listening")), False, None
            if not isinstance(request, dict):
                return self._failure(AgentError("invalid_request", "Bridge request must be a JSON object")), False, None
            token = request.get("token")
            if not isinstance(token, str):
                return self._failure(AgentError("unauthorized", "Invalid bridge token")), False, None
            try:
                token_bytes = token.encode("utf-8")
            except UnicodeEncodeError:
                return self._failure(AgentError("invalid_request", "Bridge token must be valid Unicode")), False, None
            if not secrets.compare_digest(token_bytes, self.token.encode("utf-8")):
                return self._failure(AgentError("unauthorized", "Invalid bridge token")), False, None
            method = request.get("method")
            if not isinstance(method, str) or not method:
                return (
                    self._failure(AgentError("invalid_request", "Bridge method must be a non-empty string")),
                    False,
                    None,
                )
            params = request.get("params", {})
            if not isinstance(params, dict):
                return (
                    self._failure(AgentError("invalid_parameters", "Bridge params must be a JSON object")),
                    False,
                    None,
                )
            audit_method = method if method in _ALLOWED_METHODS else "unknown_method"
            try:
                self._validate_method_params(method, params)
            except Exception as exc:
                return self._audited_failure(audit_method, exc, actor=actor), False, None
            prepared = {
                "method": method,
                "params": copy.deepcopy(params),
                "actor": actor,
                "audit_method": audit_method,
                "project_root": self._project_root,
                "gui_state_hash": self._gui_state_hash,
                "gui_state_revision": self._gui_state_revision,
                "exported_gui_state_hash": self._exported_gui_state_hash,
            }
            return None, False, prepared

    def _audited_failure(self, method: str, exc: Exception, *, actor: str) -> dict[str, Any]:
        error = self._error_dict(exc)
        audit_error = self._audit(method, "failed", {"code": error["code"]}, actor=actor)
        response = {"ok": False, "error": error}
        if audit_error is not None:
            response["audit_error"] = audit_error
        return response

    def _execute_prepared_request(self, prepared: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, dict] | None]:
        method = prepared["method"]
        params = prepared["params"]
        audit_method = prepared["audit_method"]
        actor = prepared["actor"]
        project_root = prepared["project_root"]
        try:
            self._refresh_prepared_gui_state(prepared)
            result, approval = self._dispatch_prepared(prepared)
        except Exception as exc:
            error = self._error_dict(exc)
            audit_error = (
                self._write_audit(project_root, audit_method, actor, "failed", {"code": error["code"]})
                if project_root is not None
                else None
            )
            response = {"ok": False, "error": error}
            if audit_error is not None:
                response["audit_error"] = audit_error
            return response, None
        audit_error = (
            self._write_audit(
                project_root, audit_method, actor, "succeeded", {"params": self._audit_params(method, params)}
            )
            if project_root is not None
            else None
        )
        response = {"ok": True, "result": result}
        if audit_error is not None:
            response["audit_error"] = audit_error
        return response, approval

    def _refresh_prepared_gui_state(self, prepared: dict[str, Any]) -> None:
        """Refresh the expensive GUI-state digest in the worker, not the GUI thread."""
        current_hash = self._current_gui_state_hash()
        with self._lock:
            if self._closed:
                raise AgentError("bridge_closed", "GUI Bridge is closed")
            self._record_gui_state_hash(current_hash)
            prepared["gui_state_hash"] = self._gui_state_hash
            prepared["gui_state_revision"] = self._gui_state_revision
            prepared["exported_gui_state_hash"] = self._exported_gui_state_hash

    def _handle_request(self, request: Any, *, actor: str = "agent") -> dict[str, Any]:
        response, _, prepared = self._prepare_request(request, actor=actor)
        if prepared is None:
            return response
        generation = self._generation
        response, approval = self._execute_prepared_request(prepared)
        if approval is not None:
            self._queue_approval_notification(approval, generation)
        return response

    def _handle_request_worker(self, request: Any, *, actor: str) -> dict[str, Any]:
        generation = self._generation
        response, _, prepared = self._prepare_request(request, actor=actor)
        if prepared is None:
            return response
        response, approval = self._execute_prepared_request(prepared)
        if approval is not None and self._is_current_generation(generation):
            self._signal_relay.worker_approval_requested.emit(*approval, generation)
        return response

    def handle_request_async(
        self,
        request: Any,
        on_success: Callable[[dict[str, Any]], None],
        on_error: Callable[[Exception], None],
        *,
        actor: str = "agent",
    ) -> Future:
        """Run a Bridge request in the worker and deliver callbacks on the GUI thread."""
        return self._submit_async(
            lambda: self._handle_request_worker(request, actor=actor),
            on_success,
            on_error,
        )

    def export_project_async(
        self,
        project_root: Path,
        on_success: Callable[[dict[str, Any]], None],
        on_error: Callable[[Exception], None],
    ) -> Future:
        """Export in the Bridge worker and deliver callbacks on the GUI thread."""
        with self._lock:
            generation = self._generation
            return self._submit_async(
                lambda: self._export_project_with_generation(Path(project_root), generation=generation),
                on_success,
                on_error,
            )

    def _submit_async(
        self,
        work: Callable[[], Any],
        on_success: Callable[[Any], None],
        on_error: Callable[[Exception], None],
    ) -> Future:
        if not callable(on_success) or not callable(on_error):
            raise AgentError("invalid_parameters", "Async callbacks must be callable")
        relay = self._signal_relay
        lock = self._lock
        futures = self._async_futures
        with lock:
            if self._closed or self._executor is None:
                raise AgentError("bridge_closed", "GUI Bridge is closed")
            generation = self._generation
            try:
                future = self._executor.submit(work)
            except RuntimeError as exc:
                raise AgentError("bridge_closed", "GUI Bridge is closed") from exc
            futures.add(future)

        def finished(done: Future) -> None:
            with lock:
                futures.discard(done)
            relay.async_task_finished.emit(done, on_success, on_error, generation)

        future.add_done_callback(finished)
        return future

    def _on_async_task_finished(
        self,
        future: Future,
        on_success: Callable[[Any], None],
        on_error: Callable[[Exception], None],
        generation: int | None = None,
    ) -> None:
        if generation is not None and not self._is_current_generation(generation):
            return
        if self._closed:
            return
        try:
            result = future.result()
        except Exception as exc:
            on_error(exc)
        else:
            on_success(result)

    def _validate_method_params(self, method: str, params: dict[str, Any]) -> None:
        if method not in _ALLOWED_METHODS:
            raise AgentError("unknown_method", "Unknown bridge method")
        if method == "project_inspect":
            return
        parameter_name = "approval_id" if method == "approval_status" else "patch_id"
        value = params.get(parameter_name)
        if not isinstance(value, str) or not value.strip():
            raise AgentError("invalid_parameters", f"Bridge parameter {parameter_name} must be a non-empty string")

    def _dispatch_prepared(self, prepared: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, dict[str, Any]] | None]:
        method = prepared["method"]
        params = prepared["params"]
        if method == "project_inspect":
            self._ensure_prepared_current(prepared)
            return self._store_at(prepared["project_root"]).summary(), None
        if method == "preview_patch":
            self._ensure_prepared_current(prepared)
            return PatchService.preview(prepared["project_root"], params["patch_id"]), None
        if method == "request_apply_patch":
            return self._request_apply_prepared(prepared)
        if method == "request_rollback_patch":
            return self._request_rollback_prepared(prepared)
        return self._approval_status(params["approval_id"]), None

    def _audit(
        self, method: str, status: str, details: dict[str, Any], *, actor: str = "agent"
    ) -> dict[str, Any] | None:
        if self._project_root is None:
            return None
        return self._write_audit(self._project_root, method, actor, status, details)

    def _write_audit(
        self,
        project_root: Path,
        method: str,
        actor: str,
        status: str,
        details: dict[str, Any],
        approval_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            AuditLog(project_root).record(method, actor, status, details, approval_id)
        except Exception as exc:
            return self._audit_error(exc)
        return None

    @staticmethod
    def _audit_error(exc: Exception) -> dict[str, Any]:
        return AgentError(
            "audit_failed",
            "GUI Bridge audit could not be written",
            {"error_type": type(exc).__name__},
        ).to_dict()

    def _audit_params(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "project_inspect":
            return {}
        parameter_name = "approval_id" if method == "approval_status" else "patch_id"
        return {parameter_name: params[parameter_name]}

    def _store(self) -> ProjectStore:
        return self._store_at(self._project_root)

    @staticmethod
    def _store_at(project_root: Path | None) -> ProjectStore:
        if project_root is None:
            raise AgentError("project_not_bound", "No project is bound to the GUI Bridge")
        return ProjectStore(project_root)

    def export_project(self, project_root: Path) -> dict[str, Any]:
        result = self._export_project_with_generation(Path(project_root), generation=None)
        assert result is not None
        return result

    def _export_project_with_generation(self, root: Path, *, generation: int | None) -> dict[str, Any] | None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return None
            if self._closed or not self._server.isListening():
                raise AgentError("bridge_not_listening", "GUI Bridge is not listening")
            if any(approval["status"] == "in_progress" for approval in self._approvals.values()):
                raise AgentError("approval_in_progress", "Cannot export a project while an approval is being applied")
        with self._export_lock:
            with self._lock:
                if generation is not None and generation != self._generation:
                    return None
                if self._closed or not self._server.isListening():
                    raise AgentError("bridge_not_listening", "GUI Bridge is not listening")
                if any(approval["status"] == "in_progress" for approval in self._approvals.values()):
                    raise AgentError(
                        "approval_in_progress", "Cannot export a project while an approval is being applied"
                    )
            return self._export_project(root, generation=generation)

    def _export_project(self, root: Path, *, generation: int | None = None) -> dict[str, Any] | None:
        matrix, initial_results = self._project_provider()
        if generation is not None and not self._is_current_generation(generation):
            return None
        if matrix is None:
            raise AgentError("no_data", "Load data before exporting an Agent project")
        gui_state_hash = self._gui_state_digest(matrix, initial_results)
        store = ProjectStore(root)
        root_existed = root.exists()
        store.create(name=root.name, matrix=matrix, initial_results=initial_results)
        try:
            if generation is not None and not self._is_current_generation(generation):
                store._cleanup_failed_create(
                    root_existed,
                    ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast"),
                )
                return None
            SnapshotService(store).create("before_agent_001")
            AuditLog(root).record("project_export", "gui", "succeeded", {"project_root": str(root)})
            project_hash = store.hash()
            if generation is None:
                self.bind_project(root, expected_gui_state_hash=gui_state_hash)
            elif not self._bind_project(root, expected_gui_state_hash=gui_state_hash, generation=generation):
                store._cleanup_failed_create(
                    root_existed,
                    ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast"),
                )
                return None
        except BaseException:
            store._cleanup_failed_create(
                root_existed,
                ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast"),
            )
            raise
        with self._lock:
            if generation is None or generation == self._generation:
                self._gui_state_hash = gui_state_hash
                self._exported_gui_state_hash = gui_state_hash
        return {"project_root": str(root), "snapshot_id": "before_agent_001", "hash": project_hash}

    def _ensure_prepared_current(self, prepared: dict[str, Any]) -> None:
        if self._closed:
            raise AgentError("bridge_closed", "GUI Bridge is closed")
        if self._project_root != prepared["project_root"]:
            raise AgentError(
                "stale_approval",
                "Approval belongs to a previous project binding",
                {
                    "reason": "project_rebound",
                    "approval_project_root": str(prepared["project_root"])
                    if prepared["project_root"] is not None
                    else None,
                    "current_project_root": str(self._project_root) if self._project_root is not None else None,
                },
            )
        if (
            self._gui_state_hash != prepared["gui_state_hash"]
            or self._gui_state_revision != prepared["gui_state_revision"]
        ):
            raise AgentError(
                "stale_approval",
                "GUI data changed after the Agent project was exported",
                {
                    "reason": "gui_data_changed",
                    "expected_gui_state_hash": prepared["gui_state_hash"],
                    "actual_gui_state_hash": self._gui_state_hash,
                },
            )

    def _require_prepared_gui_state(self, prepared: dict[str, Any]) -> str | None:
        with self._lock:
            self._ensure_prepared_current(prepared)
            current_hash = prepared["gui_state_hash"]
            if self._exported_gui_state_hash is not None and current_hash != self._exported_gui_state_hash:
                raise AgentError(
                    "stale_approval",
                    "GUI data changed after the Agent project was exported",
                    {
                        "reason": "gui_data_changed",
                        "expected_gui_state_hash": self._exported_gui_state_hash,
                        "actual_gui_state_hash": current_hash,
                    },
                )
            return current_hash

    def _request_apply_prepared(self, prepared: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, dict[str, Any]]]:
        patch_id = prepared["params"]["patch_id"]
        store = self._store_at(prepared["project_root"])
        gui_state_hash = self._require_prepared_gui_state(prepared)
        preview = PatchService.preview(store.root, patch_id)
        PatchService.validate(store.root, patch_id)
        approval_id = uuid.uuid4().hex
        gui_preview = {
            **preview,
            "action": "apply",
            "project_root": str(store.root),
            "working_snapshot_id": preview["working_snapshot_id"],
        }
        with self._lock:
            self._ensure_prepared_current(prepared)
            self._approvals[approval_id] = {
                "patch_id": patch_id,
                "action": "apply",
                "status": "pending",
                "preview": copy.deepcopy(gui_preview),
                "patch_hash": preview["patch_hash"],
                "project_root": str(store.root),
                "gui_state_hash": gui_state_hash,
                "gui_state_revision": prepared["gui_state_revision"],
            }
        return {"approval_id": approval_id, "status": "pending"}, (approval_id, gui_preview)

    def _request_rollback_prepared(self, prepared: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, dict[str, Any]]]:
        patch_id = prepared["params"]["patch_id"]
        store = self._store_at(prepared["project_root"])
        gui_state_hash = self._require_prepared_gui_state(prepared)
        journal_path = store.root / ".paleoast" / "apply-journal.json"
        if not journal_path.exists():
            raise AgentError("patch_not_applied", "No applied patch is available for rollback")
        journal = loads_strict(journal_path.read_text(encoding="utf-8"))
        if not isinstance(journal, dict) or journal.get("patch_id") != patch_id or journal.get("status") != "applied":
            raise AgentError("patch_not_applied", "The requested patch is not the active applied transaction")
        backup_snapshot = journal.get("backup_snapshot")
        if not isinstance(backup_snapshot, str) or not backup_snapshot:
            raise AgentError("patch_not_applied", "The active applied transaction has no backup snapshot")
        backup_hash = journal.get("backup_hash")
        if not isinstance(backup_hash, str) or not backup_hash:
            backup_hash = SnapshotService(store).hash(backup_snapshot)
        approval_id = uuid.uuid4().hex
        preview = {
            "action": "rollback",
            "patch_id": patch_id,
            "backup_snapshot": backup_snapshot,
            "backup_hash": backup_hash,
            "project_root": str(store.root),
        }
        with self._lock:
            self._ensure_prepared_current(prepared)
            self._approvals[approval_id] = {
                "patch_id": patch_id,
                "action": "rollback",
                "status": "pending",
                "preview": copy.deepcopy(preview),
                "backup_hash": backup_hash,
                "project_root": str(store.root),
                "gui_state_hash": gui_state_hash,
                "gui_state_revision": prepared["gui_state_revision"],
            }
        return {"approval_id": approval_id, "status": "pending"}, (approval_id, preview)

    def _approval_status(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            approval = self._approvals.get(approval_id)
            if approval is None:
                raise AgentError("approval_not_found", "Unknown approval")
            return copy.deepcopy(approval)

    def complete_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        """Complete an approval synchronously for compatibility with non-GUI callers."""
        if not isinstance(approval_id, str) or type(approved) is not bool:
            raise AgentError("invalid_parameters", "Approval completion requires an ID and a boolean decision")
        generation = self._generation
        prepared, immediate = self._begin_approval_completion(approval_id, approved)
        if immediate is not None:
            self._raise_if_stale_approval(immediate)
            return immediate
        assert prepared is not None
        try:
            outcome = self._execute_approval_work(approval_id, prepared, approved)
        except Exception as exc:
            outcome = self._approval_work_failure(approval_id, prepared, exc)
        result = self._finish_approval_work(approval_id, outcome, generation)
        self._raise_if_stale_approval(result)
        return result

    def complete_approval_async(
        self,
        approval_id: str,
        approved: bool,
        callback: Callable[[str, dict[str, Any]], None],
    ) -> None:
        """Run approval IO in the Bridge worker and deliver the result on the GUI thread."""
        if not isinstance(approval_id, str) or type(approved) is not bool:
            raise AgentError("invalid_parameters", "Approval completion requires an ID and a boolean decision")
        if not callable(callback):
            raise AgentError("invalid_parameters", "Approval callback must be callable")
        immediate: dict[str, Any] | None = None
        with self._lock:
            if self._closed or self._executor is None:
                raise AgentError("bridge_closed", "GUI Bridge is closed")
            generation = self._generation
            prepared, immediate = self._begin_approval_completion(approval_id, approved)
            if immediate is None:
                assert prepared is not None
                self._approval_callbacks[approval_id] = callback
                try:
                    future = self._executor.submit(
                        self._run_approval_work,
                        approval_id,
                        prepared,
                        approved,
                        generation,
                    )
                except Exception as exc:
                    self._approval_callbacks.pop(approval_id, None)
                    current = self._approvals.get(approval_id)
                    if current is not None:
                        current["status"] = "pending"
                    raise AgentError("approval_submit_failed", str(exc)) from exc
                self._approval_futures[approval_id] = future
        if immediate is not None and self._is_current_generation(generation):
            callback(approval_id, immediate)

    @staticmethod
    def _is_retryable_bridge_closure(approval: dict[str, Any]) -> bool:
        error = approval.get("error")
        details = error.get("details") if isinstance(error, dict) else None
        return (
            approval.get("status") == "failed"
            and isinstance(error, dict)
            and error.get("code") == "bridge_closed"
            and isinstance(details, dict)
            and details.get("retryable") is True
        )

    def _begin_approval_completion(
        self, approval_id: str, approved: bool
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        with self._lock:
            approval = self._approvals.get(approval_id)
            if approval is None:
                raise AgentError("approval_not_found", "Unknown approval")
            if approval["status"] == "in_progress":
                raise AgentError("approval_in_progress", "Approval is already being completed")
            retryable = self._is_retryable_bridge_closure(approval)
            project_root = Path(approval["project_root"])
            if self._project_root != project_root:
                error = self._stale_approval_error(approval)
                if approval["status"] == "pending" or retryable:
                    approval["status"] = "rejected"
                    approval["error"] = error.to_dict()
                return None, copy.deepcopy(approval)
            self._sync_gui_state()
            if approval["status"] != "pending":
                if not retryable:
                    return None, copy.deepcopy(approval)
                if approval.get("gui_state_hash") != self._gui_state_hash:
                    approval["status"] = "rejected"
                    approval["error"] = self._stale_approval_error(approval, "gui_data_changed").to_dict()
                    return None, copy.deepcopy(approval)
                approval["status"] = "in_progress"
                approval.pop("error", None)
                return copy.deepcopy(approval), None
            approval["status"] = "in_progress"
            return copy.deepcopy(approval), None

    def _run_approval_work(
        self,
        approval_id: str,
        prepared: dict[str, Any],
        approved: bool,
        generation: int | None = None,
    ) -> None:
        if generation is None:
            generation = self._generation
        try:
            outcome = self._execute_approval_work(approval_id, prepared, approved)
        except Exception as exc:
            outcome = self._approval_work_failure(approval_id, prepared, exc)
        if self._is_current_generation(generation):
            self._signal_relay.approval_work_finished.emit(approval_id, outcome, generation)

    def _execute_approval_work(self, approval_id: str, prepared: dict[str, Any], approved: bool) -> dict[str, Any]:
        approval = copy.deepcopy(prepared)
        project_root = Path(approval["project_root"])
        content_error = self._approval_content_error(approval)
        if content_error is not None:
            approval["status"] = "rejected"
            approval["error"] = content_error.to_dict()
            audit_error = self._write_audit(
                project_root,
                "patch_approval",
                "gui",
                "rejected",
                {"patch_id": approval["patch_id"], "reason": content_error.details["reason"]},
                approval_id,
            )
            if audit_error is not None:
                approval["audit_error"] = audit_error
            return {"approval": approval}
        if not approved:
            approval["status"] = "rejected"
            audit_error = self._write_audit(
                project_root,
                "patch_approval",
                "gui",
                "rejected",
                {"patch_id": approval["patch_id"]},
                approval_id,
            )
            if audit_error is not None:
                approval["audit_error"] = audit_error
            return {"approval": approval}
        # The decision to write and the write itself are one atomic step with
        # respect to close().  Checking ``_closed`` and then releasing the lock
        # left a window in which close() could mark this approval failed while
        # the patch still landed on disk -- the caller would hold "failed" while
        # the journal said "applied", and a retry would apply it twice.
        with self._approval_side_effect_lock:
            self._approvals_being_written.add(approval_id)
            cancelled = self._approval_side_effect_cancelled()
            if cancelled is not None:
                # ``close()`` has already told the caller this approval failed
                # with ``bridge_closed``, so writing the patch now would leave
                # the journal at "applied" while the caller holds "failed".
                # Refuse the side effect and report honestly that nothing was
                # written.
                approval["status"] = "failed"
                approval["error"] = cancelled
                self._approvals_being_written.discard(approval_id)
                audit_error = self._write_audit(
                    project_root,
                    "patch_approval",
                    "gui",
                    "failed",
                    {"patch_id": approval["patch_id"], "code": cancelled["code"]},
                    approval_id,
                )
                if audit_error is not None:
                    approval["audit_error"] = audit_error
                return {"approval": approval}
            try:
                if approval["action"] == "rollback":
                    result = PatchService.rollback(
                        project_root,
                        approval["patch_id"],
                        approval_id,
                        expected_backup_hash=approval["backup_hash"],
                    )
                    approval["status"] = "rolled_back"
                else:
                    result = PatchService.apply(
                        project_root,
                        approval["patch_id"],
                        approval_id,
                        expected_patch_hash=approval["patch_hash"],
                    )
                    approval["status"] = "applied"
            except Exception as exc:
                approval["status"] = "failed"
                approval["error"] = self._error_dict(exc)
                audit_error = self._write_audit(
                    project_root,
                    "patch_approval",
                    "gui",
                    "failed",
                    {"patch_id": approval["patch_id"], "code": approval["error"]["code"]},
                    approval_id,
                )
                if audit_error is not None:
                    approval["audit_error"] = audit_error
                # The write failed: publish that, or a later close() would
                # overwrite the real error with a retryable "bridge_closed".
                self._commit_approval_status(approval_id, approval["status"], approval.get("error"))
                self._approvals_being_written.discard(approval_id)
                return {"approval": approval}
            # The write is done: publish the status before releasing the
            # side-effect lock, so a close() that arrives right now sees
            # "applied" instead of "in_progress" and does not overwrite it
            # with a failure.
            self._commit_approval_status(approval_id, approval["status"], approval.get("error"))
            self._approvals_being_written.discard(approval_id)
        approval["result"] = result
        audit_error = self._write_audit(
            project_root,
            "patch_approval",
            "gui",
            "succeeded",
            {"patch_id": approval["patch_id"]},
            approval_id,
        )
        if audit_error is not None:
            approval["audit_error"] = audit_error
        outcome: dict[str, Any] = {"approval": approval}
        try:
            store = ProjectStore(project_root)
            project = store.load()
            results = store.load_results()
            outcome["project"] = project.matrix
            outcome["results"] = results
        except Exception as exc:
            approval["notification_error"] = AgentError(
                "notification_failed",
                "Project update notification failed",
                {"error_type": type(exc).__name__},
            ).to_dict()
            notification_audit_error = self._write_audit(
                project_root,
                "patch_notification",
                "gui",
                "failed",
                {"patch_id": approval["patch_id"], "code": "notification_failed"},
                approval_id,
            )
            if notification_audit_error is not None:
                approval["audit_error"] = notification_audit_error
        return outcome

    def _approval_work_failure(self, approval_id: str, prepared: dict[str, Any], exc: Exception) -> dict[str, Any]:
        approval = copy.deepcopy(prepared)
        approval["status"] = "failed"
        approval["error"] = self._error_dict(exc)
        self._write_audit(
            Path(approval["project_root"]),
            "patch_approval",
            "gui",
            "failed",
            {"patch_id": approval["patch_id"], "code": approval["error"]["code"]},
            approval_id,
        )
        return {"approval": approval}

    def _finish_approval_work(
        self, approval_id: str, outcome: dict[str, Any], generation: int | None = None
    ) -> dict[str, Any]:
        callback: Callable[[str, dict[str, Any]], None] | None = None
        notification: tuple[Any, dict[str, Any]] | None = None
        with self._lock:
            if self._closed or (generation is not None and generation != self._generation):
                return copy.deepcopy(outcome["approval"])
            current = self._approvals.get(approval_id)
            if current is None:
                result = copy.deepcopy(outcome["approval"])
            else:
                current.update(outcome["approval"])
                result = copy.deepcopy(current)
                if "project" in outcome:
                    if self._project_root == Path(current["project_root"]):
                        current_gui_state_hash = self._sync_gui_state()
                        if current_gui_state_hash == current.get("gui_state_hash"):
                            notification = (outcome["project"], outcome["results"])
                        else:
                            current["notification_error"] = AgentError(
                                "gui_data_changed",
                                "Project update notification skipped because GUI data changed",
                                {"reason": "gui_data_changed"},
                            ).to_dict()
                            result = copy.deepcopy(current)
                    else:
                        current["notification_error"] = AgentError(
                            "project_rebound",
                            "Project update notification skipped because the project binding changed",
                            {"reason": "project_rebound"},
                        ).to_dict()
                        result = copy.deepcopy(current)
            callback = self._approval_callbacks.pop(approval_id, None)
            self._approval_futures.pop(approval_id, None)
        if notification is not None:
            self.project_updated.emit(*notification)
            expected_gui_state_hash = self._gui_state_digest(*notification)
            with self._lock:
                current_gui_state_hash = self._sync_gui_state()
                if current_gui_state_hash == expected_gui_state_hash:
                    self._exported_gui_state_hash = expected_gui_state_hash
        if callback is not None:
            callback(approval_id, result)
        return result

    def _on_approval_work_finished(
        self, approval_id: str, outcome: dict[str, Any], generation: int | None = None
    ) -> None:
        if generation is not None and not self._is_current_generation(generation):
            return
        if self._closed:
            return
        self._finish_approval_work(approval_id, outcome, generation)

    @staticmethod
    def _raise_if_stale_approval(result: dict[str, Any]) -> None:
        error = result.get("error")
        if result.get("status") == "rejected" and isinstance(error, dict) and error.get("code") == "stale_approval":
            raise AgentError("stale_approval", str(error.get("message", "Approval is stale")), error.get("details"))

    def close(self, timeout_ms: int = 0) -> bool:
        if timeout_ms < 0:
            raise ValueError("timeout_ms must be non-negative")
        # Same lock order as the approval worker (side-effect lock, then
        # ``_lock``): close() waits for an in-flight apply to finish, so the
        # approval it marks as failed is one that really did not write.
        # Wait for an in-flight patch write, but only for a bounded time: the
        # GUI calls close() while the user is quitting, and a slow write must
        # not freeze the window. If the wait times out, the approval keeps its
        # real status instead of being reported as failed.
        acquired = self._approval_side_effect_lock.acquire(timeout=self._SIDE_EFFECT_CLOSE_WAIT_S)
        try:
            return self._close_locked(timeout_ms)
        finally:
            if acquired:
                self._approval_side_effect_lock.release()

    def _close_locked(self, timeout_ms: int) -> bool:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._generation += 1
                self._fail_in_progress_approvals()
                if self._approval_signal_connected:
                    try:
                        self._signal_relay.approval_requested.disconnect(self.approval_requested)
                    except (RuntimeError, TypeError):
                        pass
                    self._approval_signal_connected = False
                clients = list(self._clients)
                futures = [*self._client_futures, *self._approval_futures.values(), *self._async_futures]
                self._clients.clear()
                self._client_request_queues.clear()
                self._client_busy.clear()
                self._client_futures.clear()
                self._approval_callbacks.clear()
                self._approval_futures.clear()
                self._async_futures.clear()
                for client in clients:
                    client.abort()
                self._server.close()
                self.port = 0
                if self._project_root is not None:
                    self._remove_connection_file(self._project_root)
                self._shutdown_executor = self._executor
                self._shutdown_futures = futures
                self._executor = None
                self._executor_shutdown = False
            executor = self._shutdown_executor
            futures = list(self._shutdown_futures)

        for future in futures:
            future.cancel()
        if executor is None:
            return True
        if not self._executor_shutdown:
            executor.shutdown(wait=False, cancel_futures=True)
            self._executor_shutdown = True
        pending = [future for future in futures if not future.done()]
        if pending and timeout_ms > 0:
            _, pending = wait(pending, timeout=timeout_ms / 1000.0)
        if not pending:
            with self._lock:
                self._shutdown_executor = None
                self._shutdown_futures = []
                self._executor_shutdown = False
        return not pending

    def _remove_connection_file(self, project_root: Path) -> None:
        config_path = project_root / "agent-bridge.json"
        try:
            config = loads_strict(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, AgentError):
            return
        if isinstance(config, dict) and config.get("token") == self.token:
            try:
                config_path.unlink()
            except OSError:
                pass

    @staticmethod
    def _failure(error: AgentError) -> dict[str, Any]:
        return {"ok": False, "error": error.to_dict()}

    @staticmethod
    def _error_dict(exc: Exception) -> dict[str, Any]:
        if isinstance(exc, AgentError):
            return exc.to_dict()
        return AgentError("bridge_error", str(exc) or "Unexpected GUI Bridge error").to_dict()
