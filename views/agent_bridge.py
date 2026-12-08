from __future__ import annotations

import copy
import hashlib
import json
import secrets
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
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


class AgentBridgeServer(QObject):
    approval_requested = pyqtSignal(str, dict)
    project_updated = pyqtSignal(object, dict)

    def __init__(
        self,
        project_provider: Callable[[], tuple[DataMatrix | None, dict[str, Any]]],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._project_provider = project_provider
        self._server = QTcpServer(self)
        self._server.newConnection.connect(self._on_new_connection)
        self._clients: dict[QTcpSocket, bytearray] = {}
        self._project_root: Path | None = None
        self._gui_state_hash: str | None = None
        self._gui_state_revision = 0
        self._exported_gui_state_hash: str | None = None
        self._approvals: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._closed = False
        self.token = secrets.token_urlsafe(32)
        self.port = 0

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._server.isListening():
                return self._connection_info()
            if not self._server.listen(QHostAddress.SpecialAddress.LocalHost, 0):
                raise AgentError("bridge_listen_failed", "GUI Bridge could not listen on loopback")
            self._closed = False
            self.port = self._server.serverPort()
            return self._connection_info()

    def bind_project(self, project_root: Path, *, expected_gui_state_hash: str | None = None) -> None:
        root = Path(project_root).resolve()
        ProjectStore(root).load()
        with self._lock:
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
            client.readyRead.connect(lambda socket=client: self._on_ready_read(socket))
            client.disconnected.connect(lambda socket=client: self._clients.pop(socket, None))

    def _on_ready_read(self, client: QTcpSocket) -> None:
        buffer = self._clients.get(client)
        if buffer is None:
            return
        while True:
            newline = buffer.find(b"\n")
            if newline >= 0:
                if newline > MAX_REQUEST_LINE_BYTES:
                    self._disconnect_client(client)
                    return
                line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                response, close_after_response = self._response_for_line(line)
                client.write(json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
                client.flush()
                if close_after_response:
                    self._disconnect_client(client)
                    return
                if b"\n" in buffer:
                    continue
            if len(buffer) > MAX_REQUEST_LINE_BYTES:
                self._disconnect_client(client)
                return
            if client.bytesAvailable() <= 0:
                return
            chunk = bytes(client.read(MAX_REQUEST_LINE_BYTES + 1 - len(buffer)))
            if not chunk:
                return
            buffer.extend(chunk)

    def _response_for_line(self, line: bytes) -> tuple[dict[str, Any], bool]:
        try:
            request = loads_strict(line.decode("utf-8"))
        except UnicodeDecodeError:
            return self._failure(AgentError("invalid_request", "Bridge request must be UTF-8 JSON")), True
        except AgentError as exc:
            return self._failure(exc), True
        except RecursionError:
            return self._failure(AgentError("invalid_request", "Bridge request JSON is nested too deeply")), True
        response = self._handle_request(request)
        error_code = response.get("error", {}).get("code")
        return response, error_code == "invalid_request"

    def _disconnect_client(self, client: QTcpSocket) -> None:
        self._clients.pop(client, None)
        client.disconnectFromHost()

    def _handle_request(self, request: Any, *, actor: str = "agent") -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return self._failure(AgentError("bridge_closed", "GUI Bridge is closed"))
            if not self._server.isListening():
                return self._failure(AgentError("bridge_not_listening", "GUI Bridge is not listening"))
            if not isinstance(request, dict):
                return self._failure(AgentError("invalid_request", "Bridge request must be a JSON object"))
            token = request.get("token")
            if not isinstance(token, str):
                return self._failure(AgentError("unauthorized", "Invalid bridge token"))
            try:
                token_bytes = token.encode("utf-8")
            except UnicodeEncodeError:
                return self._failure(AgentError("invalid_request", "Bridge token must be valid Unicode"))
            if not secrets.compare_digest(token_bytes, self.token.encode("utf-8")):
                return self._failure(AgentError("unauthorized", "Invalid bridge token"))
            method = request.get("method")
            if not isinstance(method, str) or not method:
                return self._failure(AgentError("invalid_request", "Bridge method must be a non-empty string"))
            params = request.get("params", {})
            if not isinstance(params, dict):
                return self._failure(AgentError("invalid_parameters", "Bridge params must be a JSON object"))
            audit_method = method if method in _ALLOWED_METHODS else "unknown_method"
            try:
                self._sync_gui_state()
                self._validate_method_params(method, params)
                result = self._dispatch(method, params)
            except Exception as exc:
                error = self._error_dict(exc)
                audit_error = self._audit(audit_method, "failed", {"code": error["code"]}, actor=actor)
                response = {"ok": False, "error": error}
                if audit_error is not None:
                    response["audit_error"] = audit_error
                return response
            audit_error = self._audit(
                audit_method, "succeeded", {"params": self._audit_params(method, params)}, actor=actor
            )
            response = {"ok": True, "result": result}
            if audit_error is not None:
                response["audit_error"] = audit_error
            return response

    def _validate_method_params(self, method: str, params: dict[str, Any]) -> None:
        if method not in _ALLOWED_METHODS:
            raise AgentError("unknown_method", "Unknown bridge method")
        if method == "project_inspect":
            return
        parameter_name = "approval_id" if method == "approval_status" else "patch_id"
        value = params.get(parameter_name)
        if not isinstance(value, str) or not value.strip():
            raise AgentError("invalid_parameters", f"Bridge parameter {parameter_name} must be a non-empty string")

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "project_inspect":
            return self._store().summary()
        if method == "preview_patch":
            return PatchService.preview(self._store().root, params["patch_id"])
        if method == "request_apply_patch":
            return self._request_apply(params["patch_id"])
        if method == "request_rollback_patch":
            return self._request_rollback(params["patch_id"])
        return self._approval_status(params["approval_id"])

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
        if self._project_root is None:
            raise AgentError("project_not_bound", "No project is bound to the GUI Bridge")
        return ProjectStore(self._project_root)

    def export_project(self, project_root: Path) -> dict[str, Any]:
        with self._lock:
            if not self._server.isListening():
                raise AgentError("bridge_not_listening", "GUI Bridge is not listening")
            return self._export_project(Path(project_root))

    def _export_project(self, root: Path) -> dict[str, Any]:
        matrix, initial_results = self._project_provider()
        if matrix is None:
            raise AgentError("no_data", "Load data before exporting an Agent project")
        gui_state_hash = self._gui_state_digest(matrix, initial_results)
        store = ProjectStore(root)
        root_existed = root.exists()
        store.create(name=root.name, matrix=matrix, initial_results=initial_results)
        try:
            SnapshotService(store).create("before_agent_001")
            AuditLog(root).record("project_export", "gui", "succeeded", {"project_root": str(root)})
            project_hash = store.hash()
            self.bind_project(root, expected_gui_state_hash=gui_state_hash)
        except BaseException:
            store._cleanup_failed_create(
                root_existed,
                ("data", "workflows", "results", "figures", "manifests", "snapshots", "patches", ".paleoast"),
            )
            raise
        self._gui_state_hash = gui_state_hash
        self._exported_gui_state_hash = gui_state_hash
        return {"project_root": str(root), "snapshot_id": "before_agent_001", "hash": project_hash}

    def _require_current_gui_state(self) -> str | None:
        current_hash = self._sync_gui_state()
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

    def _request_apply(self, patch_id: str) -> dict[str, Any]:
        store = self._store()
        gui_state_hash = self._require_current_gui_state()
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
            self._approvals[approval_id] = {
                "patch_id": patch_id,
                "action": "apply",
                "status": "pending",
                "preview": copy.deepcopy(gui_preview),
                "patch_hash": preview["patch_hash"],
                "project_root": str(store.root),
                "gui_state_hash": gui_state_hash,
                "gui_state_revision": self._gui_state_revision,
            }
        QTimer.singleShot(0, lambda aid=approval_id, preview=gui_preview: self.approval_requested.emit(aid, preview))
        return {"approval_id": approval_id, "status": "pending"}

    def _request_rollback(self, patch_id: str) -> dict[str, Any]:
        store = self._store()
        gui_state_hash = self._require_current_gui_state()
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
            self._approvals[approval_id] = {
                "patch_id": patch_id,
                "action": "rollback",
                "status": "pending",
                "preview": copy.deepcopy(preview),
                "backup_hash": backup_hash,
                "project_root": str(store.root),
                "gui_state_hash": gui_state_hash,
                "gui_state_revision": self._gui_state_revision,
            }
        QTimer.singleShot(0, lambda aid=approval_id, payload=preview: self.approval_requested.emit(aid, payload))
        return {"approval_id": approval_id, "status": "pending"}

    def _approval_status(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            approval = self._approvals.get(approval_id)
            if approval is None:
                raise AgentError("approval_not_found", "Unknown approval")
            return copy.deepcopy(approval)

    def complete_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        if not isinstance(approval_id, str) or type(approved) is not bool:
            raise AgentError("invalid_parameters", "Approval completion requires an ID and a boolean decision")
        with self._lock:
            approval = self._approvals.get(approval_id)
            if approval is None:
                raise AgentError("approval_not_found", "Unknown approval")
            project_root = Path(approval["project_root"])
            if self._project_root != project_root:
                error = self._stale_approval_error(approval)
                if approval["status"] == "pending":
                    approval["status"] = "rejected"
                    approval["error"] = error.to_dict()
                raise error
            current_gui_state_hash = self._sync_gui_state()
            if approval["status"] == "pending" and approval.get("gui_state_hash") != current_gui_state_hash:
                error = self._stale_approval_error(approval, "gui_data_changed")
                approval["status"] = "rejected"
                approval["error"] = error.to_dict()
                audit_error = self._write_audit(
                    project_root,
                    "patch_approval",
                    "gui",
                    "rejected",
                    {"patch_id": approval["patch_id"], "reason": "gui_data_changed"},
                    approval_id,
                )
                if audit_error is not None:
                    approval["audit_error"] = audit_error
                raise error
            if approval["status"] == "pending":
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
                    raise content_error
            if approval["status"] != "pending":
                error = approval.get("error")
                if approved and isinstance(error, dict) and error.get("code") == "stale_approval":
                    raise AgentError(
                        "stale_approval", str(error.get("message", "Approval is stale")), error.get("details")
                    )
                return copy.deepcopy(approval)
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
                return copy.deepcopy(approval)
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
                return copy.deepcopy(approval)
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
            try:
                store = ProjectStore(project_root)
                project = store.load()
                self.project_updated.emit(project.matrix, store.load_results())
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
            self._sync_gui_state(update_export_baseline=True)
            return copy.deepcopy(approval)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for client in list(self._clients):
                client.abort()
            self._clients.clear()
            self._server.close()
            self.port = 0
            if self._project_root is not None:
                self._remove_connection_file(self._project_root)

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
