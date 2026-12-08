from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import Future

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from models.data_matrix import DataMatrix
from paleoast_agent.bridge_client import BridgeClient
from paleoast_agent.errors import AgentError
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from views.agent_bridge import AgentBridgeServer


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    assert isinstance(application, QApplication)
    return application


def _project(tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0], [2.0]], col_labels=["x"])
    ProjectStore(root).create(name="demo", matrix=matrix)
    return root, matrix


def _patch_project(tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0], [2.0]], col_labels=["x"])
    store = ProjectStore(root)
    store.create(name="demo", matrix=matrix)
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    return root, matrix


def _install_hash_contract(monkeypatch):
    """Adapt the core worker's pending API while retaining real patch I/O."""
    original_preview = PatchService.preview
    original_apply = PatchService.apply
    original_rollback = PatchService.rollback
    calls = {"apply": [], "rollback": []}

    def patch_hash(project_root, patch_id):
        path = ProjectStore(project_root).root / "patches" / f"{patch_id}.json"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def preview(project_root, patch_id):
        result = original_preview(project_root, patch_id)
        result["patch_hash"] = patch_hash(project_root, patch_id)
        return result

    def apply(project_root, patch_id, approval_id, *, expected_patch_hash=None):
        calls["apply"].append(expected_patch_hash)
        if expected_patch_hash is not None and expected_patch_hash != patch_hash(project_root, patch_id):
            raise AgentError("stale_approval", "Patch changed after approval")
        result = original_apply(project_root, patch_id, approval_id)
        journal_path = ProjectStore(project_root).root / ".paleoast" / "apply-journal.json"
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if "backup_hash" not in journal:
            journal["backup_hash"] = SnapshotService(ProjectStore(project_root)).hash(journal["backup_snapshot"])
            journal_path.write_text(json.dumps(journal), encoding="utf-8")
        return result

    def rollback(project_root, patch_id, approval_id, *, expected_backup_hash=None):
        calls["rollback"].append(expected_backup_hash)
        journal_path = ProjectStore(project_root).root / ".paleoast" / "apply-journal.json"
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        actual = SnapshotService(ProjectStore(project_root)).hash(journal["backup_snapshot"])
        if expected_backup_hash is not None and expected_backup_hash != actual:
            raise AgentError("stale_approval", "Backup changed after approval")
        return original_rollback(project_root, patch_id, approval_id)

    monkeypatch.setattr(PatchService, "patch_hash", staticmethod(patch_hash), raising=False)
    monkeypatch.setattr(PatchService, "preview", staticmethod(preview))
    monkeypatch.setattr(PatchService, "apply", staticmethod(apply))
    monkeypatch.setattr(PatchService, "rollback", staticmethod(rollback))
    return calls


def _request(bridge, method, params=None, *, actor=None):
    request = {
        "token": bridge.token,
        "method": method,
        "params": {} if params is None else params,
    }
    if actor is None:
        return bridge._handle_request(request)
    return bridge._handle_request(request, actor=actor)


def _wait_for(app, predicate, timeout_ms=3000):
    loop = QEventLoop()
    timer = QTimer()
    deadline = QTimer()
    timer.setInterval(10)
    deadline.setSingleShot(True)

    def poll():
        app.processEvents()
        if predicate():
            loop.quit()

    timer.timeout.connect(poll)
    deadline.timeout.connect(loop.quit)
    deadline.start(timeout_ms)
    timer.start()
    loop.exec()
    timer.stop()
    deadline.stop()
    return predicate()


def test_apply_approval_pins_patch_hash_and_passes_it_to_service(app, tmp_path, monkeypatch):
    calls = _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        approval = bridge._approval_status(approval_id)

        assert approval["patch_hash"] == approval["preview"]["patch_hash"]
        assert approval["patch_hash"] == PatchService.patch_hash(root, "agent_001")
        assert bridge.complete_approval(approval_id, True)["status"] == "applied"
        assert calls["apply"] == [approval["patch_hash"]]
    finally:
        bridge.close()


def test_changed_patch_is_stale_and_never_applied(app, tmp_path, monkeypatch):
    calls = _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        patch_path = root / "patches" / "agent_001.json"
        patch_path.write_bytes(patch_path.read_bytes() + b"\n")

        with pytest.raises(AgentError) as caught:
            bridge.complete_approval(approval_id, True)

        assert caught.value.code == "stale_approval"
        assert bridge._approval_status(approval_id)["status"] == "rejected"
        assert calls["apply"] == []
        assert not (root / "results" / "run_001.json").exists()
    finally:
        bridge.close()


def test_rollback_approval_pins_backup_hash_and_passes_it_to_service(app, tmp_path, monkeypatch):
    calls = _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_before")
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = _request(bridge, "request_rollback_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        approval = bridge._approval_status(approval_id)

        assert approval["backup_hash"] == approval["preview"]["backup_hash"]
        assert bridge.complete_approval(approval_id, True)["status"] == "rolled_back"
        assert calls["rollback"] == [approval["backup_hash"]]
    finally:
        bridge.close()


def test_changed_rollback_backup_is_stale_and_never_restored(app, tmp_path, monkeypatch):
    calls = _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_before")
    journal = json.loads((root / ".paleoast" / "apply-journal.json").read_text(encoding="utf-8"))
    backup = root / "snapshots" / journal["backup_snapshot"]
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = _request(bridge, "request_rollback_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        (backup / "tampered.txt").write_text("changed after approval", encoding="utf-8")

        with pytest.raises(AgentError) as caught:
            bridge.complete_approval(approval_id, True)

        assert caught.value.code == "stale_approval"
        assert bridge._approval_status(approval_id)["status"] == "rejected"
        assert calls["rollback"] == []
        assert (root / "results" / "run_001.json").exists()
    finally:
        bridge.close()


def test_approval_signal_waits_until_request_audit_is_written(app, tmp_path, monkeypatch):
    _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    observed = []

    def on_approval(approval_id, preview):
        audit_path = root / "audit.jsonl"
        entries = (
            [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
            if audit_path.exists()
            else []
        )
        observed.append(
            any(entry["tool"] == "request_apply_patch" and entry["status"] == "succeeded" for entry in entries)
        )

    bridge.approval_requested.connect(on_approval)
    try:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        assert response["ok"] is True
        assert observed == []
        app.processEvents()
        assert observed == [True]
    finally:
        bridge.close()


def test_real_bridge_client_responds_while_approval_slot_is_still_open(app, tmp_path, monkeypatch):
    _install_hash_contract(monkeypatch)
    root, matrix = _patch_project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    client = BridgeClient(root)
    future = Future()
    state = {"entered": False, "response_during_approval": False}

    def request():
        try:
            future.set_result(client.request("request_apply_patch", {"patch_id": "agent_001"}))
        except BaseException as exc:
            future.set_exception(exc)

    def modal_approval(approval_id, preview):
        if state["entered"]:
            return
        state["entered"] = True
        loop = QEventLoop()
        deadline = QTimer()
        poll = QTimer()
        deadline.setSingleShot(True)
        deadline.timeout.connect(loop.quit)
        poll.timeout.connect(lambda: loop.quit() if future.done() else None)
        deadline.start(1500)
        poll.start(10)
        loop.exec()
        poll.stop()
        deadline.stop()
        state["response_during_approval"] = future.done()

    bridge.approval_requested.connect(modal_approval)
    thread = threading.Thread(target=request, daemon=True)
    try:
        thread.start()
        assert _wait_for(app, lambda: state["entered"])
        thread.join(3)
        assert not thread.is_alive()
        assert future.result(timeout=1)["status"] == "pending"
        assert state["response_during_approval"] is True
    finally:
        bridge.close()
        thread.join(3)


def test_unauthenticated_malformed_request_returns_invalid_request_and_close(app):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        response, close_after_response = bridge._response_for_line(
            rb'{"token":"\ud800","method":"project_inspect","params":{}}'
        )
        assert response["ok"] is False
        assert response["error"]["code"] == "invalid_request"
        assert close_after_response is True
    finally:
        bridge.close()


def test_deeply_nested_json_is_handled_without_crashing(app):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        line = b'{"token":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"
        response, close_after_response = bridge._response_for_line(line)
        assert response["ok"] is False
        code = response["error"]["code"]
        # Python 3.13's JSON parser accepts this depth, so the request reaches
        # token validation and is correctly unauthorized. Older versions
        # reject it as invalid_request before authentication.
        assert code in {"invalid_request", "unauthorized"}
        assert close_after_response is (code == "invalid_request")
    finally:
        bridge.close()


def test_non_ascii_valid_token_remains_unauthorized(app, tmp_path):
    root, matrix = _project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = bridge._handle_request({"token": "错误", "method": "project_inspect", "params": {}})
        assert response["error"]["code"] == "unauthorized"
    finally:
        bridge.close()


def test_gui_actor_is_audited_separately_from_network_agent(app, tmp_path):
    root, matrix = _project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        assert _request(bridge, "project_inspect", actor="gui")["ok"] is True
        assert _request(bridge, "project_inspect")["ok"] is True
        entries = [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [entry["actor"] for entry in entries[-2:]] == ["gui", "agent"]
    finally:
        bridge.close()
