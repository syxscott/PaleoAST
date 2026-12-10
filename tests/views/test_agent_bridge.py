from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtNetwork import QTcpSocket
from PyQt6.QtWidgets import QApplication

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.artifacts import ArtifactService
from paleoast_agent.audit import AuditLog
from paleoast_agent.errors import AgentError
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from views.agent_bridge import MAX_REQUEST_LINE_BYTES, AgentBridgeServer


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    assert isinstance(application, QApplication)
    return application


def test_bridge_application_supports_widgets(app):
    pixmap = QPixmap(2, 2)
    pixmap.fill(Qt.GlobalColor.red)
    assert not pixmap.isNull()


def _project(tmp_path, matrix=None):
    root = tmp_path / "demo"
    if matrix is None:
        matrix = DataMatrix([[1.0, 2.0]], col_labels=["x", "y"])
    ProjectStore(root).create(name="demo", matrix=matrix)
    return root, matrix


def _patch_project(tmp_path):
    matrix = DataMatrix([[1.0], [2.0]], col_labels=["x"])
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=matrix)
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    return root, matrix


@contextmanager
def _running_bridge(root, matrix):
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        yield bridge
    finally:
        bridge.close()


def _request(bridge, method, params=None, token=None):
    return bridge._handle_request(
        {
            "token": bridge.token if token is None else token,
            "method": method,
            "params": {} if params is None else params,
        }
    )


def _connect_socket(app, bridge):
    socket = QTcpSocket()
    socket.connectToHost("127.0.0.1", bridge.port)
    assert socket.waitForConnected(2000)
    app.processEvents()
    return socket


def _wait_for(app, predicate, timeout_ms=2000):
    loop = QEventLoop()
    timer = QTimer()
    timeout_timer = QTimer()
    timer.setInterval(10)
    timeout_timer.setSingleShot(True)

    def poll():
        app.processEvents()
        if predicate():
            loop.quit()

    timer.timeout.connect(poll)
    timeout_timer.timeout.connect(loop.quit)
    timeout_timer.start(timeout_ms)
    timer.start()
    loop.exec()
    timer.stop()
    timeout_timer.stop()
    return predicate()


def _socket_request(app, socket, request):
    socket.write(json.dumps(request).encode("utf-8") + b"\n")
    assert socket.waitForBytesWritten(2000)
    assert _wait_for(app, lambda: socket.bytesAvailable() > 0)
    return json.loads(bytes(socket.readAll()).decode("utf-8").strip())


def _socket_responses(app, socket, count):
    buffer = b""
    responses = []
    while len(responses) < count:
        while b"\n" in buffer:
            line, _, buffer = buffer.partition(b"\n")
            responses.append(json.loads(line.decode("utf-8")))
            if len(responses) == count:
                return responses
        assert _wait_for(app, lambda: socket.bytesAvailable() > 0)
        buffer += bytes(socket.readAll())
    return responses


def _audit_entries(root):
    return [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]


def test_bridge_writes_connection_file_and_rejects_bad_token(app, tmp_path):
    root, matrix = _project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    info = bridge.start()
    bridge.bind_project(root)
    config_path = root / "agent-bridge.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        assert config["host"] == "127.0.0.1"
        assert config["port"] == info["port"]
        assert config["token"] == info["token"]
        assert bridge._server.serverAddress().toString() == "127.0.0.1"
        response = _request(bridge, "project_inspect", token="wrong")
        assert response["ok"] is False
        assert response["error"]["code"] == "unauthorized"
    finally:
        bridge.close()
    assert not config_path.exists()


def test_socket_protocol_rejects_bad_token_and_accepts_valid_request(app, tmp_path):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        try:
            bad_response = _socket_request(
                app,
                socket,
                {"token": "wrong", "method": "project_inspect", "params": {}},
            )
            assert bad_response["ok"] is False
            assert bad_response["error"]["code"] == "unauthorized"

            good_response = _socket_request(
                app,
                socket,
                {"token": bridge.token, "method": "project_inspect", "params": {}},
            )
            assert good_response["ok"] is True
            assert good_response["result"]["name"] == "demo"
        finally:
            socket.disconnectFromHost()


def test_socket_malformed_json_returns_typed_error_and_closes(app, tmp_path):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        try:
            socket.write(b"{not-json}\n")
            assert socket.waitForBytesWritten(2000)
            assert _wait_for(app, lambda: socket.bytesAvailable() > 0)
            response = json.loads(bytes(socket.readAll()).decode("utf-8").strip())
            assert response["ok"] is False
            assert response["error"]["code"] == "invalid_json"
            assert _wait_for(app, lambda: socket.state() == socket.SocketState.UnconnectedState)
        finally:
            socket.close()


def test_slow_patch_preview_keeps_gui_event_loop_responsive(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    original_preview = PatchService.preview
    worker_threads = []

    def slow_preview(project_root, patch_id):
        worker_threads.append(threading.get_ident())
        time.sleep(0.25)
        return original_preview(project_root, patch_id)

    monkeypatch.setattr(PatchService, "preview", staticmethod(slow_preview))
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        try:
            gui_thread = threading.get_ident()
            timer_fired = []
            QTimer.singleShot(50, lambda: timer_fired.append(True))
            socket.write(
                json.dumps(
                    {"token": bridge.token, "method": "preview_patch", "params": {"patch_id": "agent_001"}}
                ).encode("utf-8")
                + b"\n"
            )
            assert socket.waitForBytesWritten(2000)
            response = _socket_responses(app, socket, 1)[0]
            assert response["ok"] is True
            assert timer_fired == [True]
            assert worker_threads and worker_threads[0] != gui_thread
        finally:
            socket.close()


def test_socket_responses_preserve_per_client_order(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    original_preview = PatchService.preview
    calls = []

    def staggered_preview(project_root, patch_id):
        calls.append(patch_id)
        if len(calls) == 1:
            time.sleep(0.2)
        return {**original_preview(project_root, patch_id), "call_order": len(calls)}

    monkeypatch.setattr(PatchService, "preview", staticmethod(staggered_preview))
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        try:
            request = (
                json.dumps(
                    {"token": bridge.token, "method": "preview_patch", "params": {"patch_id": "agent_001"}}
                ).encode("utf-8")
                + b"\n"
            )
            socket.write(request + request)
            assert socket.waitForBytesWritten(2000)
            responses = _socket_responses(app, socket, 2)
            assert [response["result"]["call_order"] for response in responses] == [1, 2]
        finally:
            socket.close()


def test_close_is_async_and_cancels_queued_request(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    original_preview = PatchService.preview
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls = []

    def blocked_preview(project_root, patch_id):
        calls.append(patch_id)
        entered.set()
        release.wait(2)
        finished.set()
        return original_preview(project_root, patch_id)

    monkeypatch.setattr(PatchService, "preview", staticmethod(blocked_preview))
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        release_timer = threading.Timer(0.4, release.set)
        release_timer.start()
        try:
            request = (
                json.dumps(
                    {"token": bridge.token, "method": "preview_patch", "params": {"patch_id": "agent_001"}}
                ).encode("utf-8")
                + b"\n"
            )
            socket.write(request + request)
            assert socket.waitForBytesWritten(2000)
            assert _wait_for(app, entered.is_set, 1000)

            started = time.monotonic()
            bridge.close()
            elapsed = time.monotonic() - started

            assert elapsed < 0.25
            assert not finished.is_set()
            assert len(calls) == 1
            release.set()
            assert finished.wait(1)
            assert len(calls) == 1, "queued request started after close"
            assert not bridge._client_request_queues
        finally:
            release.set()
            release_timer.join()
            socket.close()


def test_async_request_moves_state_hash_off_gui_thread_and_keeps_approval_signal_on_gui_thread(
    app, tmp_path, monkeypatch
):
    root, matrix = _patch_project(tmp_path)
    original_preview = PatchService.preview
    gui_thread = threading.get_ident()
    provider_threads = []
    signal_threads = []

    def project_provider():
        provider_threads.append(threading.get_ident())
        return matrix, {}

    def slow_preview(project_root, patch_id):
        time.sleep(0.1)
        return original_preview(project_root, patch_id)

    monkeypatch.setattr(PatchService, "preview", staticmethod(slow_preview))
    bridge = AgentBridgeServer(project_provider)
    bridge.start()
    bridge.bind_project(root)
    provider_threads.clear()
    bridge.approval_requested.connect(lambda approval_id, preview: signal_threads.append(threading.get_ident()))
    socket = _connect_socket(app, bridge)
    try:
        socket.write(
            json.dumps(
                {
                    "token": bridge.token,
                    "method": "request_apply_patch",
                    "params": {"patch_id": "agent_001"},
                }
            ).encode("utf-8")
            + b"\n"
        )
        assert socket.waitForBytesWritten(2000)
        response = _socket_responses(app, socket, 1)[0]
        assert response["ok"] is True
        assert _wait_for(app, lambda: bool(signal_threads))
        assert provider_threads and all(thread_id != gui_thread for thread_id in provider_threads)
        assert signal_threads == [gui_thread]
    finally:
        socket.close()
        bridge.close()


def test_socket_oversized_request_is_closed(app, tmp_path):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        socket = _connect_socket(app, bridge)
        try:
            payload = b"x" * (MAX_REQUEST_LINE_BYTES + 1)
            assert socket.write(payload) == len(payload)
            assert _wait_for(app, lambda: socket.state() == socket.SocketState.UnconnectedState, 3000)
        finally:
            socket.close()


@pytest.mark.parametrize("payload", [None, [], "request", 3])
def test_invalid_request_shape_returns_invalid_request(app, tmp_path, payload):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        response = bridge._handle_request(payload)
        assert response["ok"] is False
        assert response["error"]["code"] == "invalid_request"


@pytest.mark.parametrize("token", [None, 123, ""])
def test_missing_or_invalid_token_returns_unauthorized(app, tmp_path, token):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        response = bridge._handle_request({"token": token, "method": "project_inspect", "params": {}})
        assert response["ok"] is False
        assert response["error"]["code"] == "unauthorized"


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("project_inspect", []),
        ("preview_patch", {}),
        ("preview_patch", {"patch_id": 3}),
        ("request_apply_patch", {"patch_id": ""}),
        ("approval_status", {}),
        ("approval_status", {"approval_id": False}),
    ],
)
def test_invalid_parameters_return_invalid_parameters(app, tmp_path, method, params):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, method, params)
        assert response["ok"] is False
        assert response["error"]["code"] == "invalid_parameters"


def test_unbound_project_returns_project_not_bound(app, tmp_path):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        response = _request(bridge, "project_inspect")
        assert response["ok"] is False
        assert response["error"]["code"] == "project_not_bound"
    finally:
        bridge.close()


@pytest.mark.parametrize("method", ["missing_method", "export_project"])
def test_unknown_and_gui_export_methods_are_not_exposed(app, tmp_path, method):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, method, {"project_root": str(root)})
        assert response["ok"] is False
        assert response["error"]["code"] == "unknown_method"


def test_export_before_start_returns_bridge_not_listening(app, tmp_path):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    with pytest.raises(AgentError) as caught:
        bridge.export_project(tmp_path / "demo")
    assert caught.value.code == "bridge_not_listening"


def test_start_and_close_are_idempotent_and_closed_requests_are_typed(app, tmp_path):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    first = bridge.start()
    second = bridge.start()
    assert first == second
    bridge.close()
    bridge.close()
    response = _request(bridge, "project_inspect")
    assert response["ok"] is False
    assert response["error"]["code"] == "bridge_closed"


def test_close_does_not_remove_another_bridge_connection_file(app, tmp_path):
    root, matrix = _project(tmp_path)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    config_path = root / "agent-bridge.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["token"] = "another-bridge-token"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    bridge.close()
    assert json.loads(config_path.read_text(encoding="utf-8"))["token"] == "another-bridge-token"


def test_rebind_project_removes_previous_connection_file(app, tmp_path):
    first_root, matrix = _project(tmp_path)
    second_root = tmp_path / "second"
    ProjectStore(second_root).create(name="second", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        bridge.bind_project(first_root)
        bridge.bind_project(second_root)
        assert not (first_root / "agent-bridge.json").exists()
        config = json.loads((second_root / "agent-bridge.json").read_text(encoding="utf-8"))
        assert config["project_root"] == str(second_root.resolve())
        assert config["token"] == bridge.token
    finally:
        bridge.close()


def test_project_inspect_rejects_stale_prepared_request_after_rebind(app, tmp_path):
    first_root, matrix = _project(tmp_path)
    second_root = tmp_path / "second"
    ProjectStore(second_root).create(name="second", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        bridge.bind_project(first_root)
        failure, _, prepared = bridge._prepare_request(
            {"token": bridge.token, "method": "project_inspect", "params": {}}, actor="agent"
        )
        assert failure is None and prepared is not None
        bridge.bind_project(second_root)

        response, approval = bridge._execute_prepared_request(prepared)

        assert approval is None
        assert response["ok"] is False
        assert response["error"]["code"] == "stale_approval"
    finally:
        bridge.close()


def test_async_approval_completion_keeps_gui_responsive(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    gui_thread = threading.get_ident()
    apply_threads = []
    callback_threads = []
    completed = []
    original_apply = PatchService.apply

    def slow_apply(*args, **kwargs):
        apply_threads.append(threading.get_ident())
        time.sleep(0.15)
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(PatchService, "apply", staticmethod(slow_apply))
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]

        def on_completed(_approval_id, result):
            callback_threads.append(threading.get_ident())
            completed.append(result)

        started = time.monotonic()
        bridge.complete_approval_async(approval_id, True, on_completed)
        elapsed = time.monotonic() - started

        assert elapsed < 0.1
        assert _wait_for(app, lambda: bool(completed), timeout_ms=3000)
        assert completed[0]["status"] == "applied"
        assert apply_threads and apply_threads[0] != gui_thread
        assert callback_threads == [gui_thread]


def test_async_approval_rejects_rebind_while_transaction_runs(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    second_root = tmp_path / "second"
    ProjectStore(second_root).create(name="second", matrix=matrix)
    started = threading.Event()
    release = threading.Event()
    original_apply = PatchService.apply

    def blocked_apply(*args, **kwargs):
        started.set()
        assert release.wait(2)
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(PatchService, "apply", staticmethod(blocked_apply))
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        completed = []
        bridge.complete_approval_async(
            response["result"]["approval_id"], True, lambda _approval_id, result: completed.append(result)
        )
        assert started.wait(1)

        with pytest.raises(AgentError) as caught:
            bridge.bind_project(second_root)
        assert caught.value.code == "approval_in_progress"

        def unexpected_export(*args, **kwargs):
            raise AssertionError("export must not start while an approval is in progress")

        with monkeypatch.context() as export_patch:
            export_patch.setattr(SnapshotService, "create", unexpected_export)
            with pytest.raises(AgentError) as caught:
                bridge.export_project(tmp_path / "third")
            assert caught.value.code == "approval_in_progress"

        release.set()
        assert _wait_for(app, lambda: bool(completed), timeout_ms=3000)
        assert completed[0]["status"] == "applied"


def test_async_approval_does_not_overwrite_gui_edits(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    gui_matrix = matrix.copy()
    started = threading.Event()
    release = threading.Event()
    original_apply = PatchService.apply

    def blocked_apply(*args, **kwargs):
        started.set()
        assert release.wait(2)
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(PatchService, "apply", staticmethod(blocked_apply))
    bridge = AgentBridgeServer(lambda: (gui_matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    try:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        completed = []
        updated = []
        bridge.project_updated.connect(lambda updated_matrix, results: updated.append((updated_matrix, results)))
        bridge.complete_approval_async(
            response["result"]["approval_id"], True, lambda _approval_id, result: completed.append(result)
        )
        assert started.wait(1)
        gui_matrix.raw_data[0, 0] = 99.0
        release.set()

        assert _wait_for(app, lambda: bool(completed), timeout_ms=3000)
        assert completed[0]["status"] == "applied"
        assert completed[0]["notification_error"]["code"] == "gui_data_changed"
        assert updated == []
    finally:
        release.set()
        bridge.close()


def test_close_suppresses_async_approval_callback(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    started = threading.Event()
    release = threading.Event()
    original_apply = PatchService.apply

    def blocked_apply(*args, **kwargs):
        started.set()
        assert release.wait(2)
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(PatchService, "apply", staticmethod(blocked_apply))
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
    completed = []
    bridge.complete_approval_async(
        response["result"]["approval_id"], True, lambda _approval_id, result: completed.append(result)
    )
    assert started.wait(1)

    release_timer = threading.Timer(0.05, release.set)
    release_timer.start()
    bridge.close()
    release_timer.join()
    app.processEvents()

    assert completed == []


def test_successful_apply_allows_immediate_rollback_request(app, tmp_path):
    root, matrix = _patch_project(tmp_path)
    state = {"matrix": matrix, "results": {}}
    bridge = AgentBridgeServer(lambda: (state["matrix"], state["results"]))
    bridge.start()
    bridge.bind_project(root)
    try:

        def on_project_updated(updated_matrix, results):
            state["matrix"] = updated_matrix
            state["results"] = results

        bridge.project_updated.connect(on_project_updated)
        applied_response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        applied = bridge.complete_approval(applied_response["result"]["approval_id"], True)
        assert applied["status"] == "applied"

        rollback_response = _request(bridge, "request_rollback_patch", {"patch_id": "agent_001"})

        assert rollback_response["ok"] is True, rollback_response
        assert rollback_response["result"]["status"] == "pending"
        rolled_back = bridge.complete_approval(rollback_response["result"]["approval_id"], True)
        assert rolled_back["status"] == "rolled_back"
    finally:
        bridge.close()


def test_apply_request_waits_for_user_approval(app, tmp_path):
    root, matrix = _patch_project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        seen = []
        updated = []
        bridge.approval_requested.connect(lambda approval_id, preview: seen.append((approval_id, preview)))
        bridge.project_updated.connect(lambda matrix, results: updated.append((matrix, results)))
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        assert response["ok"] is True
        assert response["result"]["status"] == "pending"
        app.processEvents()
        assert seen and not (root / "results" / "run_001.json").exists()

        completed = bridge.complete_approval(response["result"]["approval_id"], True)
        assert completed["status"] == "applied", completed.get("error") or completed
        assert (root / "results" / "run_001.json").exists()
        assert updated and "run_001" in updated[0][1]
        assert updated[0][0] is not matrix
        np.testing.assert_array_equal(updated[0][0].data, matrix.data)
        approval_entry = next(entry for entry in _audit_entries(root) if entry["tool"] == "patch_apply")
        assert approval_entry["approval_id"] == response["result"]["approval_id"]
        assert approval_entry["status"] == "succeeded"


def test_rollback_request_waits_for_user_approval(app, tmp_path):
    root, matrix = _patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")
    with _running_bridge(root, matrix) as bridge:
        seen = []
        updated = []
        bridge.approval_requested.connect(lambda approval_id, preview: seen.append((approval_id, preview)))
        bridge.project_updated.connect(lambda matrix, results: updated.append((matrix, results)))
        response = _request(bridge, "request_rollback_patch", {"patch_id": "agent_001"})
        assert response["ok"] is True
        app.processEvents()
        assert seen and seen[0][1]["action"] == "rollback"
        completed = bridge.complete_approval(response["result"]["approval_id"], True)
        assert completed["status"] == "rolled_back"
        assert not (root / "results" / "run_001.json").exists()
        assert updated and updated[0][1] == {}
        approval_entry = next(entry for entry in _audit_entries(root) if entry["tool"] == "patch_rollback")
        assert approval_entry["approval_id"] == response["result"]["approval_id"]
        assert approval_entry["status"] == "succeeded"


def test_approval_rejection_is_audited_without_applying(app, tmp_path):
    root, matrix = _patch_project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        completed = bridge.complete_approval(approval_id, False)
        assert completed["status"] == "rejected"
        assert not (root / "results" / "run_001.json").exists()
        approval_entry = next(entry for entry in _audit_entries(root) if entry["tool"] == "patch_approval")
        assert approval_entry["approval_id"] == approval_id
        assert approval_entry["status"] == "rejected"


def test_approval_failure_is_audited_without_project_updated(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)

    def fail_apply(project_root, patch_id, approval_id, *, expected_patch_hash=None):
        raise AgentError("apply_failed", "Simulated apply failure")

    monkeypatch.setattr(PatchService, "apply", staticmethod(fail_apply))
    with _running_bridge(root, matrix) as bridge:
        updated = []
        bridge.project_updated.connect(lambda matrix, results: updated.append((matrix, results)))
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        completed = bridge.complete_approval(approval_id, True)
        assert completed["status"] == "failed"
        assert completed["error"]["code"] == "apply_failed"
        assert updated == []
        approval_entry = next(entry for entry in _audit_entries(root) if entry["tool"] == "patch_approval")
        assert approval_entry["approval_id"] == approval_id
        assert approval_entry["status"] == "failed"


def test_audit_never_persists_bridge_token(app, tmp_path):
    root, matrix = _project(tmp_path)
    with _running_bridge(root, matrix) as bridge:
        assert _request(bridge, "project_inspect")["ok"] is True
        response = _request(bridge, bridge.token)
        assert response["error"]["code"] == "unknown_method"
        audit_text = (root / "audit.jsonl").read_text(encoding="utf-8")
        assert bridge.token not in audit_text
        assert bridge.token not in [entry["tool"] for entry in _audit_entries(root)]


def test_rebind_rejects_pending_approval_without_mutating_old_project(app, tmp_path):
    first_root, matrix = _patch_project(tmp_path)
    second_root = tmp_path / "second"
    ProjectStore(second_root).create(name="second", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    updated = []
    bridge.project_updated.connect(lambda matrix, results: updated.append((matrix, results)))
    try:
        bridge.bind_project(first_root)
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        bridge.bind_project(second_root)

        with pytest.raises(AgentError) as caught:
            bridge.complete_approval(approval_id, True)
        assert caught.value.code == "stale_approval"
        assert not (first_root / "results" / "run_001.json").exists()
        assert updated == []
        status = _request(bridge, "approval_status", {"approval_id": approval_id})
        assert status["ok"] is True
        assert status["result"]["status"] == "rejected"
        assert status["result"]["error"]["code"] == "stale_approval"
    finally:
        bridge.close()


def test_notification_failure_preserves_committed_approval(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)

    def fail_results(self):
        raise RuntimeError("results unavailable")

    monkeypatch.setattr(ProjectStore, "load_results", fail_results)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        completed = bridge.complete_approval(response["result"]["approval_id"], True)
        assert completed["status"] == "applied"
        assert completed["result"]["status"] == "applied"
        assert completed["notification_error"]["code"] == "notification_failed"
        assert (root / "results" / "run_001.json").exists()
        notification_entry = next(entry for entry in _audit_entries(root) if entry["tool"] == "patch_notification")
        assert notification_entry["approval_id"] == response["result"]["approval_id"]
        assert notification_entry["status"] == "failed"


def test_request_apply_audit_failure_preserves_pending_approval(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)

    def fail_audit(*args, **kwargs):
        raise OSError("audit unavailable")

    monkeypatch.setattr(AuditLog, "record", fail_audit)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        assert response["ok"] is True
        assert response["result"]["status"] == "pending"
        assert response["audit_error"]["code"] == "audit_failed"
        status = _request(bridge, "approval_status", {"approval_id": response["result"]["approval_id"]})
        assert status["ok"] is True
        assert status["result"]["patch_id"] == "agent_001"
        assert status["result"]["status"] == "pending"


def test_request_rollback_audit_failure_preserves_pending_approval(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    PatchService.apply(root, "agent_001", "approval_001")

    def fail_audit(*args, **kwargs):
        raise OSError("audit unavailable")

    monkeypatch.setattr(AuditLog, "record", fail_audit)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "request_rollback_patch", {"patch_id": "agent_001"})
        assert response["ok"] is True
        assert response["result"]["status"] == "pending"
        assert response["audit_error"]["code"] == "audit_failed"
        status = _request(bridge, "approval_status", {"approval_id": response["result"]["approval_id"]})
        assert status["ok"] is True
        assert status["result"]["status"] == "pending"


def test_post_commit_audit_failure_preserves_committed_approval(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    original_record = AuditLog.record

    def fail_approval_audit(self, tool, actor, status, details=None, approval_id=None):
        if tool == "patch_approval":
            raise OSError("approval audit unavailable")
        return original_record(self, tool, actor, status, details, approval_id)

    monkeypatch.setattr(AuditLog, "record", fail_approval_audit)
    with _running_bridge(root, matrix) as bridge:
        updated = []
        bridge.project_updated.connect(lambda matrix, results: updated.append((matrix, results)))
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        completed = bridge.complete_approval(response["result"]["approval_id"], True)
        assert completed["status"] == "applied"
        assert completed["result"]["status"] == "applied"
        assert completed["audit_error"]["code"] == "audit_failed"
        assert updated and "run_001" in updated[0][1]


def test_audit_failure_preserves_primary_error(app, tmp_path, monkeypatch):
    root, matrix = _project(tmp_path)

    def fail_audit(*args, **kwargs):
        raise OSError("audit unavailable")

    monkeypatch.setattr(AuditLog, "record", fail_audit)
    with _running_bridge(root, matrix) as bridge:
        response = _request(bridge, "missing_method")
        assert response["ok"] is False
        assert response["error"]["code"] == "unknown_method"
        assert response["audit_error"]["code"] == "audit_failed"


def test_approval_is_rejected_when_gui_data_changes_after_export(app, tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0], [2.0]], col_labels=["x"])
    state = {"matrix": matrix, "results": {}}
    bridge = AgentBridgeServer(lambda: (state["matrix"], state["results"]))
    bridge.start()
    try:
        bridge.export_project(root)
        work = SnapshotService(ProjectStore(root)).create_working_copy("before_agent_001", "agent_001")
        (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
        PatchService.create(root, "before_agent_001", "agent_001", "agent_001")
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]

        state["matrix"].raw_data[0, 0] = 99.0
        status = _request(bridge, "approval_status", {"approval_id": approval_id})
        assert status["result"]["status"] == "rejected"
        assert status["result"]["error"]["code"] == "stale_approval"
        with pytest.raises(AgentError) as caught:
            bridge.complete_approval(approval_id, True)
        assert caught.value.code == "stale_approval"
        assert not (root / "results" / "run_001.json").exists()
    finally:
        bridge.close()


def test_failed_export_preserves_previous_binding_and_pending_approval(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    second_root = tmp_path / "second"
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        bridge.bind_project(root)
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]

        def fail_snapshot(*args, **kwargs):
            raise OSError("snapshot disk full")

        monkeypatch.setattr(SnapshotService, "create", fail_snapshot)
        with pytest.raises(OSError, match="snapshot disk full"):
            bridge.export_project(second_root)

        assert bridge._project_root == root
        assert (root / "agent-bridge.json").exists()
        assert not second_root.exists()
        assert bridge._approval_status(approval_id)["status"] == "pending"
    finally:
        bridge.close()


def test_failed_export_binding_cleans_up_new_project(app, tmp_path, monkeypatch):
    root, matrix = _project(tmp_path)
    second_root = tmp_path / "second"
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        bridge.bind_project(root)

        def fail_bind(project_root, **kwargs):
            raise OSError("binding failed")

        monkeypatch.setattr(bridge, "bind_project", fail_bind)
        with pytest.raises(OSError, match="binding failed"):
            bridge.export_project(second_root)

        assert bridge._project_root == root
        assert (root / "agent-bridge.json").exists()
        assert not second_root.exists()
    finally:
        bridge.close()


def test_failed_export_hash_preserves_binding_and_allows_retry(app, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    second_root = tmp_path / "second"
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        bridge.bind_project(root)
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        approval_id = response["result"]["approval_id"]
        original_hash = ProjectStore.hash

        def fail_hash(store):
            if store.root == second_root:
                raise OSError("hash failed")
            return original_hash(store)

        with monkeypatch.context() as patch:
            patch.setattr(ProjectStore, "hash", fail_hash)
            with pytest.raises(OSError, match="hash failed"):
                bridge.export_project(second_root)

        assert bridge._project_root == root
        assert (root / "agent-bridge.json").exists()
        assert not second_root.exists()
        assert bridge._approval_status(approval_id)["status"] == "pending"

        exported = bridge.export_project(second_root)
        assert exported["snapshot_id"] == "before_agent_001"
        assert (second_root / "project.json").is_file()
    finally:
        bridge.close()


def test_gui_restores_original_cache_keys_after_apply(app, tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0], [2.0]], col_labels=["x"])
    initial_results = {"pca_result": {"score": 1}, "bad/key": {"score": 2}}
    bridge = AgentBridgeServer(lambda: (matrix, initial_results))
    bridge.start()
    try:
        bridge.export_project(root)
        work = SnapshotService(ProjectStore(root)).create_working_copy("before_agent_001", "agent_001")
        (work / "results" / "run_001.json").write_text('{"status":"succeeded"}', encoding="utf-8")
        PatchService.create(root, "before_agent_001", "agent_001", "agent_001")
        response = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        updated = []
        bridge.project_updated.connect(lambda updated_matrix, results: updated.append(results))

        completed = bridge.complete_approval(response["result"]["approval_id"], True)

        assert completed["status"] == "applied"
        assert updated[0]["pca_result"] == {"score": 1}
        assert updated[0]["bad/key"] == {"score": 2}
        assert updated[0]["run_001"] == {"status": "succeeded"}
    finally:
        bridge.close()


def test_gui_export_agent_run_apply_flow(app, tmp_path):
    root = tmp_path / "demo"
    matrix = DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    try:
        exported = bridge.export_project(root)
        assert exported["snapshot_id"] == "before_agent_001"
        store = ProjectStore(root)
        work = SnapshotService(store).create_working_copy("before_agent_001", "agent_001")
        record = AnalysisService().run(work, "pca", {"n_components": 2})
        ArtifactService().save(work, record, record.payload, ProjectStore(work).load().matrix)
        PatchService.create(root, "before_agent_001", "agent_001", "agent_001")
        requested = _request(bridge, "request_apply_patch", {"patch_id": "agent_001"})
        assert requested["ok"] is True
        applied = bridge.complete_approval(requested["result"]["approval_id"], True)
        assert applied["status"] == "applied"
        assert (root / "results" / f"{record.run_id}.json").exists()
        assert (root / "figures" / f"{record.run_id}_pca_scores.png").exists()
    finally:
        bridge.close()
