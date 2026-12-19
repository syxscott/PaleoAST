from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from config.constants import DataType
from models.data_matrix import DataMatrix
from models.state_manager import StateManager
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from views.agent_bridge import AgentBridgeServer
from views.ui_main_window import MainWindow

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def _wait_until(app, predicate, timeout_ms=3000):
    loop = QEventLoop()
    poll = QTimer()
    deadline = QTimer()
    poll.setInterval(10)
    deadline.setSingleShot(True)

    def check():
        app.processEvents()
        if predicate():
            loop.quit()

    poll.timeout.connect(check)
    deadline.timeout.connect(loop.quit)
    deadline.start(timeout_ms)
    poll.start()
    loop.exec()
    poll.stop()
    deadline.stop()
    return predicate()


def _child_env():
    env = os.environ.copy()
    env.update(
        {
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "QT_QPA_PLATFORM": "offscreen",
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def _run_child(script):
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def _run_child_after_marker(script: str, marker: str = "closed"):
    """Run a child and time only from its marker line to process exit.

    Timing the whole subprocess mixes interpreter startup and imports into the
    result; on a loaded macOS runner those vary by more than a second. The child
    prints its own monotonic timestamp with the marker, so reader-thread
    scheduling cannot move the start point.
    """

    process = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    marker_at: list[float] = []

    def read_stdout() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            stdout_lines.append(line)
            stripped = line.strip()
            if stripped.startswith(marker + " "):
                try:
                    marker_at.append(float(stripped[len(marker) + 1 :]))
                except ValueError:
                    pass

    def read_stderr() -> None:
        assert process.stderr is not None
        stderr_lines.extend(process.stderr.readlines())

    stdout_thread = threading.Thread(target=read_stdout, daemon=True)
    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    try:
        process.wait(timeout=15)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)
    exited_at = time.monotonic()
    return {
        "returncode": process.returncode,
        "stdout": "".join(stdout_lines),
        "stderr": "".join(stderr_lines),
        "marker_to_exit": None if not marker_at else max(0.0, exited_at - marker_at[0]),
    }


def test_queued_approval_after_bridge_deletion_does_not_crash(qapp):
    script = r"""
from collections import deque
from concurrent.futures import Future
import time

from PyQt6 import sip
from PyQt6.QtNetwork import QTcpSocket
from PyQt6.QtWidgets import QApplication

from views.agent_bridge import AgentBridgeServer

app = QApplication([])
bridge = AgentBridgeServer(lambda: (None, {}))
bridge.start()
client = QTcpSocket()
client.connectToHost("127.0.0.1", bridge.port)
assert client.waitForConnected(2000)
deadline = time.monotonic() + 2
while not bridge._clients and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.01)
assert bridge._clients
server_socket = next(iter(bridge._clients))
bridge._client_request_queues[server_socket] = deque()
future = Future()
future.set_result(
    ({"ok": True, "result": {}}, ("approval-1", {"action": "apply", "patch_id": "agent_001"}))
)
bridge._on_request_completed(server_socket, future)
bridge.close()
sip.delete(bridge)
app.processEvents()
client.close()
"""
    result = _run_child(script)
    assert result.returncode == 0, os.linesep.join(
        [
            f"child exited {result.returncode}",
            f"stdout: {result.stdout}",
            f"stderr: {result.stderr}",
        ]
    )


def test_worker_completion_after_bridge_deletion_does_not_crash(qapp):
    script = r"""
import threading

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication

from views.agent_bridge import AgentBridgeServer

app = QApplication([])
bridge = AgentBridgeServer(lambda: (None, {}))
bridge.start()
entered = threading.Event()
release = threading.Event()


def slow_work(approval_id, prepared, approved):
    entered.set()
    release.wait(3)
    return {"approval": {"status": "rejected"}}


bridge._execute_approval_work = slow_work
future = bridge._executor.submit(bridge._run_approval_work, "approval-1", {}, True)
assert entered.wait(2)
sip.delete(bridge)
release.set()
future.result(timeout=2)
bridge._executor.shutdown(wait=True)
app.processEvents()
"""
    result = _run_child(script)
    assert result.returncode == 0, os.linesep.join(
        [
            f"child exited {result.returncode}",
            f"stdout: {result.stdout}",
            f"stderr: {result.stderr}",
        ]
    )


def test_prepare_request_does_not_hash_gui_state_on_caller_thread(qapp):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    calls = []

    def slow_provider():
        calls.append(threading.get_ident())
        time.sleep(0.30)
        return matrix, {}

    bridge = AgentBridgeServer(slow_provider)
    bridge.start()
    try:
        started = time.monotonic()
        response, close_after_response, prepared = bridge._prepare_request(
            {"token": bridge.token, "method": "project_inspect", "params": {}},
            actor="agent",
        )
        elapsed = time.monotonic() - started
        assert response is None
        assert close_after_response is False
        assert prepared is not None
        assert elapsed < 0.20, f"_prepare_request blocked the caller for {elapsed:.3f}s"
        assert calls == []
    finally:
        bridge.close()


def _record_metadata_edit(window, scope, index, values):
    handler = getattr(MainWindow, "_on_agent_metadata_changed", None)
    if handler is not None:
        handler(window, scope, index, values)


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


def test_handle_request_async_keeps_gui_responsive(qapp, tmp_path, monkeypatch):
    root, matrix = _patch_project(tmp_path)
    provider_calls = []
    preview_calls = []
    delay_provider = False

    def provider():
        provider_calls.append(threading.get_ident())
        if delay_provider:
            time.sleep(0.30)
        return matrix, {}

    original_preview = PatchService.preview

    def slow_preview(project_root, patch_id):
        preview_calls.append(threading.get_ident())
        time.sleep(0.30)
        return original_preview(project_root, patch_id)

    monkeypatch.setattr(PatchService, "preview", staticmethod(slow_preview))
    bridge = AgentBridgeServer(provider)
    bridge.start()
    bridge.bind_project(root)
    provider_calls.clear()
    delay_provider = True
    responses = []
    errors = []
    timer_fired = []
    gui_thread = threading.get_ident()
    try:
        assert hasattr(bridge, "handle_request_async"), "Bridge lacks an asynchronous GUI request API"
        started = time.monotonic()
        QTimer.singleShot(50, lambda: timer_fired.append(time.monotonic() - started))
        bridge.handle_request_async(
            {
                "token": bridge.token,
                "method": "preview_patch",
                "params": {"patch_id": "agent_001"},
            },
            responses.append,
            errors.append,
            actor="gui",
        )
        assert _wait_until(qapp, lambda: bool(responses or errors))
        assert not errors
        assert responses[0]["ok"] is True
        assert timer_fired and timer_fired[0] < 0.25, timer_fired
        assert provider_calls and all(thread_id != gui_thread for thread_id in provider_calls)
        assert preview_calls and all(thread_id != gui_thread for thread_id in preview_calls)
    finally:
        bridge.close()


def test_export_project_async_keeps_gui_responsive(qapp, tmp_path, monkeypatch):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    snapshot_threads = []
    original_create = SnapshotService.create

    def slow_create(self, snapshot_id):
        snapshot_threads.append(threading.get_ident())
        time.sleep(0.30)
        return original_create(self, snapshot_id)

    monkeypatch.setattr(SnapshotService, "create", slow_create)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    results = []
    errors = []
    timer_fired = []
    gui_thread = threading.get_ident()
    try:
        assert hasattr(bridge, "export_project_async"), "Bridge lacks an asynchronous export API"
        started = time.monotonic()
        QTimer.singleShot(50, lambda: timer_fired.append(time.monotonic() - started))
        bridge.export_project_async(tmp_path / "exported", results.append, errors.append)
        assert _wait_until(qapp, lambda: bool(results or errors))
        assert not errors
        assert results[0]["snapshot_id"] == "before_agent_001"
        assert (tmp_path / "exported" / "project.json").is_file()
        assert timer_fired and timer_fired[0] < 0.25, timer_fired
        assert snapshot_threads and all(thread_id != gui_thread for thread_id in snapshot_threads)
    finally:
        bridge.close()


def test_agent_export_includes_gui_row_groups_and_column_metadata(qapp, tmp_path):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        row_labels=["r1", "r2", "r3", "r4"],
        col_labels=["x", "y"],
        specimen_metadata=[{"collector": "one"}, {"collector": "two"}, {"collector": "three"}, {"collector": "four"}],
        column_metadata={"x": {"data_type": "nominal", "units": "mm"}, "y": {"data_type": "ordinal"}},
    )
    state.set_data_matrix(matrix, mark_modified=False)
    for index, group in enumerate(["A", "A", "B", "B"]):
        state.set_row_metadata(index, {"group": group})
        _record_metadata_edit(window, "row", index, {"group": group})
    state.set_col_metadata(0, {"data_type": "count"})
    _record_metadata_edit(window, "column", 0, {"data_type": "count"})

    bridge = AgentBridgeServer(window._agent_project_provider)
    bridge.start()
    try:
        root = tmp_path / "metadata-export"
        bridge.export_project(root)
        exported = ProjectStore(root).load().matrix
        assert [entry.get("group") for entry in exported.specimen_metadata] == ["A", "A", "B", "B"]
        assert [entry.get("collector") for entry in exported.specimen_metadata] == ["one", "two", "three", "four"]
        assert exported.get_column_metadata("x")["data_type"] == "count"
        assert exported.get_column_metadata("x")["units"] == "mm"
        assert exported.get_column_metadata("y")["data_type"] == "ordinal"
    finally:
        bridge.close()
        state.clear()
        StateManager.reset_instance()


def test_agent_export_preserves_duplicate_column_metadata(qapp, tmp_path):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0, 2.0]],
        col_labels=["x", "x"],
        column_metadata=[{"data_type": "count"}, {"data_type": "nominal"}],
    )
    state.set_data_matrix(matrix, mark_modified=False)
    state.set_col_metadata(1, {"data_type": "ordinal"})
    _record_metadata_edit(window, "column", 1, {"data_type": "ordinal"})

    bridge = AgentBridgeServer(window._agent_project_provider)
    bridge.start()
    try:
        root = tmp_path / "duplicate-column-export"
        bridge.export_project(root)
        exported = ProjectStore(root).load().matrix
        assert exported.get_column_metadata(0)["data_type"] == "count"
        assert exported.get_column_metadata(1)["data_type"] == "ordinal"
    finally:
        bridge.close()
        state.clear()
        StateManager.reset_instance()


def test_agent_export_preserves_matrix_metadata_without_explicit_edits(qapp):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0, 2.0]],
        col_labels=["x", "y"],
        column_metadata={
            "x": {
                "data_type": "nominal",
                "color": "#123456",
                "marker": "s",
                "units": "mm",
                "description": "measured length",
            },
            "y": {"data_type": "ordinal", "color": "#abcdef"},
        },
    )
    state.set_data_matrix(matrix, mark_modified=False)

    exported, _results = window._agent_project_provider()

    assert exported.get_column_metadata("x") == {
        "data_type": "nominal",
        "color": "#123456",
        "marker": "s",
        "units": "mm",
        "description": "measured length",
    }
    assert exported.get_column_metadata("y") == {"data_type": "ordinal", "color": "#abcdef"}


def test_agent_export_honors_explicit_column_type_reset_to_continuous(qapp):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0]],
        col_labels=["x"],
        column_metadata={"x": {"data_type": "nominal", "units": "mm"}},
    )
    state.set_data_matrix(matrix, mark_modified=False)
    state.set_col_metadata(0, {"data_type": DataType.CONTINUOUS})
    _record_metadata_edit(window, "column", 0, {"data_type": DataType.CONTINUOUS})

    exported, _results = window._agent_project_provider()

    assert exported.get_column_metadata("x")["data_type"] == DataType.CONTINUOUS
    assert exported.get_column_metadata("x")["units"] == "mm"


def test_close_with_timeout_is_bounded(qapp):
    bridge = AgentBridgeServer(lambda: (None, {}))
    bridge.start()
    entered = threading.Event()
    release = threading.Event()

    def blocked_work():
        entered.set()
        release.wait(3)

    future = bridge._submit_async(blocked_work, lambda _result: None, lambda _exc: None)
    try:
        assert entered.wait(1)
        started = time.monotonic()
        drained = bridge.close(timeout_ms=50)
        elapsed = time.monotonic() - started
        assert drained is False
        # The worker is blocked for 3 s, so returning at all proves close did
        # not join it. The 50 ms wait is a lower bound, not a scheduling
        # guarantee: a loaded macOS runner measured 206 ms. Keep a wide ceiling
        # that still catches an accidental unbounded join.
        assert elapsed < 0.50, f"bounded close blocked for {elapsed:.3f}s"
        release.set()
        future.result(timeout=2)
        assert bridge.close(timeout_ms=1000) is True
    finally:
        release.set()
        future.result(timeout=2)
        bridge.close()


def test_agent_export_preserves_explicit_metadata_after_undo(qapp):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0]],
        col_labels=["x"],
        column_metadata={"x": {"data_type": "nominal", "units": "mm"}},
    )
    state.set_data_matrix(matrix, mark_modified=False)
    state.set_col_metadata(0, {"data_type": DataType.CONTINUOUS})
    _record_metadata_edit(window, "column", 0, {"data_type": DataType.CONTINUOUS})
    state.set_data_matrix(DataMatrix([[2.0]], col_labels=["x"]), mark_modified=False)
    state.undo()
    window._update_ui_state = lambda: None
    window._on_undo_stack_changed()

    exported, _results = window._agent_project_provider()

    assert exported.get_column_metadata("x")["data_type"] == DataType.CONTINUOUS
    assert exported.get_column_metadata("x")["units"] == "mm"


def test_close_timeout_does_not_wait_for_slow_request_worker(qapp, monkeypatch):
    bridge = AgentBridgeServer(lambda: (None, {}))
    bridge.start()
    entered = threading.Event()
    release = threading.Event()

    def blocked_execute(_prepared):
        entered.set()
        release.wait(2)
        return {"ok": True, "result": {}}, None

    monkeypatch.setattr(bridge, "_execute_prepared_request", blocked_execute)
    future = bridge.handle_request_async(
        {"token": bridge.token, "method": "project_inspect", "params": {}},
        lambda _result: None,
        lambda _exc: None,
    )
    release_timer = threading.Timer(1.0, release.set)
    release_timer.daemon = True
    release_timer.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        drained = bridge.close(timeout_ms=50)
        elapsed = time.monotonic() - started
        assert elapsed < 0.50, f"close blocked for {elapsed:.3f}s"
        assert drained is False
    finally:
        release.set()
        release_timer.cancel()
        future.result(timeout=2)
        bridge.close()


def test_close_timeout_does_not_wait_for_slow_gui_state_hash(qapp):
    entered = threading.Event()
    release = threading.Event()

    def slow_provider():
        entered.set()
        release.wait(2)
        return None, {}

    bridge = AgentBridgeServer(slow_provider)
    bridge.start()
    future = bridge.handle_request_async(
        {"token": bridge.token, "method": "project_inspect", "params": {}},
        lambda _result: None,
        lambda _exc: None,
    )
    release_timer = threading.Timer(1.0, release.set)
    release_timer.daemon = True
    release_timer.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        drained = bridge.close(timeout_ms=50)
        elapsed = time.monotonic() - started
        assert elapsed < 0.50, f"close blocked for {elapsed:.3f}s"
        assert drained is False
    finally:
        release.set()
        release_timer.cancel()
        future.result(timeout=2)
        bridge.close()


def test_bridge_worker_does_not_keep_process_alive_after_close(qapp):
    baseline_script = r"""
import time
from PyQt6.QtWidgets import QApplication
from views.agent_bridge import AgentBridgeServer

app = QApplication([])
bridge = AgentBridgeServer(lambda: (None, {}))
bridge.start()
bridge.close()
print(f"closed {time.monotonic()}", flush=True)
"""
    script = r"""
import threading
import time
from PyQt6.QtWidgets import QApplication
from views.agent_bridge import AgentBridgeServer

app = QApplication([])
bridge = AgentBridgeServer(lambda: (None, {}))
bridge.start()
entered = threading.Event()


def slow_work():
    entered.set()
    time.sleep(3)


bridge._executor.submit(slow_work)
assert entered.wait(1)
bridge.close()
print(f"closed {time.monotonic()}", flush=True)
"""
    baseline = _run_child_after_marker(baseline_script)
    result = _run_child_after_marker(script)
    assert baseline["returncode"] == 0, os.linesep.join([baseline["stdout"], baseline["stderr"]])
    assert result["returncode"] == 0, os.linesep.join([result["stdout"], result["stderr"]])
    assert "closed" in result["stdout"]
    assert baseline["marker_to_exit"] is not None
    assert result["marker_to_exit"] is not None
    # The worker sleeps for 3 s. A daemon thread must not delay process exit
    # after close(); measuring from the marker excludes interpreter startup and
    # import noise, which on macOS CI can vary by more than a second.
    assert result["marker_to_exit"] < baseline["marker_to_exit"] + 0.75, (
        f"slow worker added {result['marker_to_exit'] - baseline['marker_to_exit']:.3f}s to process exit "
        f"(baseline {baseline['marker_to_exit']:.3f}s, slow {result['marker_to_exit']:.3f}s)"
    )


def test_restart_suppresses_previous_async_completion(qapp):
    bridge = AgentBridgeServer(lambda: (None, {}))
    bridge.start()
    entered = threading.Event()
    release = threading.Event()
    callbacks = []
    errors = []

    def blocked_work():
        entered.set()
        release.wait(2)
        return "old-result"

    future = bridge._submit_async(blocked_work, callbacks.append, errors.append)
    try:
        assert entered.wait(1)
        bridge.close()
        bridge.start()
        release.set()
        future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)
        assert callbacks == []
        assert errors == []
    finally:
        release.set()
        if not future.done():
            future.result(timeout=2)
        bridge.close()


def test_restart_suppresses_previous_request_approval(qapp, monkeypatch):
    bridge = AgentBridgeServer(lambda: (None, {}))
    bridge.start()
    entered = threading.Event()
    release = threading.Event()
    approvals = []

    def blocked_execute(_prepared):
        entered.set()
        release.wait(2)
        return {"ok": True, "result": {"approval_id": "old-approval"}}, (
            "old-approval",
            {"action": "apply", "patch_id": "agent_001"},
        )

    monkeypatch.setattr(bridge, "_execute_prepared_request", blocked_execute)
    bridge.approval_requested.connect(lambda approval_id, preview: approvals.append((approval_id, preview)))
    future = bridge.handle_request_async(
        {"token": bridge.token, "method": "request_apply_patch", "params": {"patch_id": "agent_001"}},
        lambda _result: None,
        lambda _exc: None,
    )
    try:
        assert entered.wait(1)
        bridge.close()
        bridge.start()
        release.set()
        future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)
        assert approvals == []
    finally:
        release.set()
        if not future.done():
            future.result(timeout=2)
        bridge.close()


def test_restart_suppresses_previous_approval_completion(qapp, tmp_path, monkeypatch):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge._project_root = tmp_path
    state_hash = bridge._gui_state_digest(matrix, {})
    bridge._gui_state_hash = state_hash
    bridge._approvals["old-approval"] = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "pending",
        "project_root": str(tmp_path),
        "gui_state_hash": state_hash,
    }
    entered = threading.Event()
    release = threading.Event()
    updates = []
    callbacks = []

    def blocked_approval(_approval_id, prepared, _approved):
        entered.set()
        release.wait(2)
        approval = dict(prepared)
        approval["status"] = "applied"
        return {"approval": approval, "project": matrix, "results": {}}

    monkeypatch.setattr(bridge, "_execute_approval_work", blocked_approval)
    bridge.project_updated.connect(lambda project, results: updates.append((project, results)))
    bridge.complete_approval_async("old-approval", True, lambda *args: callbacks.append(args))
    future = bridge._approval_futures["old-approval"]
    try:
        assert entered.wait(1)
        bridge.close()
        bridge.start()
        release.set()
        future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)
        assert updates == []
        assert callbacks == []
    finally:
        release.set()
        if not future.done():
            future.result(timeout=2)
        bridge.close()


def test_close_event_does_not_wait_for_bridge_worker(qapp):
    state = StateManager.get_instance()
    state.clear()
    bridge = AgentBridgeServer(lambda: (None, {}))
    bridge.start()
    release = threading.Event()
    future = bridge._executor.submit(release.wait, 3)
    release_timer = threading.Timer(0.40, release.set)
    release_timer.daemon = True
    release_timer.start()

    window = MainWindow.__new__(MainWindow)
    window._state = state
    window._agent_bridge = bridge
    window._save_settings = MagicMock()
    window._status_timer = MagicMock()
    window._drain_thread_pool = MagicMock(return_value=True)
    event = MagicMock()
    timer_fired = []
    try:
        started = time.monotonic()
        QTimer.singleShot(50, lambda: timer_fired.append(time.monotonic() - started))
        window.closeEvent(event)
        elapsed = time.monotonic() - started
        assert _wait_until(qapp, lambda: bool(timer_fired), timeout_ms=500)
        assert elapsed < 0.50, f"closeEvent blocked for {elapsed:.3f}s"
        assert timer_fired and timer_fired[0] < 0.25, timer_fired
        event.accept.assert_called_once_with()
        assert window._agent_bridge is None
    finally:
        release.set()
        release_timer.cancel()
        future.result(timeout=2)
        bridge.close()
        state.clear()
        StateManager.reset_instance()


def test_restart_fails_in_progress_approval_and_allows_retry(qapp, tmp_path, monkeypatch):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "old-project"
    ProjectStore(root).create(name="old-project", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    state_hash = bridge._gui_state_digest(matrix, {})
    bridge._approvals["approval-1"] = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "pending",
        "project_root": str(root),
        "gui_state_hash": state_hash,
    }
    old_entered = threading.Event()
    old_release = threading.Event()
    new_entered = threading.Event()
    new_release = threading.Event()
    old_callbacks = []
    new_callbacks = []
    updates = []
    calls = 0

    def approval_work(_approval_id, prepared, _approved):
        nonlocal calls
        calls += 1
        if calls == 1:
            old_entered.set()
            assert old_release.wait(3)
        else:
            new_entered.set()
            assert new_release.wait(3)
        approval = dict(prepared)
        approval["status"] = "applied"
        return {"approval": approval, "project": matrix, "results": {}}

    monkeypatch.setattr(bridge, "_execute_approval_work", approval_work)
    bridge.project_updated.connect(lambda project, results: updates.append((project, results)))
    bridge.complete_approval_async("approval-1", True, lambda *args: old_callbacks.append(args))
    old_future = bridge._approval_futures["approval-1"]
    new_future = None
    try:
        assert old_entered.wait(1)
        bridge.close()
        bridge.start()

        failed = bridge._approval_status("approval-1")
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "bridge_closed"
        assert failed["error"]["details"]["retryable"] is True

        bridge.export_project(tmp_path / "exported-after-restart")
        bridge.bind_project(root)
        bridge.complete_approval_async("approval-1", True, lambda *args: new_callbacks.append(args))
        new_future = bridge._approval_futures["approval-1"]
        assert new_entered.wait(1)

        old_release.set()
        old_future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)
        assert bridge._approval_status("approval-1")["status"] == "in_progress"
        assert old_callbacks == []
        assert updates == []

        new_release.set()
        assert _wait_until(qapp, lambda: bool(new_callbacks))
        assert new_callbacks[0][1]["status"] == "applied"
    finally:
        old_release.set()
        new_release.set()
        for future in (old_future, new_future):
            if future is not None and not future.done():
                future.result(timeout=2)
        bridge.close()


def test_restart_discards_async_export_before_project_write(qapp, tmp_path, monkeypatch):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "bound-project"
    ProjectStore(root).create(name="bound-project", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    entered = threading.Event()
    release = threading.Event()

    def blocked_provider():
        entered.set()
        assert release.wait(3)
        return matrix, {}

    original_provider = bridge._project_provider
    monkeypatch.setattr(bridge, "_project_provider", blocked_provider)
    target = tmp_path / "stale-export"
    results = []
    errors = []
    future = bridge.export_project_async(target, results.append, errors.append)
    try:
        assert entered.wait(1), (future.exception() if future.done() else None, errors)
        bridge.close()
        bridge.start()
        monkeypatch.setattr(bridge, "_project_provider", original_provider)
        bridge.bind_project(root)
        release.set()
        future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)

        assert not target.exists()
        assert bridge._project_root == root.resolve()
        assert (root / "agent-bridge.json").is_file()
        assert results == []
        assert errors == []
    finally:
        release.set()
        if not future.done():
            future.result(timeout=2)
        bridge.close()


def test_restart_discards_async_export_before_bind_and_cleans_up(qapp, tmp_path, monkeypatch):
    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "bound-project"
    ProjectStore(root).create(name="bound-project", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    entered = threading.Event()
    release = threading.Event()
    original_create = SnapshotService.create

    def blocked_create(self, snapshot_id):
        entered.set()
        assert release.wait(3)
        return original_create(self, snapshot_id)

    monkeypatch.setattr(SnapshotService, "create", blocked_create)
    target = tmp_path / "stale-export"
    results = []
    errors = []
    future = bridge.export_project_async(target, results.append, errors.append)
    try:
        assert entered.wait(1), (future.exception() if future.done() else None, errors)
        assert target.exists()
        bridge.close()
        bridge.start()
        bridge.bind_project(root)
        release.set()
        future.result(timeout=2)
        _wait_until(qapp, lambda: False, timeout_ms=100)

        assert not target.exists()
        assert bridge._project_root == root.resolve()
        assert (root / "agent-bridge.json").is_file()
        assert results == []
        assert errors == []
    finally:
        release.set()
        if not future.done():
            future.result(timeout=2)
        bridge.close()


def test_agent_export_preserves_explicit_metadata_after_clear_undo(qapp):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0]],
        col_labels=["x"],
        column_metadata={"x": {"data_type": "nominal", "units": "mm"}},
    )
    state.set_data_matrix(matrix, mark_modified=False)
    state.set_col_metadata(0, {"data_type": DataType.CONTINUOUS})
    _record_metadata_edit(window, "column", 0, {"data_type": DataType.CONTINUOUS})

    state.clear_data()
    window._sync_agent_metadata_tracking()
    state.undo()
    window._update_ui_state = lambda: None
    window._on_undo_stack_changed()

    exported, _results = window._agent_project_provider()

    assert exported.get_column_metadata("x")["data_type"] == DataType.CONTINUOUS
    assert exported.get_column_metadata("x")["units"] == "mm"


def test_agent_export_clears_explicit_metadata_on_new_data_load(qapp):
    state = StateManager.get_instance()
    state.clear()
    window = MainWindow.__new__(MainWindow)
    window._state = state
    matrix = DataMatrix(
        [[1.0]],
        col_labels=["x"],
        column_metadata={"x": {"data_type": "nominal", "units": "mm"}},
    )
    state.set_data_matrix(matrix, mark_modified=False)
    state.set_col_metadata(0, {"data_type": DataType.CONTINUOUS})
    _record_metadata_edit(window, "column", 0, {"data_type": DataType.CONTINUOUS})

    state.clear_data()
    window._sync_agent_metadata_tracking()
    state.set_data_matrix(
        DataMatrix([[2.0]], col_labels=["x"], column_metadata={"x": {"data_type": "nominal", "units": "mm"}}),
        mark_modified=False,
    )
    window._sync_agent_metadata_tracking()

    exported, _results = window._agent_project_provider()

    assert exported.get_column_metadata("x")["data_type"] == "nominal"


def test_closed_bridge_never_writes_the_approved_patch(qapp, tmp_path, monkeypatch):
    """close() reports the approval as failed, so nothing may reach the project.

    The worker thread is already past its status check when close() marks the
    approval failed with ``bridge_closed``.  Before the guard, PatchService.apply
    still ran: the journal said "applied", the caller held "failed", and a retry
    would have applied the same patch twice.
    """

    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "closed-project"
    ProjectStore(root).create(name="closed-project", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    applied = []

    def record_apply(*args, **kwargs):
        applied.append((args, kwargs))
        return {"patched": True}

    monkeypatch.setattr(PatchService, "apply", staticmethod(record_apply))
    monkeypatch.setattr(bridge, "_approval_content_error", lambda approval: None)
    prepared = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "in_progress",
        "project_root": str(root),
        "patch_hash": "0" * 64,
        "gui_state_hash": bridge._gui_state_digest(matrix, {}),
    }
    try:
        bridge.close()
        outcome = bridge._execute_approval_work("approval-1", prepared, True)
    finally:
        bridge.close()

    assert applied == [], "a closed bridge must not apply the patch"
    approval = outcome["approval"]
    assert approval["status"] == "failed"
    assert approval["error"]["code"] == "bridge_closed"
    assert approval["error"]["details"]["applied"] is False
    assert approval["error"]["details"]["retryable"] is True


def test_close_racing_an_approval_never_leaves_a_written_patch_marked_failed(qapp, tmp_path, monkeypatch):
    """close() must not slip between "decide to apply" and "apply".

    The check and the write used to be separate steps, so a close() landing
    between them marked the approval failed while the patch still landed on
    disk -- the caller held "failed", the journal said "applied", and a retry
    applied the same patch twice.
    """

    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "racing-project"
    ProjectStore(root).create(name="racing-project", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    applied = []
    inside_apply = threading.Event()
    release_apply = threading.Event()
    apply_finished = threading.Event()

    def blocking_apply(*args, **kwargs):
        applied.append(True)
        inside_apply.set()
        release_apply.wait(3)
        apply_finished.set()
        return {"patched": True}

    monkeypatch.setattr(PatchService, "apply", staticmethod(blocking_apply))
    monkeypatch.setattr(bridge, "_approval_content_error", lambda approval: None)
    prepared = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "in_progress",
        "project_root": str(root),
        "patch_hash": "0" * 64,
        "gui_state_hash": bridge._gui_state_digest(matrix, {}),
    }
    bridge._approvals["approval-1"] = dict(prepared)
    outcome_holder = {}

    def worker():
        outcome_holder["outcome"] = bridge._execute_approval_work("approval-1", prepared, True)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert inside_apply.wait(2), "the apply never started"
        # close() touches QTcpServer/QTcpSocket and therefore must run on the
        # GUI thread.  Only the Python Event is released from a helper thread;
        # calling Qt socket APIs from that thread corrupts native Qt state and
        # crashes a later, unrelated test in the full suite.
        release_timer = threading.Timer(0.5, release_apply.set)
        release_timer.daemon = True
        release_timer.start()
        started = time.monotonic()
        bridge.close()
        elapsed = time.monotonic() - started
        release_timer.cancel()
        thread.join(3)
        assert not thread.is_alive()
        assert elapsed >= 0.35, f"close() returned before the write finished ({elapsed:.3f}s)"
        assert apply_finished.is_set()
    finally:
        release_apply.set()
        thread.join(3)
        bridge.close()

    approval = outcome_holder["outcome"]["approval"]
    assert approval["status"] == "applied"
    # The stored record must agree with the disk: no failure on top of an
    # applied patch.
    stored = bridge._approvals["approval-1"]
    assert stored["status"] == "applied"
    assert "error" not in stored


def test_a_failed_patch_write_keeps_its_own_error_through_close(qapp, tmp_path, monkeypatch):
    """A write that failed must not be relabelled "bridge_closed" later.

    close() marks in-flight approvals as failed with a retryable
    ``bridge_closed``. When the write itself had failed, that replaced the real
    error, so the user was told to retry an approval that would fail the same
    way.
    """

    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "failed-write"
    ProjectStore(root).create(name="failed-write", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)

    def failing_apply(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(PatchService, "apply", staticmethod(failing_apply))
    monkeypatch.setattr(bridge, "_approval_content_error", lambda approval: None)
    prepared = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "in_progress",
        "project_root": str(root),
        "patch_hash": "0" * 64,
        "gui_state_hash": bridge._gui_state_digest(matrix, {}),
    }
    bridge._approvals["approval-1"] = dict(prepared)
    try:
        outcome = bridge._execute_approval_work("approval-1", prepared, True)
        stored = bridge._approvals["approval-1"]
        bridge.close()
    finally:
        bridge.close()

    assert outcome["approval"]["status"] == "failed"
    assert stored["status"] == "failed"
    # close() must not have overwritten the real error.
    assert stored["error"]["code"] != "bridge_closed"


def test_close_does_not_hang_forever_on_a_stuck_write(qapp, tmp_path, monkeypatch):
    """The GUI closes the Bridge while the user quits, so close() has a budget."""

    matrix = DataMatrix([[1.0]], col_labels=["x"])
    root = tmp_path / "stuck-write"
    ProjectStore(root).create(name="stuck-write", matrix=matrix)
    bridge = AgentBridgeServer(lambda: (matrix, {}))
    bridge.start()
    bridge.bind_project(root)
    monkeypatch.setattr(bridge, "_SIDE_EFFECT_CLOSE_WAIT_S", 0.2)
    inside = threading.Event()
    release = threading.Event()

    def stuck_apply(*args, **kwargs):
        inside.set()
        release.wait(5)
        return {"patched": True}

    monkeypatch.setattr(PatchService, "apply", staticmethod(stuck_apply))
    monkeypatch.setattr(bridge, "_approval_content_error", lambda approval: None)
    prepared = {
        "patch_id": "agent_001",
        "action": "apply",
        "status": "in_progress",
        "project_root": str(root),
        "patch_hash": "0" * 64,
        "gui_state_hash": bridge._gui_state_digest(matrix, {}),
    }
    bridge._approvals["approval-1"] = dict(prepared)
    thread = threading.Thread(target=lambda: bridge._execute_approval_work("approval-1", prepared, True), daemon=True)
    thread.start()
    try:
        assert inside.wait(2)
        started = time.monotonic()
        bridge.close()
        elapsed = time.monotonic() - started
        assert elapsed < 3.0, f"close() blocked for {elapsed:.2f}s"
    finally:
        release.set()
        thread.join(3)
        bridge.close()
