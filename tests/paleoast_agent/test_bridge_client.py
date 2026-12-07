from __future__ import annotations

import json
import socket
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from paleoast_agent.bridge_client import BridgeClient
from paleoast_agent.errors import AgentError


@contextmanager
def serve_once(response: bytes):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port = listener.getsockname()[1]
    state = {"requests": [], "errors": []}

    def serve():
        try:
            connection = listener.accept()[0]
            with connection:
                connection.settimeout(5)
                with connection.makefile("rb") as stream:
                    line = stream.readline()
                state["requests"].append(json.loads(line.decode("utf-8")))
                connection.sendall(response)
        except Exception as exc:
            state["errors"].append(exc)
        finally:
            listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield port, state
    finally:
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert not state["errors"], state["errors"]


def write_connection(root: Path, **overrides) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "host": "127.0.0.1",
        "port": 12345,
        "token": "test-bridge-token",
        "project_root": str(root.resolve()),
    }
    config.update(overrides)
    (root / "agent-bridge.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def test_missing_connection_file_is_typed_unavailable(tmp_path):
    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert caught.value.to_dict()["details"] == {}


@pytest.mark.parametrize("raw", ["{", "[]", "null", "{}"])
def test_malformed_connection_file_is_typed_unavailable(tmp_path, raw):
    (tmp_path / "agent-bridge.json").write_text(raw, encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert "test-bridge-token" not in json.dumps(caught.value.to_dict())


@pytest.mark.parametrize(
    ("host", "message_part"),
    [
        ("0.0.0.0", "loopback"),
        ("192.0.2.1", "loopback"),
        ("localhost", "loopback"),
        ("", "host"),
        (None, "host"),
        (123, "host"),
    ],
)
def test_bridge_rejects_non_loopback_or_invalid_hosts(tmp_path, host, message_part):
    write_connection(tmp_path, host=host)

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert message_part in caught.value.message


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_bridge_accepts_ip_loopback_addresses(tmp_path, host):
    write_connection(tmp_path, host=host)

    client = BridgeClient(tmp_path)

    assert client.host == host


@pytest.mark.parametrize("port", [0, 65536, "not-a-port", True, 1.5])
def test_bridge_rejects_invalid_ports(tmp_path, port):
    write_connection(tmp_path, port=port)

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert "port" in caught.value.message.lower()


def test_bridge_accepts_decimal_string_port(tmp_path):
    write_connection(tmp_path, port="43210")

    assert BridgeClient(tmp_path).port == 43210


@pytest.mark.parametrize("token", ["", "   ", None, 123])
def test_bridge_rejects_invalid_tokens_without_echoing_them(tmp_path, token):
    write_connection(tmp_path, token=token)

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert "token" in caught.value.message.lower()
    if isinstance(token, str) and token:
        assert token not in json.dumps(caught.value.to_dict())


@pytest.mark.parametrize("project_root", [None, "", 123])
def test_bridge_rejects_invalid_project_root_fields(tmp_path, project_root):
    write_connection(tmp_path, project_root=project_root)

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert "project_root" in caught.value.message


def test_bridge_rejects_project_root_mismatch(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    write_connection(tmp_path, project_root=str(other.resolve()))

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path)

    assert caught.value.code == "bridge_unavailable"
    assert "does not match" in caught.value.message


def test_successful_request_uses_newline_delimited_json(tmp_path):
    result = {"approval_id": "approval_001", "status": "pending"}
    response = json.dumps({"ok": True, "result": result}).encode("utf-8") + b"\n"
    params = {"patch_id": "patch_001", "options": {"dry_run": True}}

    with serve_once(response) as (port, state):
        write_connection(tmp_path, port=port)
        received = BridgeClient(tmp_path).request("request_apply_patch", params)

    assert received == result
    assert state["requests"] == [{"token": "test-bridge-token", "method": "request_apply_patch", "params": params}]


def test_typed_error_envelope_preserves_all_fields(tmp_path):
    error = {
        "code": "approval_denied",
        "message": "User denied the request",
        "details": {"reason": "policy", "attempt": 2},
        "retryable": True,
        "traceback": "bridge traceback",
    }
    response = json.dumps({"ok": False, "error": error}).encode("utf-8") + b"\n"

    with serve_once(response) as (port, state):
        write_connection(tmp_path, port=port)
        with pytest.raises(AgentError) as caught:
            BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})

    assert caught.value.to_dict() == error
    assert len(state["requests"]) == 1


def test_error_envelope_never_exposes_bridge_token(tmp_path):
    token = "test-bridge-token"
    error = {
        "code": "approval_denied",
        "message": f"denied {token}",
        "details": {"token": token, "nested": [f"prefix {token}"]},
        "retryable": False,
        "traceback": f"trace {token}",
    }
    response = json.dumps({"ok": False, "error": error}).encode("utf-8") + b"\n"

    with serve_once(response) as (port, state):
        write_connection(tmp_path, port=port, token=token)
        with pytest.raises(AgentError) as caught:
            BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})

    assert len(state["requests"]) == 1
    serialized = json.dumps(caught.value.to_dict())
    assert token not in serialized
    assert token not in str(caught.value)
    assert "[redacted]" in serialized


@pytest.mark.parametrize(
    "response",
    [
        b"not-json\n",
        b"{}\n",
        b'{"ok": true}\n',
        b'{"ok": "yes", "result": {}}\n',
        b'{"ok": false}\n',
        b'{"ok": false, "error": "bad"}\n',
        b'{"ok": false, "error": {"code": "denied", "details": []}}\n',
        b"",
    ],
)
def test_malformed_bridge_responses_are_typed_errors(tmp_path, response):
    with serve_once(response) as (port, state):
        write_connection(tmp_path, port=port)
        with pytest.raises(AgentError) as caught:
            BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})

    assert caught.value.code == "bridge_error"
    assert "test-bridge-token" not in json.dumps(caught.value.to_dict())
    assert len(state["requests"]) == 1


def test_connection_failure_is_typed_unavailable(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    write_connection(tmp_path, port=port)

    with pytest.raises(AgentError) as caught:
        BridgeClient(tmp_path).request("approval_status", {"approval_id": "approval_001"})

    assert caught.value.code == "bridge_unavailable"
    assert "test-bridge-token" not in json.dumps(caught.value.to_dict())
