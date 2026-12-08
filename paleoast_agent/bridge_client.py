from __future__ import annotations

import ipaddress
import socket
import time
from pathlib import Path
from typing import Any

from .errors import AgentError
from .jsoncodec import dumps_canonical, loads_strict

_BRIDGE_TIMEOUT_SECONDS = 10.0
_MAX_RESPONSE_LINE_BYTES = 1024 * 1024


def _remaining_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AgentError("bridge_unavailable", "GUI Bridge request timed out")
    return remaining


def _read_response_line(connection: socket.socket, deadline: float) -> bytes:
    line = bytearray()
    while True:
        connection.settimeout(_remaining_time(deadline))
        allowance = _MAX_RESPONSE_LINE_BYTES + 1 - len(line)
        if allowance <= 0:
            raise AgentError("bridge_error", "GUI Bridge response exceeds the maximum line length")
        chunk = connection.recv(min(65536, allowance))
        if not chunk:
            return bytes(line)
        line.extend(chunk)
        newline = line.find(b"\n")
        if newline >= 0:
            if newline > _MAX_RESPONSE_LINE_BYTES:
                raise AgentError("bridge_error", "GUI Bridge response exceeds the maximum line length")
            return bytes(line[: newline + 1])
        if len(line) > _MAX_RESPONSE_LINE_BYTES:
            raise AgentError("bridge_error", "GUI Bridge response exceeds the maximum line length")


class BridgeClient:
    def __init__(self, project_root: Path) -> None:
        try:
            self.project_root = Path(project_root).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge project root cannot be resolved") from exc
        bridge_path = self.project_root / "agent-bridge.json"
        try:
            raw_config = bridge_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge is not running for this project") from exc
        except (OSError, UnicodeError) as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file cannot be read") from exc
        try:
            config = loads_strict(raw_config)
        except AgentError as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file is not valid JSON") from exc
        if not isinstance(config, dict):
            raise AgentError("bridge_unavailable", "GUI Bridge connection file must be a JSON object")

        host = config.get("host")
        if not isinstance(host, str) or not host:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid host")
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise AgentError("bridge_unavailable", "GUI Bridge must use a loopback address")

        raw_port = config.get("port")
        if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid port")
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid port") from exc
        if not 1 <= port <= 65535:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid port")

        token = config.get("token")
        if not isinstance(token, str) or not token.strip():
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid token")

        configured_root = config.get("project_root")
        if not isinstance(configured_root, str) or not configured_root.strip():
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid project_root")
        try:
            resolved_root = Path(configured_root).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file has an invalid project_root") from exc
        if resolved_root != self.project_root:
            raise AgentError("bridge_unavailable", "GUI Bridge connection file does not match this project")

        self.host = host
        self.port = port
        self.token = token

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(self.token, "[redacted]")
        if isinstance(value, dict):
            return {self._redact(key): self._redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        return value

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(method, str) or not method:
            raise AgentError("bridge_error", "GUI Bridge method must be a non-empty string")
        if not isinstance(params, dict):
            raise AgentError("bridge_error", "GUI Bridge request parameters must be an object")
        request = {"token": self.token, "method": method, "params": params}
        try:
            body = dumps_canonical(request).encode("utf-8") + b"\n"
        except (AgentError, TypeError, ValueError) as exc:
            raise AgentError("bridge_error", "GUI Bridge request is not valid JSON") from exc
        deadline = time.monotonic() + _BRIDGE_TIMEOUT_SECONDS
        try:
            with socket.create_connection((self.host, self.port), timeout=_remaining_time(deadline)) as connection:
                connection.settimeout(_remaining_time(deadline))
                connection.sendall(body)
                line = _read_response_line(connection, deadline)
        except (OSError, ValueError) as exc:
            message = self._redact(str(exc)) or "GUI Bridge request failed"
            raise AgentError("bridge_unavailable", message) from exc
        if not line:
            raise AgentError("bridge_error", "GUI Bridge returned an empty response")
        try:
            response = loads_strict(line.decode("utf-8"))
        except (UnicodeDecodeError, AgentError) as exc:
            raise AgentError("bridge_error", "GUI Bridge returned invalid JSON") from exc
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            raise AgentError("bridge_error", "GUI Bridge returned an invalid response envelope")
        if response["ok"]:
            result = response.get("result")
            if not isinstance(result, dict):
                raise AgentError("bridge_error", "GUI Bridge response is missing an object result")
            return result

        error = response.get("error")
        if not isinstance(error, dict):
            raise AgentError("bridge_error", "GUI Bridge returned an invalid error envelope")
        code = error.get("code", "bridge_error")
        message = error.get("message", "GUI Bridge request failed")
        details = error.get("details", {})
        retryable = error.get("retryable", False)
        traceback = error.get("traceback")
        if not isinstance(code, str) or not code or not isinstance(message, str) or not isinstance(details, dict):
            raise AgentError("bridge_error", "GUI Bridge returned an invalid error envelope")
        if type(retryable) is not bool or (traceback is not None and not isinstance(traceback, str)):
            raise AgentError("bridge_error", "GUI Bridge returned an invalid error envelope")
        raise AgentError(
            self._redact(code),
            self._redact(message),
            self._redact(details),
            retryable=retryable,
            traceback=self._redact(traceback),
        )
