from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path

_PROTOCOL_VERSION = "2025-06-18"
_EOF = object()


def _pump_lines(stream, output: queue.Queue) -> None:
    try:
        for line in stream:
            output.put(line)
    finally:
        output.put(_EOF)


def _pump_stderr(stream, output: list[str]) -> None:
    try:
        for line in stream:
            output.append(line.rstrip())
    finally:
        pass


def _stderr_tail(lines: list[str]) -> str:
    return "\n".join(lines[-12:]).strip()


def _send(process: subprocess.Popen, message: dict) -> None:
    assert process.stdin is not None
    process.stdin.write(json.dumps(message, separators=(",", ":"), ensure_ascii=False) + "\n")
    process.stdin.flush()


def _read_result(
    process: subprocess.Popen,
    lines: queue.Queue,
    stderr_lines: list[str],
    request_id: int,
    method: str,
    deadline: float,
) -> dict:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"timed out waiting for {method} response id={request_id}")
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty as exc:
            raise RuntimeError(f"timed out waiting for {method} response id={request_id}") from exc
        if line is _EOF:
            detail = _stderr_tail(stderr_lines)
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"server exited before {method} response id={request_id} (returncode={process.poll()}){suffix}"
            )
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"server emitted invalid JSON on stdout: {line.rstrip()!r}") from exc
        if not isinstance(message, dict):
            raise RuntimeError("server emitted a JSON-RPC message that is not an object")
        if message.get("jsonrpc") != "2.0":
            raise RuntimeError("server emitted an invalid or missing jsonrpc version")
        if "id" not in message:
            continue
        response_id = message["id"]
        if not isinstance(response_id, int) or isinstance(response_id, bool):
            raise RuntimeError(f"server emitted an invalid id type: {type(response_id).__name__}")
        if response_id != request_id:
            continue
        if "error" in message:
            raise RuntimeError(f"JSON-RPC request id={request_id} failed: {message['error']}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(f"JSON-RPC response id={request_id} has no object result")
        return result


def _request(
    process: subprocess.Popen,
    lines: queue.Queue,
    stderr_lines: list[str],
    request_id: int,
    method: str,
    params: dict,
    deadline: float,
) -> dict:
    _send(process, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    return _read_result(process, lines, stderr_lines, request_id, method, deadline)


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_smoke(command: Sequence[str], timeout: float = 30.0) -> dict[str, object]:
    """Run an MCP stdio server through initialize and tools/list."""
    if not command:
        raise ValueError("command must not be empty")
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix="paleoast-frozen-mcp-") as project:
        argv = [*command, "--project", project, "--allow-create"]
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None
        stdout_lines: queue.Queue = queue.Queue()
        stderr_lines: list[str] = []
        stdout_thread = threading.Thread(target=_pump_lines, args=(process.stdout, stdout_lines), daemon=True)
        stderr_thread = threading.Thread(target=_pump_stderr, args=(process.stderr, stderr_lines), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        try:
            initialized = _request(
                process,
                stdout_lines,
                stderr_lines,
                1,
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "paleoast-frozen-smoke", "version": "1.0"},
                },
                deadline,
            )
            server_info = initialized.get("serverInfo")
            if not isinstance(server_info, dict) or not isinstance(server_info.get("name"), str):
                raise RuntimeError("initialize response is missing serverInfo.name")
            if not isinstance(initialized.get("protocolVersion"), str):
                raise RuntimeError("initialize response is missing protocolVersion")
            _send(process, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            listed = _request(process, stdout_lines, stderr_lines, 2, "tools/list", {}, deadline)
            tools = listed.get("tools")
            if not isinstance(tools, list) or not tools:
                raise RuntimeError("tools/list response contains no tools")
            names = []
            for tool in tools:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                    raise RuntimeError("tools/list response contains an invalid tool entry")
                names.append(tool["name"])
            process.stdin.close()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("timed out waiting for server shutdown")
            try:
                return_code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("server did not exit after stdin closed") from exc
            if return_code != 0:
                detail = _stderr_tail(stderr_lines)
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(f"server exited with code {return_code}{suffix}")
            return {"server": server_info["name"], "tools": sorted(names)}
        except Exception:
            _stop(process)
            raise
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            stdout_thread.join(timeout=2)
            stderr_thread.join(timeout=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a frozen PaleoAST MCP stdio executable")
    parser.add_argument("--exe", type=Path, required=True, help="Frozen paleoast-agent-mcp executable")
    parser.add_argument("--timeout", type=float, default=30.0, help="Overall protocol timeout in seconds")
    args = parser.parse_args(argv)
    if not args.exe.is_file():
        parser.error(f"executable does not exist: {args.exe}")
    try:
        result = run_smoke([str(args.exe)], timeout=args.timeout)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"frozen MCP smoke failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
