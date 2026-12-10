from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import paleoast_agent.mcp as mcp_adapter
from models.data_matrix import DataMatrix
from paleoast_agent.project import ProjectStore
from tests.paleoast_agent.test_mcp import (
    call_tool,
    error_envelope,
    make_working_snapshot,
    read_resource,
    write_run,
)

_MAX_RESOURCE_BYTES = 16 * 1024 * 1024


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    ProjectStore(root).create(
        name="demo",
        matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]),
    )
    return root


@pytest.fixture
def server(project_root: Path) -> Iterator[Any]:
    pytest.importorskip("mcp.server.fastmcp", reason="optional MCP SDK is not installed")
    instance = mcp_adapter.build_server(project_root)
    try:
        yield instance
    finally:
        instance._paleoast_jobs.close()


def _resource_error(server: Any, uri: str) -> dict[str, Any]:
    with pytest.raises(Exception) as caught:
        read_resource(server, uri)
    return error_envelope(str(caught.value))


def _swap_to_hardlink_before_read(monkeypatch: pytest.MonkeyPatch, target: Path, outside: Path) -> None:
    original_open_checked_file = mcp_adapter._open_checked_file
    original_read_checked_text = mcp_adapter._read_checked_text
    swapped = False

    def swap() -> None:
        nonlocal swapped
        if not swapped:
            swapped = True
            target.unlink()
            os.link(outside, target)

    def open_checked_file(path: Path, **kwargs: Any) -> Any:
        if path == target:
            swap()
        return original_open_checked_file(path, **kwargs)

    def read_checked_text(path: Path, **kwargs: Any) -> str:
        if path == target:
            swap()
        return original_read_checked_text(path, **kwargs)

    monkeypatch.setattr(mcp_adapter, "_open_checked_file", open_checked_file)
    monkeypatch.setattr(mcp_adapter, "_read_checked_text", read_checked_text)


@pytest.mark.parametrize("reader", ["tool", "resource"])
def test_artifact_read_rejects_hardlink_swapped_after_path_check(
    server: Any, project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    work = make_working_snapshot(project_root)
    target = work / "results" / "race.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"inside")
    outside = tmp_path / "outside-secret.bin"
    outside.write_bytes(b"outside-secret")
    _swap_to_hardlink_before_read(monkeypatch, target, outside)

    if reader == "tool":
        payload = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": "results/race.bin"})
        if "error" in payload:
            assert payload["error"]["code"] == "path_escape"
        else:
            assert payload["sha256"] == hashlib.sha256(b"inside").hexdigest()
        assert "outside-secret" not in json.dumps(payload)
    else:
        try:
            content = read_resource(server, "paleoast://snapshot/agent_001/artifact/results%2Frace.bin")
        except Exception as exc:
            assert error_envelope(str(exc))["code"] == "path_escape"
        else:
            assert content == b"inside"


@pytest.mark.parametrize("reader", ["tool", "resource"])
def test_result_read_rejects_hardlink_swapped_after_path_check(
    server: Any, project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    work = make_working_snapshot(project_root)
    record = write_run(work)
    record["data"] = "inside-result"
    target = work / "results" / "run_001.json"
    target.write_text(json.dumps(record), encoding="utf-8")
    outside = tmp_path / "outside-result.json"
    outside.write_text(json.dumps({"run_id": "run_001", "data": "outside-result"}), encoding="utf-8")
    _swap_to_hardlink_before_read(monkeypatch, target, outside)

    if reader == "tool":
        payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})
        if isinstance(payload.get("error"), dict):
            assert payload["error"]["code"] == "path_escape"
        else:
            assert payload["status"] == record["status"]
            assert payload["summary"] == record["summary"]
        assert "outside-result" not in json.dumps(payload)
    else:
        try:
            content = read_resource(server, "paleoast://snapshot/agent_001/result/run_001")
        except Exception as exc:
            assert error_envelope(str(exc))["code"] == "path_escape"
        else:
            assert json.loads(content)["data"] == "inside-result"


def _expand_result_after_check(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    original_read_checked_text = mcp_adapter._read_checked_text
    original_fstat = os.fstat
    identity = target.stat()
    expanded = False
    expansion = b" " * _MAX_RESOURCE_BYTES + b"x"

    def expand() -> None:
        nonlocal expanded
        if not expanded:
            expanded = True
            with target.open("ab") as stream:
                stream.write(expansion)

    def read_checked_text(path: Path, **kwargs: Any) -> str:
        if path == target:
            expand()
        return original_read_checked_text(path, **kwargs)

    def fstat(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if not expanded and (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino):
            expand()
        return info

    monkeypatch.setattr(mcp_adapter, "_read_checked_text", read_checked_text)
    monkeypatch.setattr(os, "fstat", fstat)


@pytest.mark.parametrize("reader", ["tool", "resource"])
def test_result_read_rejects_file_expanded_after_size_check(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    work = make_working_snapshot(project_root)
    write_run(work)
    target = work / "results" / "run_001.json"
    _expand_result_after_check(monkeypatch, target)

    if reader == "tool":
        payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})
        assert payload["error"]["code"] == "resource_too_large"
    else:
        payload = _resource_error(server, "paleoast://snapshot/agent_001/result/run_001")
        assert payload["code"] == "resource_too_large"


class _CountingReader:
    def __init__(self, stream: Any, name: str, reads: list[str]) -> None:
        self._stream = stream
        self._name = name
        self._reads = reads

    def read(self, *args: Any, **kwargs: Any) -> Any:
        self._reads.append(self._name)
        return self._stream.read(*args, **kwargs)

    def __enter__(self) -> _CountingReader:
        self._stream.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        return self._stream.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _track_result_reads(monkeypatch: pytest.MonkeyPatch, paths: list[Path]) -> list[str]:
    reads: list[str] = []
    identities: dict[tuple[int, int], str] = {}
    for path in paths:
        info = path.stat()
        identities[(info.st_dev, info.st_ino)] = path.name
    original_open = io.open
    original_fstat = os.fstat

    def counting_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        stream = original_open(file, *args, **kwargs)
        if isinstance(file, int):
            info = original_fstat(file)
            name = identities.get((info.st_dev, info.st_ino))
        else:
            path = Path(file)
            name = path.name if path in paths else None
        return _CountingReader(stream, name, reads) if name is not None else stream

    monkeypatch.setattr(io, "open", counting_open)
    return reads


def test_project_runs_resource_stops_reading_at_cumulative_budget(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: list[Path] = []
    for run_id in ("run_001", "run_002"):
        record = write_run(project_root, run_id)
        record["data"] = "x" * (9 * 1024 * 1024)
        path = project_root / "results" / f"{run_id}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)
    reads = _track_result_reads(monkeypatch, paths)

    with pytest.raises(Exception) as caught:
        read_resource(server, "paleoast://project/runs")

    assert error_envelope(str(caught.value))["code"] == "resource_too_large"
    assert list(dict.fromkeys(reads)) == ["run_001.json"]


def test_mcp_rejects_multiple_hardlink_artifact_without_leaking_bytes(
    server: Any, project_root: Path, tmp_path: Path
) -> None:
    work = make_working_snapshot(project_root)
    outside = tmp_path / "outside-secret.bin"
    outside.write_bytes(b"outside-secret")
    linked = work / "results" / "linked.bin"
    linked.parent.mkdir(parents=True, exist_ok=True)
    os.link(outside, linked)
    assert linked.samefile(outside)
    assert not linked.is_symlink()
    assert linked.stat().st_nlink == 2

    payload = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": "results/linked.bin"})

    assert payload["error"]["code"] == "path_escape"
    assert "outside-secret" not in json.dumps(payload)
    resource_payload = _resource_error(server, "paleoast://snapshot/agent_001/artifact/results%2Flinked.bin")
    assert resource_payload["code"] == "path_escape"


def test_mcp_rejects_multiple_hardlink_result_without_leaking_record(
    server: Any, project_root: Path, tmp_path: Path
) -> None:
    work = make_working_snapshot(project_root)
    outside = tmp_path / "outside-result.json"
    outside.write_text(
        json.dumps({"run_id": "run_001", "status": "succeeded", "data": {"secret": "outside-result"}}),
        encoding="utf-8",
    )
    linked = work / "results" / "run_001.json"
    linked.parent.mkdir(parents=True, exist_ok=True)
    os.link(outside, linked)
    assert linked.samefile(outside)
    assert not linked.is_symlink()
    assert linked.stat().st_nlink == 2

    payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})

    assert payload["error"]["code"] == "path_escape"
    assert "outside-result" not in json.dumps(payload)
    resource_payload = _resource_error(server, "paleoast://snapshot/agent_001/result/run_001")
    assert resource_payload["code"] == "path_escape"


def test_result_read_and_resource_reject_oversized_file_before_parsing(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    result_path = work / "results" / "run_001.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("wb") as stream:
        stream.truncate(_MAX_RESOURCE_BYTES + 1)

    payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})

    assert payload["error"]["code"] == "resource_too_large"
    resource_payload = _resource_error(server, "paleoast://snapshot/agent_001/result/run_001")
    assert resource_payload["code"] == "resource_too_large"


def test_corrupt_utf8_result_uses_typed_tool_and_resource_errors(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    (work / "results" / "run_001.json").write_bytes(b"\xff\xfe")

    try:
        payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})
    except Exception as exc:
        pytest.fail(f"result_read returned an unstructured {type(exc).__name__}: {exc}")

    assert payload["error"]["code"] == "invalid_run_record"
    resource_payload = _resource_error(server, "paleoast://snapshot/agent_001/result/run_001")
    assert resource_payload["code"] == "invalid_run_record"


def test_result_text_path_adapter_is_removed() -> None:
    assert not hasattr(mcp_adapter, "_ResultTextPath")


def test_result_read_uses_independent_safe_text_seam(
    server: Any, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = make_working_snapshot(project_root)
    write_run(work)
    target = work / "results" / "run_001.json"
    calls: list[Path] = []

    def fail_result_text(path: Path, *, budget: Any = None) -> str:
        calls.append(path)
        raise OSError("simulated read failure")

    monkeypatch.setattr(mcp_adapter, "_read_checked_text", fail_result_text, raising=False)

    payload = call_tool(server, "result_read", {"working_snapshot_id": "agent_001", "run_id": "run_001"})

    assert payload["error"]["code"] == "resource_io_error"
    assert calls == [target]


def test_artifact_read_hashes_file_larger_than_inline_limit(server: Any, project_root: Path) -> None:
    work = make_working_snapshot(project_root)
    artifact = work / "results" / "large.bin"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    chunk = b"\0" * 64 * 1024
    remaining = _MAX_RESOURCE_BYTES + 1
    with artifact.open("wb") as stream:
        while remaining:
            part = chunk[: min(len(chunk), remaining)]
            stream.write(part)
            digest.update(part)
            remaining -= len(part)

    payload = call_tool(server, "artifact_read", {"working_snapshot_id": "agent_001", "path": "results/large.bin"})

    assert "error" not in payload
    assert payload["sha256"] == digest.hexdigest()
    resource_payload = _resource_error(server, "paleoast://snapshot/agent_001/artifact/results%2Flarge.bin")
    assert resource_payload["code"] == "resource_too_large"


@pytest.mark.parametrize(
    ("reader", "expected_code"),
    [("tool", "permission_denied"), ("resource", "resource_io_error")],
)
def test_artifact_permission_error_uses_reader_specific_mapping(
    server: Any,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
    expected_code: str,
) -> None:
    work = make_working_snapshot(project_root)
    (work / "results" / "blocked.bin").write_bytes(b"blocked")
    original_open = mcp_adapter.os.open

    def open_blocked(path: str | bytes | os.PathLike, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == "blocked.bin":
            raise PermissionError("blocked for test")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(mcp_adapter.os, "open", open_blocked)

    if reader == "tool":
        payload = call_tool(
            server, "artifact_read", {"working_snapshot_id": "agent_001", "path": "results/blocked.bin"}
        )
        assert payload["error"]["code"] == expected_code
    else:
        payload = _resource_error(server, "paleoast://snapshot/agent_001/artifact/results%2Fblocked.bin")
        assert payload["code"] == expected_code


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [(PermissionError("blocked for test"), "permission_denied"), (OSError("blocked for test"), "io_error")],
)
def test_filesystem_io_errors_are_not_reported_as_insufficient_scope(
    server: Any,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError,
    expected_code: str,
) -> None:
    original_read_text = Path.read_text

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name == "project.json":
            raise error
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)

    try:
        payload = call_tool(server, "project_inspect")
    except Exception as exc:
        pytest.fail(f"project_inspect returned an unstructured {type(exc).__name__}: {exc}")

    assert payload["error"]["code"] == expected_code
