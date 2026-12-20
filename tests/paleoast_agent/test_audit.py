import hashlib
import json
import tracemalloc

import pytest

from paleoast_agent.audit import AuditLog, audited_call, hash_json_stream
from paleoast_agent.errors import AgentError
from paleoast_agent.jsoncodec import dumps_canonical


def read_entries(root):
    return [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]


def test_record_appends_jsonl_without_overwriting(tmp_path):
    audit = AuditLog(tmp_path)

    audit.record("project_inspect", "agent", "succeeded", {"path": "data/matrix.json"})
    audit.record("project_save", "user", "succeeded")

    entries = read_entries(tmp_path)
    assert len(entries) == 2
    assert [entry["tool"] for entry in entries] == ["project_inspect", "project_save"]
    assert [entry["status"] for entry in entries] == ["succeeded", "succeeded"]
    assert entries[0]["actor"] == "agent"
    assert entries[0]["project_root"] == str(tmp_path.resolve())
    assert entries[0]["timestamp"]


def test_record_keeps_detail_keys_and_hash_but_not_values(tmp_path):
    details = {"password": "top-secret", "matrix": "data/matrix.json"}

    AuditLog(tmp_path).record("project_inspect", "agent", "succeeded", details)

    entry = read_entries(tmp_path)[0]
    assert entry["detail_keys"] == ["matrix", "password"]
    assert entry["details_sha256"] == hashlib.sha256(dumps_canonical(details).encode("utf-8")).hexdigest()
    raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "top-secret" not in raw
    assert "data/matrix.json" not in raw


def test_record_propagates_approval_id(tmp_path):
    AuditLog(tmp_path).record("project_patch", "agent", "succeeded", {"patch": "change"}, approval_id="approval-42")

    entry = read_entries(tmp_path)[0]
    assert entry["approval_id"] == "approval-42"


def test_audited_call_records_success_and_returns_result(tmp_path):
    def combine(left, right):
        return left + right

    result = audited_call(
        tmp_path,
        "matrix_add",
        "agent",
        combine,
        2,
        right=3,
        audit_details={"operation": "add"},
    )

    entry = read_entries(tmp_path)[0]
    assert result == 5
    assert entry["tool"] == "matrix_add"
    assert entry["actor"] == "agent"
    assert entry["status"] == "succeeded"
    assert entry["detail_keys"] == ["args_sha256"]


def test_audited_call_records_failure_and_reraises(tmp_path):
    error = AgentError("denied", "Operation denied")

    def fail(secret):
        raise error

    with pytest.raises(AgentError) as caught:
        audited_call(tmp_path, "matrix_delete", "agent", fail, "raw-secret")

    entry = read_entries(tmp_path)[0]
    assert caught.value is error
    assert entry["status"] == "failed"
    assert entry["detail_keys"] == ["args_sha256", "code"]
    assert "raw-secret" not in (tmp_path / "audit.jsonl").read_text(encoding="utf-8")


def test_audited_call_hashes_default_arguments_without_recording_values(tmp_path):
    def echo(value, token):
        return value

    result = audited_call(tmp_path, "matrix_echo", "agent", echo, "visible-value", token="raw-token")

    entry = read_entries(tmp_path)[0]
    assert result == "visible-value"
    assert entry["status"] == "succeeded"
    raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "visible-value" not in raw
    assert "raw-token" not in raw


def test_audited_call_does_not_forward_audit_details(tmp_path):
    received = []

    def inspect_payload(payload):
        received.append(payload)
        return payload

    result = audited_call(
        tmp_path,
        "project_inspect",
        "agent",
        inspect_payload,
        {"path": "data/matrix.json"},
        audit_details={"path": "data/matrix.json"},
    )

    assert result == {"path": "data/matrix.json"}
    assert received == [{"path": "data/matrix.json"}]


EQUIVALENCE_CORPUS = [
    None,
    True,
    False,
    0,
    1,
    -7,
    2**63,
    1.0,
    1e-7,
    3.5,
    0.1,
    -0.0,
    "plain",
    "café 中文 \U0001f600",
    'quote" back\\ tab\t nl\n',
    {},
    [],
    {"b": 1, "a": 2},
    {"z": [1, {"y": None}], "a": []},
    [1, [2, [3, {"k": "v"}]]],
    {"nested": {"list": [True, False, None, 1.5]}},
]


@pytest.mark.parametrize("value", EQUIVALENCE_CORPUS)
def test_hash_json_stream_matches_dumps_canonical(value):
    expected = hashlib.sha256(dumps_canonical(value).encode("utf-8")).hexdigest()
    assert hash_json_stream(value) == expected


def test_hash_json_stream_large_native_list_streams_without_full_copy():
    big = [[i * j for j in range(200)] for i in range(200)]
    canonical = dumps_canonical(big)
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    tracemalloc.start()
    try:
        result = hash_json_stream(big)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result == expected
    assert peak < 4 * len(canonical)


def test_audited_call_args_sha256_matches_hash_json_stream(tmp_path):
    payload = {"operation": "add", "matrix": [[1, 2], [3, 4]]}

    audited_call(tmp_path, "matrix_add", "agent", lambda: 0, audit_details=payload)

    entry = read_entries(tmp_path)[0]
    assert "args_sha256" in entry["detail_keys"]
    expected_details = {"args_sha256": hash_json_stream(payload)}
    assert entry["details_sha256"] == hashlib.sha256(dumps_canonical(expected_details).encode("utf-8")).hexdigest()


def test_audited_call_failure_still_writes_args_sha256(tmp_path):
    def fail(secret):
        raise AgentError("denied", "Operation denied")

    with pytest.raises(AgentError):
        audited_call(tmp_path, "matrix_delete", "agent", fail, "raw-secret")

    entry = read_entries(tmp_path)[0]
    assert entry["status"] == "failed"
    assert entry["detail_keys"] == ["args_sha256", "code"]
    expected_details = {"code": "denied", "args_sha256": hash_json_stream({"args": ("raw-secret",), "kwargs": {}})}
    assert entry["details_sha256"] == hashlib.sha256(dumps_canonical(expected_details).encode("utf-8")).hexdigest()
