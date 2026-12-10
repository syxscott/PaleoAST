from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from paleoast_agent import job_store as job_store_module
from paleoast_agent.errors import AgentError
from paleoast_agent.job_store import JobStore
from paleoast_agent.jsoncodec import dumps_canonical


def test_create_persists_canonical_record_and_defaults(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    payload: dict[str, Any] = {"analysis": "pca", "params": {"n_components": 2}}

    store.create("job_001", payload)

    record = store.get("job_001")
    assert record["job_id"] == "job_001"
    assert record["status"] == "queued"
    assert isinstance(record["created_at"], float)
    assert record["analysis"] == "pca"
    assert record["params"] == {"n_components": 2}
    assert payload == {"analysis": "pca", "params": {"n_components": 2}}
    path = tmp_path / ".paleoast" / "jobs" / "job_001.json"
    assert path.read_text(encoding="utf-8") == dumps_canonical(record)
    assert JobStore(tmp_path).get("job_001") == record


def test_create_preserves_explicit_fields_and_rejects_duplicate(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("job_001", {"status": "running", "created_at": 123.5})

    assert store.get("job_001") == {"job_id": "job_001", "status": "running", "created_at": 123.5}
    with pytest.raises(AgentError) as caught:
        store.create("job_001", {"created_at": 456.0})
    assert caught.value.code == "job_exists"


def test_create_rejects_non_object_payload(tmp_path: Path) -> None:
    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).create("job_001", ["not", "an", "object"])  # type: ignore[arg-type]
    assert caught.value.code == "invalid_job_payload"


def test_create_rolls_back_record_when_prune_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path)

    def fail_prune() -> None:
        raise OSError("prune failed")

    monkeypatch.setattr(store, "_prune", fail_prune)

    with pytest.raises(AgentError) as caught:
        store.create("job_001", {"created_at": 1.0})

    assert caught.value.code == "job_store_io_error"
    with pytest.raises(AgentError) as missing:
        store.get("job_001")
    assert missing.value.code == "job_not_found"
    assert store.list()["total"] == 0


def test_create_keeps_new_record_when_post_commit_prune_cleanup_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path, max_records=1)
    store.create("old", {"status": "succeeded", "created_at": 1.0})
    jobs_root = tmp_path / ".paleoast" / "jobs"
    original_rmtree = job_store_module.shutil.rmtree
    interrupted = False

    def interrupt_committed_cleanup(path: str | Path, *args: Any, **kwargs: Any) -> None:
        nonlocal interrupted
        if Path(path).name.startswith(".pruned-") and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(job_store_module.shutil, "rmtree", interrupt_committed_cleanup)

    with pytest.raises(KeyboardInterrupt):
        store.create("new", {"status": "queued", "created_at": 2.0})

    assert (jobs_root / "new.json").is_file()
    assert not (jobs_root / "old.json").exists()
    committed = list(jobs_root.glob(".pruned-*"))
    assert len(committed) == 1

    assert store.get("new")["status"] == "queued"
    assert not committed[0].exists()


def test_create_treats_pruned_rename_as_the_commit_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path, max_records=1)
    store.create("old", {"status": "succeeded", "created_at": 1.0})
    jobs_root = tmp_path / ".paleoast" / "jobs"
    original_replace = job_store_module.os.replace
    interrupted = False

    def interrupt_after_commit(source: str | Path, destination: str | Path) -> None:
        nonlocal interrupted
        original_replace(source, destination)
        if Path(destination).name.startswith(".pruned-") and not interrupted:
            interrupted = True
            raise KeyboardInterrupt

    monkeypatch.setattr(job_store_module.os, "replace", interrupt_after_commit)

    with pytest.raises(KeyboardInterrupt):
        store.create("new", {"status": "queued", "created_at": 2.0})

    assert (jobs_root / "new.json").is_file()
    assert not (jobs_root / "old.json").exists()
    committed = list(jobs_root.glob(".pruned-*"))
    assert len(committed) == 1
    assert store.get("new")["status"] == "queued"
    assert not committed[0].exists()


def test_store_maps_directory_io_errors_to_agent_error(tmp_path: Path) -> None:
    path = tmp_path / ".paleoast" / "jobs" / "job_001.json"
    path.mkdir(parents=True)
    store = JobStore(tmp_path)

    with pytest.raises(AgentError) as caught:
        store.get("job_001")

    assert caught.value.code == "job_store_io_error"
    assert isinstance(caught.value.__cause__, OSError)


@pytest.mark.parametrize("created_at", [True, "2026-01-01", float("nan"), float("inf")])
def test_create_rejects_invalid_created_at(tmp_path: Path, created_at: Any) -> None:
    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).create("job_001", {"created_at": created_at})
    assert caught.value.code == "invalid_job_record"


def test_update_persists_fields_and_preserves_other_fields(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("job_001", {"status": "queued", "created_at": 1.0, "analysis": "pca"})

    store.update("job_001", status="running", progress=0.25)

    assert store.get("job_001") == {
        "job_id": "job_001",
        "status": "running",
        "created_at": 1.0,
        "analysis": "pca",
        "progress": 0.25,
    }
    assert JobStore(tmp_path).get("job_001")["progress"] == 0.25


def test_delete_removes_record_and_cancel_marker(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("job_001", {"created_at": 1.0})
    store.request_cancel("job_001")

    store.delete("job_001")
    store.delete("job_001")

    assert store.list()["total"] == 0
    assert not (tmp_path / ".paleoast" / "jobs" / "job_001.cancel").exists()
    with pytest.raises(AgentError) as caught:
        store.get("job_001")
    assert caught.value.code == "job_not_found"


def test_update_unknown_job_raises_job_not_found(tmp_path: Path) -> None:
    store = JobStore(tmp_path)

    with pytest.raises(AgentError) as caught:
        store.update("missing", status="running")
    assert caught.value.code == "job_not_found"


def test_terminal_record_cannot_be_overwritten_by_another_store(tmp_path: Path) -> None:
    first = JobStore(tmp_path)
    second = JobStore(tmp_path)
    first.create("job_001", {"status": "running", "created_at": 1.0})
    first.update("job_001", status="succeeded", result={"value": 1})

    changed = second.update("job_001", status="failed", error={"code": "late"})

    assert first.get("job_001")["status"] == "succeeded"
    assert first.get("job_001")["result"] == {"value": 1}
    assert changed is False


def test_list_is_newest_first_and_reports_pagination(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    for index, created_at in enumerate((1.0, 2.0, 3.0), start=1):
        store.create(f"job_{index}", {"created_at": created_at})

    first = store.list(limit=2, offset=0)
    assert first == {
        "items": [store.get("job_3"), store.get("job_2")],
        "total": 3,
        "limit": 2,
        "offset": 0,
        "next_offset": 2,
    }
    assert store.list(limit=2, offset=2) == {
        "items": [store.get("job_1")],
        "total": 3,
        "limit": 2,
        "offset": 2,
        "next_offset": None,
    }
    assert store.list(limit=2, offset=3) == {
        "items": [],
        "total": 3,
        "limit": 2,
        "offset": 3,
        "next_offset": None,
    }


def test_list_empty_store(tmp_path: Path) -> None:
    assert JobStore(tmp_path).list() == {
        "items": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
        "next_offset": None,
    }
    assert not (tmp_path / ".paleoast").exists()


def test_read_only_operations_do_not_create_job_storage(tmp_path: Path) -> None:
    store = JobStore(tmp_path)

    assert store.consume_cancel("missing") is False
    assert store.has_cancel("missing") is False
    assert store.mark_interrupted() == 0
    with pytest.raises(AgentError) as caught:
        store.get("missing")
    assert caught.value.code == "job_not_found"
    assert not (tmp_path / ".paleoast").exists()


@pytest.mark.parametrize("limit", [0, 101, True, 1.5])
def test_list_rejects_invalid_limit(tmp_path: Path, limit: Any) -> None:
    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).list(limit=limit)
    assert caught.value.code == "invalid_limit"


@pytest.mark.parametrize("offset", [-1, True, 1.5])
def test_list_rejects_invalid_offset(tmp_path: Path, offset: Any) -> None:
    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).list(offset=offset)
    assert caught.value.code == "invalid_offset"


@pytest.mark.parametrize("job_id", ["", "../escape", "a/b", "a\\b", "C:escape", ".hidden", "a" * 65])
def test_job_id_must_be_a_short_safe_identifier(tmp_path: Path, job_id: str) -> None:
    store = JobStore(tmp_path)

    with pytest.raises(AgentError) as caught:
        store.create(job_id, {"created_at": 1.0})
    assert caught.value.code == "invalid_identifier"


@pytest.mark.parametrize("max_records", [0, -1, True, 1.5])
def test_max_records_must_be_a_positive_integer(tmp_path: Path, max_records: Any) -> None:
    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path, max_records=max_records)
    assert caught.value.code == "invalid_max_records"


def test_cancel_marker_is_persistent_and_consumed_once(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("job_001", {"created_at": 1.0})

    store.request_cancel("job_001")
    marker = tmp_path / ".paleoast" / "jobs" / "job_001.cancel"
    assert marker.is_file()
    assert JobStore(tmp_path).consume_cancel("job_001") is True
    assert not marker.exists()
    assert store.consume_cancel("job_001") is False

    store.request_cancel("job_001")
    assert store.consume_cancel("job_001") is True


def test_mark_interrupted_marks_only_active_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    store.create("queued", {"status": "queued", "created_at": 1.0})
    store.create("running", {"status": "running", "created_at": 2.0, "error": {"code": "old", "message": "old"}})
    store.create("succeeded", {"status": "succeeded", "created_at": 3.0})
    store.create("failed", {"status": "failed", "created_at": 4.0})
    store.create("cancelled", {"status": "cancelled", "created_at": 5.0})

    assert store.mark_interrupted() == 2
    assert store.get("queued")["status"] == "failed"
    assert store.get("queued")["error"]["code"] == "job_interrupted"
    assert store.get("running")["status"] == "failed"
    running_error = store.get("running")["error"]
    assert set(running_error) == {"code", "message", "details", "retryable", "traceback"}
    assert running_error["code"] == "job_interrupted"
    assert running_error["message"]
    assert running_error["details"] == {}
    assert running_error["retryable"] is True
    assert running_error["traceback"] is None
    assert store.get("succeeded")["status"] == "succeeded"
    assert store.get("failed")["status"] == "failed"
    assert store.get("cancelled")["status"] == "cancelled"
    assert JobStore(tmp_path).mark_interrupted() == 0


def test_mark_interrupted_empty_store_returns_zero(tmp_path: Path) -> None:
    assert JobStore(tmp_path).mark_interrupted() == 0


def test_retention_prefers_old_terminal_records(tmp_path: Path) -> None:
    store = JobStore(tmp_path, max_records=2)
    store.create("active_old", {"status": "running", "created_at": 1.0})
    store.create("terminal_mid", {"status": "succeeded", "created_at": 2.0})
    store.create("active_new", {"status": "queued", "created_at": 3.0})

    assert [item["job_id"] for item in store.list()["items"]] == ["active_new", "active_old"]
    with pytest.raises(AgentError) as caught:
        store.get("terminal_mid")
    assert caught.value.code == "job_not_found"


def test_retention_keeps_active_records_when_limit_is_exceeded(tmp_path: Path) -> None:
    store = JobStore(tmp_path, max_records=2)
    for index in range(3):
        store.create(f"job_{index}", {"status": "running", "created_at": float(index)})

    assert [item["job_id"] for item in store.list()["items"]] == ["job_2", "job_1", "job_0"]
    assert all(store.get(f"job_{index}")["status"] == "running" for index in range(3))


def test_retention_removes_cancel_marker_with_record(tmp_path: Path) -> None:
    store = JobStore(tmp_path, max_records=1)
    store.create("old", {"status": "succeeded", "created_at": 1.0})
    store.request_cancel("old")
    store.create("new", {"status": "queued", "created_at": 2.0})

    assert not (tmp_path / ".paleoast" / "jobs" / "old.cancel").exists()
    assert store.consume_cancel("old") is False


def test_get_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / ".paleoast" / "jobs" / "job_001.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).get("job_001")
    assert caught.value.code == "invalid_job_record"


def test_get_rejects_mismatched_record_identifier(tmp_path: Path) -> None:
    path = tmp_path / ".paleoast" / "jobs" / "job_001.json"
    path.parent.mkdir(parents=True)
    path.write_text(dumps_canonical({"job_id": "other", "created_at": 1.0}), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        JobStore(tmp_path).get("job_001")
    assert caught.value.code == "invalid_job_record"
