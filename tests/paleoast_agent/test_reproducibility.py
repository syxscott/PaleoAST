from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.artifacts import reproducibility_payload
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def run_pca(tmp_path: Path, run_name: str):
    root = tmp_path / run_name
    store = ProjectStore(root)
    store.create(name=run_name, matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    record = AnalysisService().run(work, "pca", {"n_components": 2})
    return work, record


def read_manifest(work: Path, run_id: str):
    return json.loads((work / "manifests" / f"{run_id}.json").read_text(encoding="utf-8"))


def test_reproducibility_payload_ignores_volatile_fields(tmp_path: Path) -> None:
    work, first = run_pca(tmp_path, "first")
    second = AnalysisService().run(work, "pca", {"n_components": 2})
    first_manifest = read_manifest(work, first.run_id)
    second_manifest = read_manifest(work, second.run_id)

    first_payload = reproducibility_payload(first, first_manifest)
    second_payload = reproducibility_payload(second, second_manifest)

    assert first_payload == second_payload
    assert set(first_payload) == {
        "analysis",
        "status",
        "summary",
        "data",
        "warnings",
        "error",
        "input_hash",
        "params",
        "seed",
        "software",
        "artifact_set",
    }
    assert first_payload["software"] == first_manifest["software"]
    assert first_payload["artifact_set"] == sorted(first_payload["artifact_set"], key=lambda item: item["name"])
    assert all(set(item) == {"name", "format"} for item in first_payload["artifact_set"])
    assert all("<run_id>" in item["name"] for item in first_payload["artifact_set"])
    assert first.run_id not in json.dumps(first_payload)
    assert second.run_id not in json.dumps(second_payload)
    assert not {"started_at", "finished_at", "duration_s", "run_id", "sha256"} & set(first_payload)


def test_reproducibility_payload_excludes_manifest_volatility(tmp_path: Path) -> None:
    work, record = run_pca(tmp_path, "demo")
    manifest = read_manifest(work, record.run_id)
    changed_manifest = copy.deepcopy(manifest)
    changed_manifest["started_at"] = "changed"
    changed_manifest["finished_at"] = "changed"
    changed_manifest["duration_s"] = 999.0
    for artifact in changed_manifest["artifacts"]:
        artifact["sha256"] = "0" * 64
    changed_manifest["artifacts"].reverse()

    assert reproducibility_payload(record, changed_manifest) == reproducibility_payload(record, manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("analysis", "other"),
        ("status", "failed"),
        ("summary", "changed"),
        ("data", {"changed": True}),
        ("warnings", ["changed"]),
        ("error", {"code": "changed"}),
        ("input_hash", "0" * 64),
        ("params", {"n_components": 1}),
        ("seed", 123),
    ],
)
def test_reproducibility_payload_retains_semantic_record_fields(tmp_path: Path, field: str, value) -> None:
    work, record = run_pca(tmp_path, "demo")
    manifest = read_manifest(work, record.run_id)
    changed = copy.deepcopy(record)
    setattr(changed, field, value)

    assert reproducibility_payload(changed, manifest) != reproducibility_payload(record, manifest)


def test_reproducibility_payload_retains_software_and_artifact_set(tmp_path: Path) -> None:
    work, record = run_pca(tmp_path, "demo")
    manifest = read_manifest(work, record.run_id)
    baseline = reproducibility_payload(record, manifest)

    changed_software = copy.deepcopy(manifest)
    changed_software["software"]["python"] = "changed"
    assert reproducibility_payload(record, changed_software) != baseline

    changed_artifacts = copy.deepcopy(manifest)
    changed_artifacts["artifacts"] = changed_artifacts["artifacts"][:-1]
    assert reproducibility_payload(record, changed_artifacts) != baseline


def test_manifest_records_environment_and_plugin_fingerprint(tmp_path: Path) -> None:
    work, record = run_pca(tmp_path, "demo")
    manifest = read_manifest(work, record.run_id)

    assert manifest["software"]["python"]
    assert manifest["software"]["platform"]
    assert manifest["software"]["machine"]
    assert manifest["software"]["dependencies"]["numpy"]
    assert manifest["software"]["plugin"]["module"]
    assert manifest["software"]["plugin"]["qualname"]
    assert manifest["software"]["plugin"]["source_sha256"]
    assert record.software["dependencies"]["numpy"]
    assert record.plugin["module"]
