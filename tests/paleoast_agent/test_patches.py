from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.hashing import hash_file
from paleoast_agent.patches import PATCH_FORMAT, PatchService, safe_relative_path
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def patch_project(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0], [2.0]], col_labels=["x"]))
    (root / "data" / "obsolete.txt").write_text("obsolete", encoding="utf-8")
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    (work / "data" / "obsolete.txt").unlink()
    (work / "results" / "run_001.json").write_text(
        json.dumps(
            {
                "run_id": "run_001",
                "analysis": "pca",
                "status": "succeeded",
                "summary": "PCA complete",
                "warnings": [],
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    matrix_path = work / "data" / "matrix.json"
    matrix_path.write_text(
        matrix_path.read_text(encoding="utf-8").replace('"name":"Unnamed"', '"name":"Changed"'),
        encoding="utf-8",
    )
    (work / "workflows" / "recipe.json").write_text(
        '{"format":"paleoast_recipe_v1","steps":[{"analysis":"pca","params":{}}]}',
        encoding="utf-8",
    )
    return root


def read_patch(root: Path, patch_id: str = "agent_001") -> dict[str, Any]:
    return json.loads((root / "patches" / f"{patch_id}.json").read_text(encoding="utf-8"))


def write_patch(root: Path, patch: dict[str, Any], patch_id: str = "agent_001") -> None:
    ProjectStore.write_json(root / "patches" / f"{patch_id}.json", patch)


def test_create_patch_records_add_modify_delete(tmp_path):
    root = patch_project(tmp_path)
    work = root / "snapshots" / "agent_001"

    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")

    operations = {(item["op"], item["path"]): item["sha256"] for item in patch["changes"]}
    assert operations == {
        ("add", "results/run_001.json"): hash_file(work / "results" / "run_001.json"),
        ("modify", "data/matrix.json"): hash_file(work / "data" / "matrix.json"),
        ("modify", "workflows/recipe.json"): hash_file(work / "workflows" / "recipe.json"),
        ("delete", "data/obsolete.txt"): hash_file(root / "snapshots" / "base_001" / "data" / "obsolete.txt"),
    }
    assert patch["format"] == PATCH_FORMAT
    assert patch["base_snapshot_id"] == "base_001"
    assert patch["base_hash"] == SnapshotService(ProjectStore(root)).hash("base_001")
    assert patch["input_hash"] == hash_file(work / "data" / "matrix.json")
    assert read_patch(root) == patch


def test_duplicate_patch_ids_return_patch_exists(tmp_path):
    root = patch_project(tmp_path)
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    with pytest.raises(AgentError) as caught:
        PatchService.create(root, "base_001", "agent_001", "agent_001")

    assert caught.value.code == "patch_exists"


@pytest.mark.parametrize("patch_id", ["", "../escape", "a/b", "A" * 65, None])
def test_create_rejects_invalid_patch_ids(tmp_path, patch_id):
    root = patch_project(tmp_path)

    with pytest.raises(AgentError) as caught:
        PatchService.create(root, "base_001", "agent_001", patch_id)

    assert caught.value.code == "invalid_identifier"


@pytest.mark.parametrize(
    "value",
    [
        "",
        ".",
        "..",
        "../escape",
        "data/../../escape",
        "/absolute",
        "C:/absolute",
        "C:relative",
        "data/C:/escape",
        "data/C:escape",
        "data/file:stream",
        r"\\server\share",
        r"data\matrix.json",
        "data/" + chr(0) + "matrix.json",
        None,
    ],
)
def test_safe_relative_path_rejects_unsafe_values(value):
    with pytest.raises(AgentError) as caught:
        safe_relative_path(value)

    assert caught.value.code == "path_escape"


def test_safe_relative_path_accepts_nested_project_path():
    assert safe_relative_path("data/matrix.json") == Path("data") / "matrix.json"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("format", "paleoast_patch_v2", "invalid_patch"),
        ("patch_id", "different", "invalid_patch"),
        ("base_snapshot_id", "../escape", "invalid_identifier"),
        ("working_snapshot_id", "bad/id", "invalid_identifier"),
        ("base_hash", "abc", "invalid_patch"),
        ("input_hash", "g" * 64, "invalid_patch"),
        ("changes", {}, "invalid_patch"),
    ],
)
def test_load_rejects_malformed_patch_fields(tmp_path, field, value, code):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch[field] = value
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == code


@pytest.mark.parametrize(
    "field",
    ["format", "patch_id", "base_snapshot_id", "working_snapshot_id", "base_hash", "input_hash", "changes"],
)
def test_load_rejects_missing_patch_fields(tmp_path, field):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    del patch[field]
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == "invalid_patch"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (None, "invalid_patch"),
        ({}, "invalid_patch"),
        ({"op": "move", "path": "data/matrix.json", "sha256": "0" * 64}, "invalid_patch"),
        ({"op": "add", "path": "../escape", "sha256": "0" * 64}, "path_escape"),
        ({"op": "add", "path": "data/matrix.json", "sha256": "bad"}, "invalid_patch"),
        ({"op": "add", "path": "data/matrix.json"}, "invalid_patch"),
    ],
)
def test_load_rejects_malformed_changes(tmp_path, change, code):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch["changes"] = [change]
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == code


@pytest.mark.parametrize("relative", ["data/C:/escape", "data/C:escape", "data/file:stream"])
def test_load_rejects_embedded_drive_or_ads_paths(tmp_path, relative):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch["changes"] = [{"op": "add", "path": relative, "sha256": "0" * 64}]
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService._load(root, "agent_001")

    assert caught.value.code == "path_escape"


def test_load_rejects_duplicate_change_paths(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch["changes"].append(dict(patch["changes"][0]))
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == "invalid_patch"


@pytest.mark.parametrize("text", ["{", "[]"])
def test_load_rejects_malformed_patch_json(tmp_path, text):
    root = patch_project(tmp_path)
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    (root / "patches" / "agent_001.json").write_text(text, encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == "invalid_patch"


def test_missing_patch_returns_patch_not_found(tmp_path):
    root = patch_project(tmp_path)

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == "patch_not_found"


def test_create_rejects_snapshot_symlink_escape(tmp_path):
    root = patch_project(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = root / "snapshots" / "agent_001" / "escape.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        PatchService.create(root, "base_001", "agent_001", "agent_001")

    assert caught.value.code == "path_escape"


def test_load_rejects_patch_file_symlink_escape(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    patch_path = root / "patches" / "agent_001.json"
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(patch), encoding="utf-8")
    patch_path.unlink()
    try:
        patch_path.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")

    with pytest.raises(AgentError) as caught:
        PatchService.preview(root, "agent_001")

    assert caught.value.code == "path_escape"


def test_validate_accepts_matching_baseline_and_content(tmp_path):
    root = patch_project(tmp_path)
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    current_hash = ProjectStore(root).hash()

    assert PatchService.validate(root, "agent_001") == {
        "valid": True,
        "patch_id": "agent_001",
        "current_hash": current_hash,
    }
    assert PatchService.validate(root, "agent_001", current_hash)["valid"] is True


def test_validate_reports_current_baseline_conflict_details(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    matrix_path = root / "data" / "matrix.json"
    matrix_path.write_text(matrix_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    actual_hash = ProjectStore(root).hash()

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "baseline_conflict"
    assert caught.value.details == {"expected_hash": patch["base_hash"], "actual_hash": actual_hash}


def test_validate_uses_supplied_current_hash_for_baseline_conflict(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001", "0" * 64)

    assert caught.value.code == "baseline_conflict"
    assert caught.value.details == {"expected_hash": patch["base_hash"], "actual_hash": "0" * 64}


def test_validate_verifies_actual_base_snapshot_hash(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    (root / "snapshots" / "base_001" / "tampered.txt").write_text("tampered", encoding="utf-8")
    actual_hash = SnapshotService(ProjectStore(root)).hash("base_001")

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "baseline_conflict"
    assert caught.value.details == {"expected_hash": patch["base_hash"], "actual_hash": actual_hash}


@pytest.mark.parametrize("relative", ["results/run_001.json", "workflows/recipe.json"])
def test_validate_rejects_working_content_mismatch(tmp_path, relative):
    root = patch_project(tmp_path)
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    source = root / "snapshots" / "agent_001" / relative
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "patch_content_mismatch"
    assert caught.value.details["path"] == relative


def test_validate_rejects_input_hash_mismatch(tmp_path):
    root = patch_project(tmp_path)
    PatchService.create(root, "base_001", "agent_001", "agent_001")
    matrix_path = root / "snapshots" / "agent_001" / "data" / "matrix.json"
    matrix_path.write_text(matrix_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "patch_content_mismatch"
    assert caught.value.details["path"] == "data/matrix.json"


def test_validate_rejects_delete_hash_tampering(tmp_path):
    root = patch_project(tmp_path)
    patch = PatchService.create(root, "base_001", "agent_001", "agent_001")
    delete_change = next(item for item in patch["changes"] if item["op"] == "delete")
    delete_change["sha256"] = "0" * 64
    write_patch(root, patch)

    with pytest.raises(AgentError) as caught:
        PatchService.validate(root, "agent_001")

    assert caught.value.code == "patch_content_mismatch"
    assert caught.value.details["path"] == "data/obsolete.txt"


def test_preview_returns_compact_run_summaries_and_figures(tmp_path):
    root = patch_project(tmp_path)
    work = root / "snapshots" / "agent_001"
    large_marker = "large-result-data" * 100
    ProjectStore.write_json(
        work / "results" / "run_001.json",
        {
            "run_id": "run_001",
            "analysis": "pca",
            "status": "succeeded",
            "summary": "PCA complete",
            "data": {"scores": [large_marker]},
            "warnings": ["first warning"],
            "error": None,
            "params": {"n_components": 2},
            "started_at": "2026-12-07T00:00:00Z",
        },
    )
    ProjectStore.write_json(
        work / "results" / "run_002.json",
        {
            "run_id": "run_002",
            "analysis": "pca",
            "status": "failed",
            "summary": "PCA failed",
            "data": {"details": large_marker},
            "warnings": ["second warning"],
            "error": {"code": "analysis_failed", "message": "failed"},
        },
    )
    (work / "figures" / "run_001_plot.png").write_bytes(b"figure")
    PatchService.create(root, "base_001", "agent_001", "agent_001")

    preview = PatchService.preview(root, "agent_001")

    assert preview["patch_id"] == "agent_001"
    assert preview["changes"]
    assert preview["runs"] == [
        {
            "run_id": "run_001",
            "analysis": "pca",
            "status": "succeeded",
            "summary": "PCA complete",
            "warnings": ["first warning"],
            "error": None,
        },
        {
            "run_id": "run_002",
            "analysis": "pca",
            "status": "failed",
            "summary": "PCA failed",
            "warnings": ["second warning"],
            "error": {"code": "analysis_failed", "message": "failed"},
        },
    ]
    assert preview["warnings"] == ["first warning", "second warning"]
    assert preview["figures"] == ["figures/run_001_plot.png"]
    assert large_marker not in json.dumps(preview)
