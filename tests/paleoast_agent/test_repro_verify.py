from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
from importlib import metadata
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def make_manifest(run_id: str = "left") -> dict:
    return {
        "format": "paleoast_run_manifest_v1",
        "run_id": run_id,
        "analysis": "pca",
        "params": {"n_components": 2},
        "input_hash": "a" * 64,
        "software": {
            "python": "3.11.0",
            "platform": "test-platform",
            "dependencies": {"numpy": "1.26.4"},
        },
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:01Z",
        "duration_s": 1.0,
        "seed": 42,
        "seed_reason": None,
        "status": "succeeded",
        "warnings": [],
        "error": None,
        "artifacts": [
            {"path": f"results/{run_id}.json", "kind": "result", "format": "json", "sha256": "b" * 64},
            {
                "path": f"figures/{run_id}_pca_scores.png",
                "kind": "figure",
                "format": "png",
                "mime_type": "image/png",
                "sha256": "c" * 64,
            },
        ],
    }


def compare(left: dict, right: dict, **kwargs) -> dict:
    from paleoast_agent.repro_verify import compare_manifests

    return compare_manifests(left, right, **kwargs)


def verify(root: Path, run_id: str, baseline_run_id: str, **kwargs) -> dict:
    from paleoast_agent.repro_verify import verify_run

    return verify_run(root, run_id, baseline_run_id, **kwargs)


def run_pca(tmp_path: Path):
    store = ProjectStore(tmp_path / "project")
    store.create(name="repro", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    work = snapshots.create_working_copy("base_001", "agent_001")
    first = AnalysisService().run(work, "pca", {"n_components": 2}, seed=42)
    second = AnalysisService().run(work, "pca", {"n_components": 2}, seed=42)
    return work, first, second


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def refresh_result_hash(work: Path, run_id: str) -> None:
    result_path = work / "results" / f"{run_id}.json"
    manifest_path = work / "manifests" / f"{run_id}.json"
    manifest = read_json(manifest_path)
    for artifact in manifest["artifacts"]:
        if artifact.get("kind") == "result":
            artifact["sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    write_json(manifest_path, manifest)


def test_compare_ignores_run_identity_timings_hashes_and_artifact_order() -> None:
    left = make_manifest("left")
    right = make_manifest("right")
    right["started_at"] = "2027-02-03T04:05:06Z"
    right["finished_at"] = "2027-02-03T04:05:07Z"
    right["duration_s"] = 999.0
    right["artifacts"].reverse()
    for artifact in right["artifacts"]:
        artifact["sha256"] = "0" * 64

    report = compare(left, right)

    assert report["equivalent"] is True
    assert report["environment_equal"] is True
    assert report["artifacts_equal"] is True
    assert report["semantic_equal"] is True
    assert report["differences"] == []
    assert report["rtol"] == 1e-7
    assert report["atol"] == 1e-12


@pytest.mark.parametrize(
    ("left_value", "right_value", "expected"),
    [
        (1.0, 1.00000005, True),
        (0.0, 5e-13, True),
        (0.0, 2e-12, False),
        (2, 2.0, True),
    ],
)
def test_compare_uses_explicit_default_numeric_tolerances(left_value, right_value, expected: bool) -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["params"]["value"] = left_value
    right["params"]["value"] = right_value

    assert compare(left, right)["equivalent"] is expected


def test_compare_honors_custom_rtol_and_atol() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["params"]["relative"] = 1.0
    right["params"]["relative"] = 1.001
    left["params"]["absolute"] = 0.0
    right["params"]["absolute"] = 1e-9

    assert compare(left, right)["equivalent"] is False
    report = compare(left, right, rtol=0.01, atol=1e-8)
    assert report["equivalent"] is True
    assert report["rtol"] == 0.01
    assert report["atol"] == 1e-8


def test_compare_does_not_treat_booleans_as_numbers() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["params"]["flag"] = True
    right["params"]["flag"] = 1

    report = compare(left, right)

    assert report["equivalent"] is False
    assert report["semantic_differences"][0]["path"] == "params.flag"


def test_compare_recurses_into_nested_result_data_and_list_shapes() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["data"] = {"scores": [[1.0, 2.0], [3.0, 4.0]]}
    right["data"] = {"scores": [[1.0, 2.0], [3.0, 4.0 + 1e-13]]}
    assert compare(left, right)["equivalent"] is True

    right["data"]["scores"][1][1] = 5.0
    report = compare(left, right)
    assert report["equivalent"] is False
    assert report["semantic_differences"][0]["path"] == "data.scores[1][1]"

    right["data"]["scores"].append([5.0, 6.0])
    assert compare(left, right)["equivalent"] is False


def test_compare_reports_environment_differences_separately() -> None:
    left = make_manifest()
    right = make_manifest("right")
    right["software"]["python"] = "3.12.0"

    report = compare(left, right)

    assert report["equivalent"] is False
    assert report["environment_equal"] is False
    assert report["artifacts_equal"] is True
    assert report["semantic_equal"] is True
    assert report["environment_differences"] == [
        {
            "path": "software.python",
            "left": "3.11.0",
            "right": "3.12.0",
            "left_present": True,
            "right_present": True,
        }
    ]


def test_compare_reports_artifact_metadata_and_membership_differences() -> None:
    left = make_manifest()
    right = make_manifest("right")
    right["artifacts"][0]["format"] = "csv"

    report = compare(left, right)
    assert report["equivalent"] is False
    assert report["artifacts_equal"] is False
    assert report["artifact_differences"][0]["path"] == "artifacts[results/<run_id>.json].format"

    right = make_manifest("right")
    right["artifacts"].pop()
    report = compare(left, right)
    assert report["equivalent"] is False
    difference = report["artifact_differences"][0]
    assert difference["path"] == "artifacts[figures/<run_id>_pca_scores.png]"
    assert difference["left_present"] is True
    assert difference["right_present"] is False


def test_compare_does_not_mutate_inputs() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left_before = copy.deepcopy(left)
    right_before = copy.deepcopy(right)

    compare(left, right)

    assert left == left_before
    assert right == right_before


@pytest.mark.parametrize(
    "bad_manifest",
    [
        None,
        [],
        {},
        {"format": "wrong"},
        {"format": "paleoast_run_manifest_v1", "run_id": "x"},
        {**make_manifest(), "artifacts": "not-a-list"},
        {**make_manifest(), "artifacts": [{"path": "../escape.json", "kind": "result"}]},
        {
            **make_manifest(),
            "artifacts": [
                {"path": "results/left.json", "kind": "result"},
                {"path": "results/left.json", "kind": "result"},
            ],
        },
    ],
)
def test_compare_rejects_corrupt_manifests_with_typed_error(bad_manifest) -> None:
    with pytest.raises(AgentError) as caught:
        compare(bad_manifest, make_manifest("right"))

    assert caught.value.code == "invalid_manifest"


@pytest.mark.parametrize("kwargs", [{"rtol": -1}, {"atol": -1}, {"rtol": math.inf}, {"atol": math.nan}, {"rtol": True}])
def test_compare_rejects_invalid_tolerances_with_typed_error(kwargs) -> None:
    with pytest.raises(AgentError) as caught:
        compare(make_manifest(), make_manifest("right"), **kwargs)

    assert caught.value.code == "invalid_tolerance"


def test_verify_run_accepts_two_real_pca_runs(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)

    report = verify(work, second.run_id, first.run_id)

    assert report["equivalent"] is True
    assert report["run_id"] == second.run_id
    assert report["baseline_run_id"] == first.run_id
    assert report["manifest_equal"] is True
    assert report["result_equal"] is True
    assert report["environment_equal"] is True
    assert report["artifacts_equal"] is True
    assert report["differences"] == []


def test_verify_run_reports_result_semantic_mismatch(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    result_path = work / "results" / f"{second.run_id}.json"
    result = read_json(result_path)
    result["summary"] = "changed summary"
    write_json(result_path, result)
    refresh_result_hash(work, second.run_id)

    report = verify(work, second.run_id, first.run_id)

    assert report["equivalent"] is False
    assert report["manifest_equal"] is True
    assert report["result_equal"] is False
    assert report["result_differences"][0]["path"] == "result.summary"


def test_verify_run_reports_environment_and_artifact_mismatches(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    manifest_path = work / "manifests" / f"{second.run_id}.json"
    manifest = read_json(manifest_path)
    manifest["software"]["python"] = "changed"
    manifest["artifacts"].pop()
    write_json(manifest_path, manifest)

    report = verify(work, second.run_id, first.run_id)

    assert report["equivalent"] is False
    assert report["environment_equal"] is False
    assert report["artifacts_equal"] is False
    assert report["environment_differences"]
    assert report["artifact_differences"]


def test_verify_run_applies_tolerance_to_result_numbers(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)

    def first_number(value, path="result.data"):
        if isinstance(value, dict):
            for key, item in value.items():
                found = first_number(item, f"{path}.{key}")
                if found:
                    return found
        elif isinstance(value, list):
            for index, item in enumerate(value):
                found = first_number(item, f"{path}[{index}]")
                if found:
                    return found
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) > 1:
            return value, path
        return None

    result_path = work / "results" / f"{second.run_id}.json"
    result = read_json(result_path)
    original, path = first_number(result["data"])
    result["data"] = _replace_path(result["data"], path.removeprefix("result.data."), original * (1 + 5e-8))
    write_json(result_path, result)
    refresh_result_hash(work, second.run_id)

    assert verify(work, second.run_id, first.run_id)["equivalent"] is True
    strict = verify(work, second.run_id, first.run_id, rtol=0, atol=0)
    assert strict["equivalent"] is False
    assert strict["result_differences"][0]["path"] == path


def _replace_path(value, path: str, replacement):
    parts = path.replace("[", ".").replace("]", "").split(".")
    current = value
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    last = parts[-1]
    if isinstance(current, list):
        current[int(last)] = replacement
    else:
        current[last] = replacement
    return value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "failed"),
        ("params", {"n_components": 1}),
        ("seed", 43),
        ("warnings", ["tampered"]),
        ("error", {"code": "tampered"}),
        ("input_hash", "0" * 64),
    ],
)
def test_verify_run_rejects_tampered_result_checksum(tmp_path: Path, field: str, value) -> None:
    work, first, second = run_pca(tmp_path)
    result_path = work / "results" / f"{second.run_id}.json"
    result = read_json(result_path)
    result[field] = value
    write_json(result_path, result)

    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)

    assert caught.value.code == "artifact_checksum_mismatch"
    assert caught.value.details["run_id"] == second.run_id


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "failed"),
        ("params", {"n_components": 1}),
        ("seed", 43),
        ("warnings", ["tampered"]),
        ("error", {"code": "tampered"}),
        ("input_hash", "0" * 64),
    ],
)
def test_verify_run_rejects_result_manifest_semantic_mismatch(tmp_path: Path, field: str, value) -> None:
    work, first, second = run_pca(tmp_path)
    result_path = work / "results" / f"{second.run_id}.json"
    result = read_json(result_path)
    result[field] = value
    write_json(result_path, result)
    refresh_result_hash(work, second.run_id)

    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)

    assert caught.value.code == "invalid_result"
    assert field in caught.value.details["fields"]


def test_verify_run_rejects_missing_figure_artifact(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    manifest = read_json(work / "manifests" / f"{second.run_id}.json")
    figure = next(artifact for artifact in manifest["artifacts"] if artifact.get("kind") == "figure")
    (work / figure["path"]).unlink()

    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)

    assert caught.value.code == "artifact_not_found"
    assert caught.value.details["path"] == figure["path"]


@pytest.mark.parametrize("sha256", [None, 123, "xyz", "a" * 63])
def test_verify_run_rejects_missing_or_invalid_artifact_sha256(tmp_path: Path, sha256) -> None:
    work, first, second = run_pca(tmp_path)
    manifest_path = work / "manifests" / f"{second.run_id}.json"
    manifest = read_json(manifest_path)
    figure = next(artifact for artifact in manifest["artifacts"] if artifact.get("kind") == "figure")
    if sha256 is None:
        figure.pop("sha256")
    else:
        figure["sha256"] = sha256
    write_json(manifest_path, manifest)

    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)

    assert caught.value.code == "invalid_manifest"


def test_verify_run_rejects_corrupt_figure_artifact(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    manifest = read_json(work / "manifests" / f"{second.run_id}.json")
    figure = next(artifact for artifact in manifest["artifacts"] if artifact.get("kind") == "figure")
    (work / figure["path"]).write_bytes(b"corrupt figure")

    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)

    assert caught.value.code == "artifact_checksum_mismatch"
    assert caught.value.details["path"] == figure["path"]


def test_verify_run_rejects_mixed_numeric_parameter_difference(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    for record, value in ((first, 1_000_000_000), (second, 1_000_000_050.0)):
        result_path = work / "results" / f"{record.run_id}.json"
        result = read_json(result_path)
        result["params"]["cv_folds"] = value
        write_json(result_path, result)
        refresh_result_hash(work, record.run_id)

        manifest_path = work / "manifests" / f"{record.run_id}.json"
        manifest = read_json(manifest_path)
        manifest["params"]["cv_folds"] = value
        write_json(manifest_path, manifest)

    report = verify(work, second.run_id, first.run_id)

    assert report["equivalent"] is False
    assert "params.cv_folds" in {item["path"] for item in report["semantic_differences"]}


def test_compare_requires_exact_seed_values() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["seed"] = 1_000_000_000
    right["seed"] = 1_000_000_050

    report = compare(left, right)

    assert report["equivalent"] is False
    assert report["semantic_differences"][0]["path"] == "seed"


def test_compare_requires_exact_discrete_counts_and_ids() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["data"] = {"counts": [1_000_000_000], "sample_id": 1_000_000_000}
    right["data"] = {"counts": [1_000_000_050], "sample_id": 1_000_000_050}

    report = compare(left, right)

    assert report["equivalent"] is False
    assert {item["path"] for item in report["semantic_differences"]} == {
        "data.counts[0]",
        "data.sample_id",
    }


@pytest.mark.parametrize("name", ["rtol", "atol"])
def test_compare_rejects_huge_integer_tolerances_with_typed_error(name: str) -> None:
    with pytest.raises(AgentError) as caught:
        compare(make_manifest(), make_manifest("right"), **{name: 10**10000})

    assert caught.value.code == "invalid_tolerance"


def test_compare_compares_huge_integer_seeds_exactly() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["seed"] = 10**10000
    right["seed"] = 10**10000 + 1

    report = compare(left, right)

    assert report["equivalent"] is False
    assert report["semantic_differences"][0]["path"] == "seed"


def test_compare_handles_huge_integer_float_comparison_exactly() -> None:
    left = make_manifest()
    right = make_manifest("right")
    left["params"]["value"] = 10**10000
    right["params"]["value"] = 1.0

    report = compare(left, right)

    assert report["equivalent"] is False
    assert report["semantic_differences"][0]["path"] == "params.value"


@pytest.mark.parametrize(
    ("artifact_path", "normalized_path"),
    [
        ("results/data.json", "results/data.json"),
        ("results/a_scores.png", "results/<run_id>_scores.png"),
        ("runs/a/results.json", "runs/<run_id>/results.json"),
    ],
)
def test_compare_normalizes_only_explicit_run_id_segments(artifact_path: str, normalized_path: str) -> None:
    left = make_manifest("a")
    left["artifacts"] = [{"path": artifact_path, "kind": "result", "sha256": "b" * 64}]
    right = make_manifest("a")
    right["artifacts"] = []

    report = compare(left, right)

    assert report["artifact_differences"][0]["path"] == f"artifacts[{normalized_path}]"


def test_verify_run_missing_manifest_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AgentError) as caught:
        verify(tmp_path, "missing", "baseline")

    assert caught.value.code == "manifest_not_found"
    assert caught.value.details["run_id"] == "missing"


@pytest.mark.parametrize("content", ["{", "[]", '{"format": "wrong"}'])
def test_verify_run_corrupt_manifest_is_typed(tmp_path: Path, content: str) -> None:
    manifest_path = tmp_path / "manifests" / "run.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(content, encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        verify(tmp_path, "run", "baseline")

    assert caught.value.code == "invalid_manifest"


def test_verify_run_rejects_unsafe_run_id(tmp_path: Path) -> None:
    with pytest.raises(AgentError) as caught:
        verify(tmp_path, "../escape", "baseline")

    assert caught.value.code == "invalid_run_id"


def test_verify_run_missing_or_corrupt_result_is_typed(tmp_path: Path) -> None:
    work, first, second = run_pca(tmp_path)
    result_path = work / "results" / f"{second.run_id}.json"
    result_path.unlink()
    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)
    assert caught.value.code == "result_not_found"

    result_path.write_text("{", encoding="utf-8")
    with pytest.raises(AgentError) as caught:
        verify(work, second.run_id, first.run_id)
    assert caught.value.code == "invalid_result"


def test_export_environment_lock_records_exact_installed_distributions(tmp_path: Path) -> None:
    from paleoast_agent.reproducibility import export_environment_lock

    destination = tmp_path / "nested" / "environment-lock.json"
    lock = export_environment_lock(destination)

    expected = {
        (distribution.metadata["Name"], distribution.version)
        for distribution in metadata.distributions()
        if distribution.metadata["Name"]
    }
    assert {(item["name"], item["version"]) for item in lock["distributions"]} == expected
    assert lock["python"] == platform.python_version()
    assert lock["format"] == "paleoast_environment_lock_v1"
    assert read_json(destination) == lock


def test_export_environment_lock_is_deterministic_and_excludes_environment_variables(
    tmp_path: Path, monkeypatch
) -> None:
    from paleoast_agent.reproducibility import export_environment_lock

    secret = "paleoast-lock-secret"
    monkeypatch.setenv("PALEOAST_LOCK_SECRET", secret)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first = export_environment_lock(first_path)
    second = export_environment_lock(second_path)

    assert first == second
    assert first_path.read_bytes() == second_path.read_bytes()
    assert secret not in first_path.read_text(encoding="utf-8")
    assert "environment_variables" not in first
    assert "env" not in first


def test_repro_matrix_runs_fixed_matrix_twice_and_verifies(tmp_path: Path) -> None:
    from scripts.repro_matrix import ANALYSIS_MATRIX, run_matrix

    report = run_matrix(tmp_path)

    assert report["equivalent"] is True
    assert report["analysis_count"] == len(ANALYSIS_MATRIX)
    assert report["pass_count"] == 2
    assert len(report["checks"]) == len(ANALYSIS_MATRIX)
    assert all(check["equivalent"] for check in report["checks"])
    assert all(check["run_id"] != check["baseline_run_id"] for check in report["checks"])


def test_repro_matrix_cli_fails_on_semantic_mismatch(tmp_path: Path, monkeypatch, capsys) -> None:
    from scripts import repro_matrix

    monkeypatch.setattr(repro_matrix, "run_matrix", lambda root, **kwargs: {"equivalent": False, "checks": []})

    assert repro_matrix.main(["--root", str(tmp_path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["equivalent"] is False
