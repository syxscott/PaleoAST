from __future__ import annotations

import hashlib
import inspect
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService
from plugins.base import AnalysisResult


def working_project(tmp_path: Path) -> Path:
    store = ProjectStore(tmp_path / "demo")
    store.create(name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def stub_service(monkeypatch, analyze) -> AnalysisService:
    service = AnalysisService()
    signature = inspect.Signature(
        [inspect.Parameter("value", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=1, annotation=int)]
    )
    plugin = SimpleNamespace(
        category="general",
        description="Stub analysis",
        parameter_signature=lambda: signature,
        analyze=analyze,
    )
    original_get = service.catalog.registry.get

    def get_plugin(name: str):
        if name == "stub":
            return plugin
        return original_get(name)

    monkeypatch.setattr(service.catalog.registry, "get", get_plugin)
    return service


def test_run_pca_writes_result_and_manifest(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    record = AnalysisService().run(work, "pca", {"n_components": 2})

    assert record.status == "succeeded"
    assert record.summary
    result_path = work / "results" / f"{record.run_id}.json"
    manifest_path = work / "manifests" / f"{record.run_id}.json"
    assert result_path.exists()
    assert manifest_path.exists()
    result = read_json(result_path)
    manifest = read_json(manifest_path)
    assert result == record.to_dict()
    assert manifest["format"] == "paleoast_run_manifest_v1"
    assert manifest["run_id"] == record.run_id
    assert manifest["input_hash"] == record.input_hash
    assert manifest["params"] == {"n_components": 2}
    assert manifest["software"]["paleoast"]
    assert manifest["software"]["python"]
    assert manifest["seed"] is None
    assert manifest["seed_reason"] == "caller_did_not_supply_seed"
    assert manifest["started_at"] == record.started_at
    assert manifest["finished_at"] == record.finished_at
    assert manifest["duration_s"] == record.duration_s
    artifact = next(item for item in manifest["artifacts"] if item["path"] == f"results/{record.run_id}.json")
    assert artifact["kind"] == "result"
    assert artifact["sha256"] == hashlib.sha256(result_path.read_bytes()).hexdigest()
    project = ProjectStore(work).load()
    assert project.manifest["history"][-1] == {
        "run_id": record.run_id,
        "analysis": "pca",
        "status": "succeeded",
    }


def test_workflow_runs_steps_in_order(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    records = AnalysisService().run_workflow(
        work,
        [
            {"analysis": "pca", "params": {"n_components": 1}},
            {"analysis": "pca", "params": {"n_components": 2}},
        ],
    )

    assert [record.params["n_components"] for record in records] == [1, 2]
    assert len({record.run_id for record in records}) == 2
    recipe = read_json(work / "workflows" / "recipe.json")
    assert recipe["format"] == "paleoast_recipe_v1"
    assert len(recipe["steps"]) == 2


def test_unknown_analysis_returns_typed_error(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "not_an_analysis", {})

    assert caught.value.code == "analysis_not_found"


def test_failed_analysis_writes_log_and_duration(tmp_path: Path) -> None:
    work = working_project(tmp_path)

    with pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "pca", {"method": "not_a_method"})

    assert caught.value.code == "analysis_failed"
    run_id = caught.value.details["run_id"]
    assert (work / "results" / f"{run_id}.log").exists()
    assert "Traceback" in (work / "results" / f"{run_id}.log").read_text(encoding="utf-8")
    manifest = read_json(work / "manifests" / f"{run_id}.json")
    assert manifest["status"] == "failed"
    assert manifest["duration_s"] >= 0
    assert manifest["error"]["code"] == "analysis_failed"


@pytest.mark.parametrize(
    "params",
    [
        {"not_a_parameter": 1},
        {"n_components": "two"},
        {"impute_missing": "yes"},
    ],
)
def test_invalid_parameter_names_and_types_are_rejected_before_execution(
    tmp_path: Path, monkeypatch, params: dict[str, object]
) -> None:
    work = working_project(tmp_path)
    service = AnalysisService()
    plugin = service.catalog.registry.get("pca")
    assert plugin is not None
    analyze = Mock()
    monkeypatch.setattr(plugin, "analyze", analyze)

    with pytest.raises(AgentError) as caught:
        service.run(work, "pca", params)

    assert caught.value.code == "invalid_parameters"
    analyze.assert_not_called()
    assert not list((work / "results").glob("*.json"))


def test_non_object_parameters_are_rejected_before_execution(tmp_path: Path, monkeypatch) -> None:
    work = working_project(tmp_path)
    service = AnalysisService()
    plugin = service.catalog.registry.get("pca")
    assert plugin is not None
    analyze = Mock()
    monkeypatch.setattr(plugin, "analyze", analyze)

    with pytest.raises(AgentError) as caught:
        service.run(work, "pca", [])

    assert caught.value.code == "invalid_parameters"
    analyze.assert_not_called()


def test_fixed_seed_reproduces_semantic_results_and_records_seed(tmp_path: Path, monkeypatch) -> None:
    work = working_project(tmp_path)

    def analyze(data, value: int = 1):
        return AnalysisResult(
            name="stub",
            data={"python": random.random() * value, "numpy": float(np.random.random()) * value},
            metadata={"summary": "seeded stub"},
        )

    service = stub_service(monkeypatch, analyze)
    first = service.run(work, "stub", {"value": 2}, seed=123)
    second = service.run(work, "stub", {"value": 2}, seed=123)

    assert first.data == second.data
    assert first.seed == second.seed == 123
    manifest = read_json(work / "manifests" / f"{first.run_id}.json")
    assert manifest["seed"] == 123
    assert manifest["seed_reason"] is None


def test_warnings_are_retained_in_run_record_and_manifest(tmp_path: Path, monkeypatch) -> None:
    work = working_project(tmp_path)

    def analyze(data):
        return AnalysisResult(
            name="stub",
            data={"value": 1},
            metadata={"summary": "ok", "warnings": ["first warning", "second warning"]},
        )

    record = stub_service(monkeypatch, analyze).run(work, "stub", {})
    manifest = read_json(work / "manifests" / f"{record.run_id}.json")

    assert record.warnings == ["first warning", "second warning"]
    assert manifest["warnings"] == record.warnings


@pytest.mark.parametrize(
    ("steps", "code"),
    [
        (None, "invalid_workflow"),
        ([{}], "invalid_workflow"),
        ([{"analysis": "pca", "params": []}], "invalid_workflow"),
        ([{"analysis": "not_an_analysis", "params": {}}], "analysis_not_found"),
        ([{"analysis": "pca", "params": {"n_components": "two"}}], "invalid_parameters"),
    ],
)
def test_invalid_workflow_steps_do_not_change_recipe(tmp_path: Path, steps: object, code: str) -> None:
    work = working_project(tmp_path)
    recipe = work / "workflows" / "recipe.json"
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text('{"sentinel": true}\n', encoding="utf-8")
    before = recipe.read_bytes()

    with pytest.raises(AgentError) as caught:
        AnalysisService().run_workflow(work, steps)

    assert caught.value.code == code
    assert recipe.read_bytes() == before


def test_workflow_preflight_rejects_later_invalid_step_before_running(tmp_path: Path, monkeypatch) -> None:
    work = working_project(tmp_path)
    service = AnalysisService()
    plugin = service.catalog.registry.get("pca")
    assert plugin is not None
    analyze = Mock()
    monkeypatch.setattr(plugin, "analyze", analyze)
    recipe = work / "workflows" / "recipe.json"
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text('{"sentinel": true}\n', encoding="utf-8")
    before = recipe.read_bytes()

    with pytest.raises(AgentError) as caught:
        service.run_workflow(
            work,
            [
                {"analysis": "pca", "params": {"n_components": 1}},
                {"analysis": "pca", "params": {"not_a_parameter": 2}},
            ],
        )

    assert caught.value.code == "invalid_parameters"
    analyze.assert_not_called()
    assert recipe.read_bytes() == before


def test_workflow_callback_and_partial_failure_retain_artifacts(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    seen = []

    with pytest.raises(AgentError) as caught:
        AnalysisService().run_workflow(
            work,
            [
                {"analysis": "pca", "params": {"n_components": 1}},
                {"analysis": "pca", "params": {"method": "not_a_method"}},
            ],
            on_record=seen.append,
        )

    assert caught.value.code == "analysis_failed"
    assert len(seen) == 1
    first = seen[0]
    failed_run_id = caught.value.details["run_id"]
    assert (work / "results" / f"{first.run_id}.json").exists()
    assert (work / "manifests" / f"{first.run_id}.json").exists()
    assert (work / "results" / f"{failed_run_id}.log").exists()
    assert read_json(work / "manifests" / f"{failed_run_id}.json")["status"] == "failed"
    recipe = read_json(work / "workflows" / "recipe.json")
    assert len(recipe["steps"]) == 2
    history = ProjectStore(work).load().manifest["history"]
    assert [entry["status"] for entry in history] == ["succeeded", "failed"]


def test_analysis_result_failure_is_recorded_and_raised(tmp_path: Path, monkeypatch) -> None:
    work = working_project(tmp_path)

    def analyze(data):
        return AnalysisResult.failure("stub", "reported failure")

    with pytest.raises(AgentError) as caught:
        stub_service(monkeypatch, analyze).run(work, "stub", {})

    assert caught.value.code == "analysis_failed"
    assert str(caught.value) == "reported failure"
    run_id = caught.value.details["run_id"]
    result = read_json(work / "results" / f"{run_id}.json")
    manifest = read_json(work / "manifests" / f"{run_id}.json")
    assert result["status"] == "failed"
    assert result["error"]["message"] == "reported failure"
    assert manifest["status"] == "failed"
    assert (work / "results" / f"{run_id}.log").exists()


def test_invalid_seed_restores_random_state_and_writes_failure(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    with pytest.raises(AgentError) as caught:
        AnalysisService().run(work, "pca", {}, seed=-1)

    assert caught.value.code == "analysis_failed"
    assert random.getstate() == python_state
    current_numpy_state = np.random.get_state()
    assert current_numpy_state[0] == numpy_state[0]
    assert np.array_equal(current_numpy_state[1], numpy_state[1])
    assert current_numpy_state[2:] == numpy_state[2:]
    assert (work / "results" / f"{caught.value.details['run_id']}.log").exists()


def test_workflow_rejects_invalid_project_before_writing_recipe(tmp_path: Path) -> None:
    root = tmp_path / "not_a_project"
    root.mkdir()
    (root / "project.json").write_text("{}", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        AnalysisService().run_workflow(root, [])

    assert caught.value.code == "invalid_project"
    assert not (root / "workflows" / "recipe.json").exists()


def test_workflow_recipe_records_the_seed_needed_to_replay_it(tmp_path: Path) -> None:
    """A recipe without its seed cannot be replayed.

    The seed decides every random draw in the run and the steps do not carry
    it, so re-running a recorded recipe produced different numbers with nothing
    to say why.
    """

    work = working_project(tmp_path)
    AnalysisService().run_workflow(work, [{"analysis": "pca", "params": {"n_components": 1}}], seed=7)

    recipe = read_json(work / "workflows" / "recipe.json")

    assert recipe["seed"] == 7
    assert recipe["format"] == "paleoast_recipe_v1"
