import json
import os

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.audit import AuditLog
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore


def make_matrix():
    return DataMatrix([[1.0, 2.0], [3.0, 4.0]], row_labels=["a", "b"], col_labels=["x", "y"])


def test_project_round_trip_and_hash(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())

    loaded = ProjectStore(root).load()

    assert loaded.manifest["format"] == "paleoast_project_v1"
    assert loaded.manifest["revision"] == 1
    assert loaded.matrix.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert loaded.matrix.row_labels == ["a", "b"]
    assert loaded.matrix.col_labels == ["x", "y"]
    assert project.root == root.resolve()
    assert store.hash() == ProjectStore(root).hash()


def test_unknown_project_version_is_rejected(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=make_matrix())
    path = root / "project.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).load()
    assert caught.value.code == "unsupported_project_version"


def test_incomplete_manifest_is_rejected(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=make_matrix())
    path = root / "project.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["history"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).load()
    assert caught.value.code == "invalid_project"


def test_invalid_current_state_is_rejected_with_typed_error(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=make_matrix())
    path = root / "project.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["current_state"] = []
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).load()
    assert caught.value.code == "invalid_project"


def test_create_persists_initial_results_and_load_results(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    initial_results = {
        "alpha": {"score": 1, "nested": [1, 2]},
        "bad/key": {"ok": True},
    }

    project = store.create(name="demo", matrix=make_matrix(), initial_results=initial_results)

    assert (root / "results" / "gui_alpha.json").exists()
    assert (root / "results" / "gui_bad_key.json").exists()
    assert store.load_results() == {
        "alpha": {"score": 1, "nested": [1, 2]},
        "bad/key": {"ok": True},
    }
    assert project.manifest["current_state"]["results"] == [
        "results/gui_alpha.json",
        "results/gui_bad_key.json",
    ]


def test_current_state_indexes_results_figures_and_manifests(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())
    ProjectStore.write_json(root / "results" / "gui_zeta.json", {"value": 2})
    ProjectStore.write_json(root / "results" / "gui_alpha.json", {"value": 1})
    ProjectStore.write_json(root / "manifests" / "zeta.json", {"run": 2})
    ProjectStore.write_json(root / "manifests" / "alpha.json", {"run": 1})
    (root / "figures" / "zeta.png").write_bytes(b"zeta")
    (root / "figures" / "alpha.svg").write_text("<svg/>", encoding="utf-8")

    store.save(project)
    loaded = store.load()

    assert loaded.manifest["current_state"]["matrix"] == "data/matrix.json"
    assert loaded.manifest["current_state"]["results"] == [
        "results/gui_alpha.json",
        "results/gui_zeta.json",
    ]
    assert loaded.manifest["current_state"]["figures"] == ["figures/alpha.svg", "figures/zeta.png"]
    assert loaded.manifest["current_state"]["manifests"] == ["manifests/alpha.json", "manifests/zeta.json"]


def test_summary_reports_shape_labels_and_history_count(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())
    project.manifest["history"].append({"revision": 1})
    store.save(project)

    assert store.summary() == {
        "name": "demo",
        "revision": 1,
        "shape": [2, 2],
        "row_labels": ["a", "b"],
        "col_labels": ["x", "y"],
        "runs": 1,
    }


def test_load_accepts_explicit_root(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=make_matrix())

    loaded = ProjectStore(tmp_path / "unused").load(root)

    assert loaded.root == root.resolve()
    assert loaded.matrix.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_create_rejects_non_empty_directory(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).create(name="demo", matrix=make_matrix())
    assert caught.value.code == "project_exists"
    assert (root / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_hash_excludes_all_runtime_artifacts(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=make_matrix())
    before = store.hash()

    (root / "snapshots" / "state.json").write_text("{}", encoding="utf-8")
    (root / "patches" / "change.patch").write_text("patch", encoding="utf-8")
    (root / "agent-bridge.json").write_text("{}", encoding="utf-8")
    (root / ".paleoast" / "cache.bin").write_bytes(b"cache")
    AuditLog(root).record("project_inspect", "agent", "succeeded", {"path": "data/matrix.json"})

    assert store.hash() == before
    assert (root / "audit.jsonl").exists()


def test_hash_changes_when_matrix_changes(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())
    before = store.hash()
    project.matrix.raw_data[0, 0] = 99.0

    store.save(project)

    assert store.hash() != before
    assert store.load().matrix.data.tolist() == [[99.0, 2.0], [3.0, 4.0]]


def test_load_rejects_matrix_path_escape(tmp_path):
    root = tmp_path / "demo"
    ProjectStore(root).create(name="demo", matrix=make_matrix())
    path = root / "project.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["current_state"]["matrix"] = "../outside.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AgentError) as caught:
        ProjectStore(root).load()
    assert caught.value.code == "path_escape"


def test_failed_save_does_not_modify_on_disk_manifest(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())
    manifest_path = root / "project.json"
    before = manifest_path.read_bytes()
    project.manifest["current_state"]["matrix"] = "../outside.json"

    with pytest.raises(AgentError) as caught:
        store.save(project)

    assert caught.value.code == "path_escape"
    assert manifest_path.read_bytes() == before
    assert store.load().matrix.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_failed_create_validation_leaves_project_retryable(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    invalid_matrix = make_matrix()
    invalid_matrix.raw_data[0, 0] = float("inf")

    with pytest.raises(AgentError) as caught:
        store.create(name="demo", matrix=invalid_matrix)

    assert caught.value.code == "non_finite_value"
    assert not root.exists()
    project = store.create(name="demo", matrix=make_matrix())
    assert project.manifest["format"] == "paleoast_project_v1"


def test_failed_create_write_cleans_up_and_allows_retry(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    original_write_json = ProjectStore.write_json

    def fail_recipe_write(path, payload):
        if path.name == "recipe.json":
            raise OSError("simulated write failure")
        return original_write_json(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(ProjectStore, "write_json", staticmethod(fail_recipe_write))
        with pytest.raises(OSError, match="simulated write failure"):
            store.create(name="demo", matrix=make_matrix())

    project = store.create(name="demo", matrix=make_matrix())
    assert project.manifest["format"] == "paleoast_project_v1"
    assert store.load().matrix.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_initial_result_filename_collisions_are_rejected(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)

    with pytest.raises(AgentError) as caught:
        store.create(
            name="demo",
            matrix=make_matrix(),
            initial_results={"a/b": {"value": 1}, "a?b": {"value": 2}},
        )

    assert caught.value.code == "result_name_collision"
    assert not root.exists()


def test_failed_matrix_replace_restores_manifest_and_matrix(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    store = ProjectStore(root)
    project = store.create(name="demo", matrix=make_matrix())
    manifest_path = root / "project.json"
    matrix_path = root / "data" / "matrix.json"
    manifest_before = manifest_path.read_bytes()
    matrix_before = matrix_path.read_bytes()
    project.matrix.raw_data[0, 0] = 99.0
    original_replace = os.replace

    def fail_matrix_replace(source, destination):
        if str(destination) == str(matrix_path):
            raise OSError("simulated matrix replace failure")
        return original_replace(source, destination)

    monkeypatch.setattr("paleoast_agent.paths.os.replace", fail_matrix_replace)
    with pytest.raises(OSError, match="simulated matrix replace failure"):
        store.save(project)

    assert manifest_path.read_bytes() == manifest_before
    assert matrix_path.read_bytes() == matrix_before
    assert store.load().matrix.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_failed_create_removes_root_temp_for_existing_empty_root(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    store = ProjectStore(root)
    original_write_json = ProjectStore.write_json

    def fail_matrix_write(path, payload):
        if path.name == "matrix.json":
            (root / "project.json.tmp").write_text("partial", encoding="utf-8")
            raise OSError("simulated matrix write failure")
        return original_write_json(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(ProjectStore, "write_json", staticmethod(fail_matrix_write))
        with pytest.raises(OSError, match="simulated matrix write failure"):
            store.create(name="demo", matrix=make_matrix())

    assert list(root.iterdir()) == []
    project = store.create(name="demo", matrix=make_matrix())
    assert project.manifest["format"] == "paleoast_project_v1"


@pytest.mark.skipif(os.name != "nt", reason="Windows filenames are case-insensitive")
def test_initial_result_filename_collisions_are_case_insensitive(tmp_path):
    root = tmp_path / "demo"
    store = ProjectStore(root)

    with pytest.raises(AgentError) as caught:
        store.create(
            name="demo",
            matrix=make_matrix(),
            initial_results={"A": {"value": 1}, "a": {"value": 2}},
        )

    assert caught.value.code == "result_name_collision"
    assert not root.exists()


def test_failed_create_leaves_the_directory_retryable(tmp_path):
    """A rejected create must not block the next attempt.

    The audit write is best-effort and wraps the create call, so a failure used
    to leave ``audit.jsonl`` behind. "Directory is not empty" then reported
    ``project_exists`` for a directory that held no project at all, and the only
    way out was to delete it by hand.
    """

    root = tmp_path / "retry"
    root.mkdir()
    (root / "audit.jsonl").write_text('{"status": "failed"}\n', encoding="utf-8")

    project = ProjectStore(root).create(name="retry", matrix=make_matrix())

    assert project.matrix.shape == (2, 2)
    assert (root / "project.json").exists()
    # A real project still blocks a second create.
    with pytest.raises(AgentError) as caught:
        ProjectStore(root).create(name="again", matrix=make_matrix())
    assert caught.value.code == "project_exists"


def test_load_results_does_not_need_the_matrix(tmp_path):
    """Restoring results must not decode the matrix it never uses."""

    root = tmp_path / "results-only"
    ProjectStore(root).create(name="results-only", matrix=make_matrix())
    store = ProjectStore(root)
    store.write_json_at(
        "results/gui_cache.json", {"format": "paleoast_gui_result_v1", "cache_key": "k", "value": {"n": 1}}
    )
    # Make the matrix unreadable: a manifest-only restore must still work.
    (root / "data" / "matrix.json").write_text("not json", encoding="utf-8")

    assert store.load_results() == {"k": {"n": 1}}


def test_iter_results_matches_load_results(tmp_path):
    root = tmp_path / "iter-results"
    store = ProjectStore(root)
    store.create(name="iter-results", matrix=make_matrix())
    store.write_json_at(
        "results/gui_cache.json", {"format": "paleoast_gui_result_v1", "cache_key": "k", "value": {"n": 1}}
    )
    store.write_json_at("results/run_001.json", {"run_id": "run_001", "status": "succeeded"})

    assert store.load_results() == dict(store.iter_results())
    assert [key for key, _ in store.iter_results()] == ["k", "run_001"]


def test_summary_accepts_loaded_project_without_reloading(tmp_path, monkeypatch):
    root = tmp_path / "summary-project"
    store = ProjectStore(root)
    project = store.create(name="summary-project", matrix=make_matrix())
    calls = []
    original = ProjectStore.load

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(ProjectStore, "load", counting)

    summary = store.summary(project)

    assert calls == []
    assert summary["name"] == "summary-project"
