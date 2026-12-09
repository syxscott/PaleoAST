from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from matplotlib.figure import Figure

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.artifacts import ArtifactService
from paleoast_agent.project import ProjectStore
from paleoast_agent.runs import RunRecord
from paleoast_agent.snapshots import SnapshotService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def working_project(tmp_path: Path) -> Path:
    store = ProjectStore(tmp_path / "demo")
    store.create(name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("base_001")
    return snapshots.create_working_copy("base_001", "agent_001")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_analysis_attaches_pca_artifacts_and_refreshes_project_state(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    record = AnalysisService().run(work, "pca", {"n_components": 2})

    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    figure_paths = {item["path"] for item in manifest["artifacts"] if item["path"].startswith("figures/")}
    assert figure_paths == {
        f"figures/{record.run_id}_pca_scores.png",
        f"figures/{record.run_id}_pca_scores.svg",
        f"figures/{record.run_id}_pca_scree.png",
        f"figures/{record.run_id}_pca_scree.svg",
    }
    assert any(item["path"] == f"results/{record.run_id}.json" for item in manifest["artifacts"])
    project = ProjectStore(work).load()
    assert figure_paths <= set(project.manifest["current_state"]["figures"])
    assert f"manifests/{record.run_id}.json" in project.manifest["current_state"]["manifests"]


def test_pca_artifacts_are_written_and_hashed(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    record = AnalysisService().run(work, "pca", {"n_components": 2})
    project = ProjectStore(work).load()

    artifacts = ArtifactService().save(work, record, record.payload, project.matrix)

    assert {item["format"] for item in artifacts} == {"png", "svg"}
    assert len(artifacts) == 4
    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    manifest_artifacts = {item["path"]: item for item in manifest["artifacts"]}
    updated_project = ProjectStore(work).load()
    for item in artifacts:
        destination = work / item["path"]
        assert destination.is_file()
        assert destination.stat().st_size > 0
        assert item["sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
        assert manifest_artifacts[item["path"]]["sha256"] == item["sha256"]
        assert manifest_artifacts[item["path"]]["format"] == item["format"]
        assert item["path"] in updated_project.manifest["current_state"]["figures"]

    ArtifactService().save(work, record, record.payload, project.matrix)
    reloaded = read_json(work / "manifests" / f"{record.run_id}.json")
    paths = [item["path"] for item in reloaded["artifacts"]]
    assert len(paths) == len(set(paths))


def test_single_component_pca_exports_scores_and_scree(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    record = AnalysisService().run(work, "pca", {"n_components": 1})
    project = ProjectStore(work).load()

    artifacts = ArtifactService().save(work, record, record.payload, project.matrix)

    assert {item["path"] for item in artifacts} == {
        f"figures/{record.run_id}_pca_scores.png",
        f"figures/{record.run_id}_pca_scores.svg",
        f"figures/{record.run_id}_pca_scree.png",
        f"figures/{record.run_id}_pca_scree.svg",
    }
    manifest = read_json(work / "manifests" / f"{record.run_id}.json")
    manifest_artifacts = {item["path"]: item for item in manifest["artifacts"]}
    updated_project = ProjectStore(work).load()
    for item in artifacts:
        destination = work / item["path"]
        assert destination.is_file()
        assert destination.stat().st_size > 0
        assert item["sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
        assert manifest_artifacts[item["path"]]["sha256"] == item["sha256"]
        assert item["path"] in updated_project.manifest["current_state"]["figures"]


def test_non_pca_figure_payload_is_exported(tmp_path: Path) -> None:
    work = working_project(tmp_path)
    record = RunRecord(run_id="generic_001", analysis="custom_plot", status="succeeded", summary="Custom plot")
    ProjectStore.write_json(
        work / "manifests" / f"{record.run_id}.json",
        {"software": {"paleoast": "test", "python": "test"}, "artifacts": []},
    )
    figure = Figure()
    axis = figure.add_subplot(111)
    axis.plot([0.0, 1.0], [0.0, 1.0])

    artifacts = ArtifactService().save(work, record, figure, ProjectStore(work).load().matrix)

    assert {item["path"] for item in artifacts} == {
        "figures/generic_001_custom_plot.png",
        "figures/generic_001_custom_plot.svg",
    }
    assert all((work / item["path"]).stat().st_size > 0 for item in artifacts)


def test_artifacts_import_is_qt_free_in_fresh_process() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import sys

            import paleoast_agent.artifacts

            qt_modules = sorted(
                name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
            )
            assert not qt_modules, qt_modules
            assert "models.state_manager" not in sys.modules
            assert "utils.event_bus" not in sys.modules
        """),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
