from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.artifacts import reproducibility_payload
from paleoast_agent.errors import AgentError
from paleoast_agent.patches import PatchService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def test_full_agent_project_flow(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    store = ProjectStore(root)
    store.create(name="demo", matrix=DataMatrix([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], col_labels=["x", "y"]))
    snapshots = SnapshotService(store)
    snapshots.create("before_agent_001")
    work = snapshots.create_working_copy("before_agent_001", "agent_001")

    first = AnalysisService().run(work, "pca", {"n_components": 2}, seed=20261207)
    assert first.status == "succeeded"
    first_manifest = json.loads((work / "manifests" / f"{first.run_id}.json").read_text(encoding="utf-8"))
    artifact_paths = {item["path"] for item in first_manifest["artifacts"]}
    assert artifact_paths == {
        f"results/{first.run_id}.json",
        f"figures/{first.run_id}_pca_scores.png",
        f"figures/{first.run_id}_pca_scores.svg",
        f"figures/{first.run_id}_pca_scree.png",
        f"figures/{first.run_id}_pca_scree.svg",
    }
    assert all((work / relative).is_file() and (work / relative).stat().st_size > 0 for relative in artifact_paths)

    patch = PatchService.create(root, "before_agent_001", "agent_001", "agent_001")
    preview = PatchService.preview(root, "agent_001")

    assert preview["runs"][0]["run_id"] == first.run_id
    assert preview["runs"][0]["analysis"] == "pca"
    assert preview["runs"][0]["status"] == "succeeded"
    assert {Path(item["path"]).suffix for item in patch["changes"] if item["path"].startswith("figures/")} == {
        ".png",
        ".svg",
    }

    with pytest.raises(AgentError) as caught:
        PatchService.apply(root, "agent_001", "")
    assert caught.value.code == "approval_required"

    approval_id = "approval_e2e"
    applied = PatchService.apply(root, "agent_001", approval_id)
    assert applied["status"] == "applied"
    assert (root / "results" / f"{first.run_id}.json").exists()
    assert (root / "figures" / f"{first.run_id}_pca_scores.png").exists()

    reloaded = ProjectStore(root).load()
    assert reloaded.manifest["revision"] == 3
    assert reloaded.manifest["history"][-1] == {
        "patch_id": "agent_001",
        "approval_id": approval_id,
        "status": "applied",
    }
    assert f"results/{first.run_id}.json" in reloaded.manifest["current_state"]["results"]
    assert f"manifests/{first.run_id}.json" in reloaded.manifest["current_state"]["manifests"]
    assert ProjectStore(root).load_results()[first.run_id]["status"] == "succeeded"
    audit_entries = [json.loads(line) for line in (root / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    approval_entry = next(entry for entry in audit_entries if entry["tool"] == "patch_apply")
    assert approval_entry["approval_id"] == approval_id
    assert approval_entry["status"] == "succeeded"

    rerun_root = snapshots.create_working_copy("before_agent_001", "agent_002")
    second = AnalysisService().run(rerun_root, "pca", {"n_components": 2}, seed=20261207)
    second_manifest = json.loads((rerun_root / "manifests" / f"{second.run_id}.json").read_text(encoding="utf-8"))
    assert reproducibility_payload(first, first_manifest) == reproducibility_payload(second, second_manifest)
