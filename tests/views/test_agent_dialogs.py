from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication

from views.agent_dialogs import AgentPatchPreviewDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _preview(**overrides):
    preview = {
        "patch_id": "agent_001",
        "changes": [{"op": "add", "path": "results/run_001.json", "sha256": "a" * 64}],
        "runs": [{"analysis": "pca", "status": "succeeded", "summary": "PCA complete", "warnings": ["check labels"]}],
        "figures": [],
        "warnings": ["check labels"],
    }
    preview.update(overrides)
    return preview


def _write_png(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixmap = QPixmap(2, 2)
    pixmap.fill(Qt.GlobalColor.red)
    assert pixmap.save(str(path), "PNG")


def test_preview_dialog_lists_changes_and_apply_button(qapp):
    dialog = AgentPatchPreviewDialog(_preview())

    assert dialog._apply_button.isEnabled()
    assert dialog.tree.topLevelItemCount() == 1
    assert dialog.tree.topLevelItem(0).text(0) == "add"
    assert dialog.tree.topLevelItem(0).text(1) == "results/run_001.json"
    assert "PCA complete" in dialog._summary.toPlainText()
    assert "check labels" in dialog._warning_text.toPlainText()


def test_preview_dialog_loads_thumbnail_from_working_snapshot(qapp, tmp_path):
    project_root = tmp_path / "project"
    figure = project_root / "snapshots" / "work_001" / "figures" / "pca.png"
    _write_png(figure)

    dialog = AgentPatchPreviewDialog(
        _preview(
            project_root=str(project_root),
            working_snapshot_id="work_001",
            figures=["figures/pca.png"],
        )
    )

    pixmap = dialog._thumbnail.pixmap()
    assert pixmap is not None
    assert not pixmap.isNull()


def test_preview_dialog_rejects_thumbnail_outside_working_snapshot(qapp, tmp_path):
    project_root = tmp_path / "project"
    working_root = project_root / "snapshots" / "work_001"
    working_root.mkdir(parents=True)
    outside = project_root / "snapshots" / "outside.png"
    _write_png(outside)

    dialog = AgentPatchPreviewDialog(
        _preview(
            project_root=str(project_root),
            working_snapshot_id="work_001",
            figures=["../outside.png"],
        )
    )

    pixmap = dialog._thumbnail.pixmap()
    assert pixmap is None or pixmap.isNull()
