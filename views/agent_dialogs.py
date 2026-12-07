from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config.i18n import _
from paleoast_agent.errors import AgentError
from paleoast_agent.paths import checked_project_path


class AgentPatchPreviewDialog(QDialog):
    def __init__(self, preview: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("Agent Patch Preview"))
        self.resize(760, 620)
        self.preview = preview

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(_("Patch: {0}").format(preview.get("patch_id", ""))))

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([_("Operation"), _("Path"), _("SHA-256")])
        for change in preview.get("changes", []):
            self.tree.addTopLevelItem(
                QTreeWidgetItem(
                    [
                        str(change.get("op", "")),
                        str(change.get("path", "")),
                        str(change.get("sha256", "")),
                    ]
                )
            )
        layout.addWidget(self.tree)

        self._summary = QTextEdit()
        self._summary.setReadOnly(True)
        self._summary.setPlainText("\n".join(str(run.get("summary") or "") for run in preview.get("runs", [])))
        layout.addWidget(self._summary)

        self._thumbnail = QLabel()
        self._thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumbnail.setMinimumHeight(180)
        self._load_thumbnail()
        layout.addWidget(self._thumbnail)

        layout.addWidget(QLabel(_("Warnings")))
        self._warning_text = QTextEdit()
        self._warning_text.setReadOnly(True)
        self._warning_text.setPlainText("\n".join(str(item) for item in preview.get("warnings", [])))
        layout.addWidget(self._warning_text)

        self._apply_button = QPushButton(_("Apply Patch"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton(self._apply_button, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load_thumbnail(self) -> None:
        project_root = self.preview.get("project_root")
        working_snapshot_id = self.preview.get("working_snapshot_id")
        if not project_root or not working_snapshot_id:
            return
        try:
            working_root = checked_project_path(
                Path(project_root),
                Path("snapshots") / str(working_snapshot_id),
            )
        except (AgentError, OSError, TypeError, ValueError):
            return

        for figure in self.preview.get("figures", []):
            if not isinstance(figure, str) or not figure.lower().endswith(".png"):
                continue
            try:
                source = checked_project_path(working_root, figure)
            except (AgentError, OSError, TypeError, ValueError):
                continue
            pixmap = QPixmap(str(source))
            if not pixmap.isNull():
                self._thumbnail.setPixmap(
                    pixmap.scaled(
                        680,
                        240,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                break
