"""Regression tests for the 2026-12-07 frontend display audit.

Each test exercises a real Qt widget or rendered figure.  They pin the
user-visible defects found by operating PaleoAST at narrow window sizes and
in both themes, rather than checking implementation details alone.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

pytest.importorskip("PyQt6", reason="UI tests require PyQt6")

from PyQt6.QtCore import QEvent, QPoint, QSettings, Qt
from PyQt6.QtGui import QColor, QHelpEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QToolTip,
    QTreeWidgetItem,
    QWidget,
)

from config.design_system import ColorPalette, ColorPaletteDark, get_palette, get_stylesheet
from config.i18n import _
from models.data_matrix import DataMatrix
from models.state_manager import get_state_manager


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(["paleoast-display-regressions"])
    yield app


@pytest.fixture
def isolated_settings(tmp_path):
    previous_format = QSettings.defaultFormat()
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    try:
        yield
    finally:
        QSettings.setDefaultFormat(previous_format)


def _close(widget, qapp) -> None:
    get_state_manager().mark_saved()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def _show(widget, qapp, width: int, height: int) -> None:
    widget.resize(width, height)
    widget.show()
    qapp.processEvents()


def _select(dialog, name: str) -> None:
    for index in range(dialog._list.count()):
        if dialog._list.item(index).data(Qt.ItemDataRole.UserRole) == name:
            dialog._list.setCurrentRow(index)
            return
    raise AssertionError(f"{name} is not in the analysis list")


def _style_color(stylesheet: str) -> str:
    import re

    match = re.search(r"color:\s*(#[0-9A-Fa-f]{6})", stylesheet)
    assert match, f"no colour in stylesheet: {stylesheet!r}"
    return match.group(1)


def _srgb(channel: int) -> float:
    value = channel / 255.0
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _luminance(color: str) -> float:
    value = color.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return 0.2126 * _srgb(red) + 0.7152 * _srgb(green) + 0.0722 * _srgb(blue)


def _contrast(foreground: str, background: str) -> float:
    first, second = _luminance(foreground), _luminance(background)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


def _leaf_items(item: QTreeWidgetItem):
    if item.childCount() == 0:
        yield item
    for index in range(item.childCount()):
        yield from _leaf_items(item.child(index))


# ---------------------------------------------------------------------------
# Dialogs must fit the screen and keep their primary actions reachable.
# ---------------------------------------------------------------------------


def test_long_analysis_form_scrolls_and_keeps_run_visible(qapp):
    from views.analysis_runner import AnalysisRunnerDialog

    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(40.0).reshape(-1, 2))
    try:
        _select(dialog, "coco_adaptive")
        _show(dialog, qapp, 1000, 700)
        run_button = next(button for button in dialog.findChildren(QPushButton) if button.text() == _("Run"))
        assert dialog.height() <= qapp.primaryScreen().availableGeometry().height() - 40
        assert run_button.mapTo(dialog, QPoint(0, run_button.height())).y() <= dialog.height()
        scroll = next((area for area in dialog.findChildren(QScrollArea) if area.isAncestorOf(dialog._form_box)), None)
        assert scroll is not None, "the parameter form is not inside a scroll area"
        assert scroll.verticalScrollBar().maximum() > 0
    finally:
        _close(dialog, qapp)


def test_switching_analysis_removes_previous_form_widgets(qapp):
    from views.analysis_runner import AnalysisRunnerDialog

    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(40.0).reshape(-1, 2))
    try:
        previous_labels = list(dialog._form_box.findChildren(QLabel))
        assert previous_labels
        _select(dialog, "coco_adaptive")
        _show(dialog, qapp, 1000, 700)
        qapp.processEvents()
        assert not any(label.isVisible() for label in previous_labels)
        current_labels = {label.text() for label in dialog._form_box.findChildren(QLabel) if label.isVisible()}
        assert "n_period" in current_labels
        assert "target_period" in current_labels
    finally:
        _close(dialog, qapp)


def test_preferences_scrolls_but_buttons_stay_visible(qapp):
    from views.ui_permutation_dialogs import PreferencesDialog

    dialog = PreferencesDialog()
    try:
        _show(dialog, qapp, 520, 640)
        assert dialog.height() <= qapp.primaryScreen().availableGeometry().height() - 40
        boxes = dialog.findChildren(QDialogButtonBox)
        assert boxes
        for box in boxes:
            for button in box.buttons():
                assert button.mapTo(dialog, QPoint(0, button.height())).y() <= dialog.height()
        scroll = next(
            (area for area in dialog.findChildren(QScrollArea) if area.isAncestorOf(dialog._r_timeout_spin)), None
        )
        assert scroll is not None, "Preferences has no scrollable settings area"
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.ensureWidgetVisible(dialog._r_timeout_spin)
        qapp.processEvents()
        top_left = dialog._r_timeout_spin.mapTo(scroll.viewport(), QPoint(0, 0))
        assert scroll.viewport().rect().intersects(dialog._r_timeout_spin.rect().translated(top_left))
    finally:
        _close(dialog, qapp)


def test_phyloanova_group_input_is_not_crushed(qapp):
    from views.ui_pcm_dialogs import PhyloANOVADialog

    dialog = PhyloANOVADialog()
    try:
        _show(dialog, qapp, 760, 680)
        assert dialog.height() <= qapp.primaryScreen().availableGeometry().height() - 40
        assert dialog._group_input.height() >= 60
        scroll = next(
            (area for area in dialog.findChildren(QScrollArea) if area.isAncestorOf(dialog._group_input)), None
        )
        assert scroll is not None, "PCM inputs are not inside a scroll area"
    finally:
        _close(dialog, qapp)


# ---------------------------------------------------------------------------
# Keyboard and theme accessibility.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space])
def test_navigation_tree_activates_leaf_with_keyboard(qapp, key):
    from views.ui_navigation import NavigationTree

    tree = NavigationTree()
    try:
        leaf = next(
            item
            for index in range(tree._tree.topLevelItemCount())
            for item in _leaf_items(tree._tree.topLevelItem(index))
        )
        _show(tree, qapp, 360, 240)
        tree._tree.setCurrentItem(leaf)
        tree._tree.setFocus()
        qapp.processEvents()
        activated = []
        tree.itemClicked.connect(activated.append)
        QTest.keyClick(tree._tree, key)
        assert activated == [leaf._nav_item]
    finally:
        _close(tree, qapp)


def test_ribbon_combo_boxes_are_keyboard_focusable(qapp):
    from views.ui_main_window import RibbonGroup

    group = RibbonGroup("Test")
    try:
        combo = group.addComboBox(["One", "Two"])
        assert combo.focusPolicy() != Qt.FocusPolicy.NoFocus
        _show(group, qapp, 300, 80)
        combo.setFocus()
        qapp.processEvents()
        assert combo.hasFocus()
    finally:
        _close(group, qapp)


def test_ribbon_combo_boxes_follow_dark_theme(qapp):
    from views.ui_main_window import RibbonGroup

    group = RibbonGroup("Test")
    try:
        combo = group.addComboBox(["One", "Two"])
        group.setDarkTheme(True)
        assert ColorPaletteDark.bg_secondary in combo.styleSheet()
        assert ColorPalette.bg_secondary not in combo.styleSheet()
    finally:
        _close(group, qapp)


@pytest.mark.parametrize("dark", [False, True])
def test_permutation_warning_text_meets_contrast(qapp, dark):
    from views.ui_permutation_dialogs import PermutationTestDialog

    dialog = PermutationTestDialog(title="Test", default_method_label="ANOSIM")
    try:
        dialog._n_perm_spin.setValue(9999)
        dialog.setDarkTheme(dark)
        palette = get_palette(dark)
        colour = _style_color(dialog._slow_warning_label.styleSheet())
        assert _contrast(colour, palette.bg_primary) >= 4.5
    finally:
        _close(dialog, qapp)


@pytest.mark.parametrize("dark", [False, True])
def test_r_status_text_meets_contrast(qapp, dark):
    from views.ui_permutation_dialogs import PreferencesDialog

    dialog = PreferencesDialog()
    try:
        dialog.setDarkTheme(dark)
        palette = get_palette(dark)
        colour = _style_color(dialog._r_detected.styleSheet())
        assert _contrast(colour, palette.bg_primary) >= 4.5
    finally:
        _close(dialog, qapp)


# ---------------------------------------------------------------------------
# Narrow-window layout.
# ---------------------------------------------------------------------------


def test_narrow_ribbon_can_scroll_every_home_action_into_view(qapp, isolated_settings):
    from views.ui_main_window import MainWindow

    get_state_manager().clear()
    window = MainWindow()
    try:
        _show(window, qapp, 1024, 700)
        scroll = next(
            (area for area in window._ribbon.findChildren(QScrollArea) if area.isAncestorOf(window._btn_preferences)),
            None,
        )
        assert scroll is not None, "the ribbon clips wide tabs instead of scrolling them"
        assert scroll.horizontalScrollBar().maximum() > 0
        scroll.ensureWidgetVisible(window._btn_preferences)
        qapp.processEvents()
        top_left = window._btn_preferences.mapTo(scroll.viewport(), QPoint(0, 0))
        button_rect = window._btn_preferences.rect().translated(top_left)
        assert scroll.viewport().rect().contains(button_rect)
    finally:
        _close(window, qapp)


def test_export_presets_fit_a_narrow_dialog(qapp, tmp_path):
    from views.ui_plot_export_dialog import PlotExportDialog

    dialog = PlotExportDialog(tmp_path / "plot.png")
    try:
        _show(dialog, qapp, 660, 620)
        for button in dialog._preset_buttons.values():
            assert button.width() >= button.sizeHint().width() - 2
            assert button.mapTo(dialog._presets_group, QPoint(0, button.height())).y() <= dialog._presets_group.height()
    finally:
        _close(dialog, qapp)


# ---------------------------------------------------------------------------
# Stateful controls must reflect the user's actual choice.
# ---------------------------------------------------------------------------


def test_transparent_background_choice_reaches_export_options(qapp, tmp_path):
    from views.ui_plot_export_dialog import PlotExportDialog

    dialog = PlotExportDialog(tmp_path / "plot.png")
    try:
        dialog._bg_combo.setCurrentText(dialog._bg_label("transparent"))
        qapp.processEvents()
        options = dialog.get_options()
        assert options.transparent is True
        assert options.background == "transparent"
    finally:
        _close(dialog, qapp)


def test_unchecking_transparent_restores_white_background_choice(qapp, tmp_path):
    from views.ui_plot_export_dialog import PlotExportDialog

    dialog = PlotExportDialog(tmp_path / "plot.png")
    try:
        dialog._bg_combo.setCurrentText(dialog._bg_label("transparent"))
        assert dialog._transparent_checkbox.isChecked()
        dialog._transparent_checkbox.setChecked(False)
        qapp.processEvents()
        assert dialog._bg_combo.currentText() == dialog._bg_label("white")
        options = dialog.get_options()
        assert options.transparent is False
        assert options.background == "white"
    finally:
        _close(dialog, qapp)


def test_import_enter_activates_import_not_browse(qapp, monkeypatch):
    from views.ui_dialogs import ImportDialog

    calls = []
    monkeypatch.setattr(ImportDialog, "_browse_file", lambda self: calls.append("browse"))
    monkeypatch.setattr(ImportDialog, "_import_data", lambda self: calls.append("import"))
    dialog = ImportDialog()
    try:
        _show(dialog, qapp, 600, 500)
        QTest.keyClick(dialog._file_path_edit, Qt.Key.Key_Return)
        assert calls == ["import"]
    finally:
        _close(dialog, qapp)


def test_rscript_status_refreshes_when_path_changes(qapp, monkeypatch):
    import visualization.r_render as r_render
    from views.ui_permutation_dialogs import PreferencesDialog

    monkeypatch.setattr(r_render, "find_rscript", lambda path="": "Rscript.exe" if path == "valid" else None)
    dialog = PreferencesDialog(current={"r_rscript": "valid"})
    try:
        assert "Rscript.exe" in dialog._r_detected.text()
        dialog._r_rscript_edit.setText("invalid")
        qapp.processEvents()
        assert dialog._r_detected.text() == _("Rscript not found. Install R, or set its path above.")
    finally:
        _close(dialog, qapp)


def test_ribbon_save_is_disabled_until_data_exists(qapp, isolated_settings):
    from views.ui_main_window import MainWindow

    state = get_state_manager()
    state.clear()
    window = MainWindow()
    try:
        assert window._btn_save.isEnabled() is False
        state.set_data_matrix(DataMatrix(np.array([[1.0], [2.0]]), row_labels=["a", "b"], col_labels=["x"]))
        window._update_ui_state()
        assert window._btn_save.isEnabled() is True
    finally:
        _close(window, qapp)


# ---------------------------------------------------------------------------
# Dense information must remain inspectable.
# ---------------------------------------------------------------------------


def test_run_queue_wraps_long_errors_and_exposes_full_tooltip(qapp, tmp_path):
    from presets.manager import PresetManager
    from presets.runner import ERROR, OK, RunQueue, RunQueueItem
    from views.ui_runlist_panel import RunListPanel

    error = "analysis failed: " + "very long diagnostic detail " * 12
    queue = RunQueue(executor=lambda item, finish: finish(OK, None))
    item = RunQueueItem(analysis_id="pca", params={})
    item.status = ERROR
    item.error = error
    queue.add(item)
    panel = RunListPanel(queue, PresetManager(str(tmp_path)))
    try:
        panel.refresh()
        _show(panel, qapp, 520, 280)
        status_item = panel._table.item(0, 3)
        assert status_item.toolTip() == f"{_('Error')}: {error}"
        assert panel._table.wordWrap() is True
        assert panel._table.columnWidth(3) <= panel._table.viewport().width() * 0.5
        assert panel._table.rowHeight(0) >= 40
    finally:
        _close(panel, qapp)


def test_pca_label_boxes_do_not_overlap_after_render(qapp):
    from views.ui_plot_canvas import InteractivePlotCanvas

    canvas = InteractivePlotCanvas()
    result = SimpleNamespace(
        scores=np.array([[0.0, 0.0], [0.01, 0.0]]),
        explained_variance=np.array([100.0, 0.0]),
    )
    labels = ["A very long sample label one", "A very long sample label two"]
    try:
        _show(canvas, qapp, 500, 400)
        canvas.plot_pca_scores(result, labels=labels, show_ellipses=False)
        canvas._canvas.draw()
        boxes = [text.get_window_extent(canvas._canvas.get_renderer()) for text in canvas._ax.texts]
        assert len(boxes) == 2
        assert not boxes[0].overlaps(boxes[1])
    finally:
        _close(canvas, qapp)


def test_pca_labels_stay_inside_axes_after_render(qapp):
    from views.ui_plot_canvas import InteractivePlotCanvas

    canvas = InteractivePlotCanvas()
    result = SimpleNamespace(
        scores=np.array([[0.0, 0.0], [0.01, 0.0]]),
        explained_variance=np.array([100.0, 0.0]),
    )
    labels = ["A very long sample label one", "A very long sample label two"]
    try:
        _show(canvas, qapp, 500, 400)
        canvas.plot_pca_scores(result, labels=labels, show_ellipses=False)
        canvas._canvas.draw()
        renderer = canvas._canvas.get_renderer()
        axes_box = canvas._ax.get_window_extent(renderer)
        boxes = [text.get_window_extent(renderer) for text in canvas._ax.texts]
        assert len(boxes) == 2
        for box in boxes:
            assert box.x0 >= axes_box.x0 - 1
            assert box.x1 <= axes_box.x1 + 1
            assert box.y0 >= axes_box.y0 - 1
            assert box.y1 <= axes_box.y1 + 1
    finally:
        _close(canvas, qapp)


def test_navigation_double_click_activates_leaf_once(qapp):
    from views.ui_navigation import NavigationTree

    tree = NavigationTree()
    try:
        leaf = next(
            item
            for index in range(tree._tree.topLevelItemCount())
            for item in _leaf_items(tree._tree.topLevelItem(index))
        )
        activated = []
        tree.itemClicked.connect(activated.append)
        tree._tree.itemClicked.emit(leaf, 0)
        tree._tree.itemDoubleClicked.emit(leaf, 0)
        tree._tree.itemActivated.emit(leaf, 0)
        assert activated == [leaf._nav_item]
    finally:
        _close(tree, qapp)


def test_ribbon_tab_switch_resets_horizontal_scroll(qapp, isolated_settings):
    from views.ui_main_window import MainWindow

    get_state_manager().clear()
    window = MainWindow()
    try:
        _show(window, qapp, 1024, 700)
        scroll = next(
            area for area in window._ribbon.findChildren(QScrollArea) if area.isAncestorOf(window._btn_preferences)
        )
        scroll.horizontalScrollBar().setValue(scroll.horizontalScrollBar().maximum())
        analysis_index = next(index for index, tab in enumerate(window._ribbon._tabs) if tab.title() == "Analysis")
        window._ribbon._on_tab_clicked(analysis_index)
        qapp.processEvents()
        assert scroll.horizontalScrollBar().value() == 0
        top_left = window._btn_pca.mapTo(scroll.viewport(), QPoint(0, 0))
        assert window._btn_pca.rect().translated(top_left).left() >= 0
    finally:
        _close(window, qapp)


def test_analysis_switch_resets_parameter_scroll(qapp):
    from views.analysis_runner import AnalysisRunnerDialog

    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(40.0).reshape(-1, 2))
    try:
        _select(dialog, "coco_adaptive")
        _show(dialog, qapp, 1000, 700)
        scroll = next(area for area in dialog.findChildren(QScrollArea) if area.isAncestorOf(dialog._form_box))
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        assert scroll.verticalScrollBar().value() > 0
        _select(dialog, "coco_crossfit")
        qapp.processEvents()
        assert scroll.verticalScrollBar().value() == 0
        first_widget = dialog._specs[0].widget
        top_left = first_widget.mapTo(scroll.viewport(), QPoint(0, 0))
        assert top_left.y() >= 0
    finally:
        _close(dialog, qapp)


def test_dark_ribbon_combo_selection_uses_on_primary_text(qapp):
    from views.ui_main_window import RibbonGroup

    group = RibbonGroup("Test")
    try:
        combo = group.addComboBox(["One", "Two"])
        group.setDarkTheme(True)
        assert f"selection-color: {ColorPaletteDark.on_primary};" in combo.styleSheet()
    finally:
        _close(group, qapp)


@pytest.mark.parametrize("export_format", ["pdf", "jpg"])
def test_unsupported_transparent_choice_is_blocked(qapp, tmp_path, export_format):
    from views.ui_plot_export_dialog import PlotExportDialog

    dialog = PlotExportDialog(tmp_path / "plot.png")
    try:
        index = next(
            index
            for index in range(dialog._format_combo.count())
            if dialog._format_combo.itemData(index) == export_format
        )
        dialog._format_combo.setCurrentIndex(index)
        dialog._bg_combo.setCurrentText(dialog._bg_label("transparent"))
        qapp.processEvents()
        assert dialog._bg_combo.currentText() == dialog._bg_label("white")
        assert dialog._transparent_checkbox.isChecked() is False
        options = dialog.get_options()
        assert options.transparent is False
        assert options.background == "white"
    finally:
        _close(dialog, qapp)


def test_retranslate_preserves_disabled_transparent_choice(qapp, tmp_path):
    from views.ui_plot_export_dialog import PlotExportDialog

    dialog = PlotExportDialog(tmp_path / "plot.pdf")
    try:
        index = next(
            index for index in range(dialog._format_combo.count()) if dialog._format_combo.itemData(index) == "pdf"
        )
        dialog._format_combo.setCurrentIndex(index)
        dialog.retranslate()
        transparent_index = dialog._bg_combo.findText(dialog._bg_label("transparent"))
        assert dialog._bg_combo.model().item(transparent_index).isEnabled() is False
    finally:
        _close(dialog, qapp)


def test_pca_labels_remain_visible_after_deep_zoom(qapp):
    from views.ui_plot_canvas import InteractivePlotCanvas

    canvas = InteractivePlotCanvas()
    result = SimpleNamespace(
        scores=np.array([[0.0, 0.0], [1.0, 1.0]]),
        explained_variance=np.array([100.0, 0.0]),
    )
    try:
        _show(canvas, qapp, 500, 400)
        canvas.plot_pca_scores(result, labels=["left label", "right label"], show_ellipses=False)
        canvas._ax.set_xlim(-0.034375, 0.034375)
        canvas._ax.set_ylim(-0.034375, 0.034375)
        canvas._canvas.draw()
        renderer = canvas._canvas.get_renderer()
        axes_box = canvas._ax.get_window_extent(renderer)
        first_box = canvas._ax.texts[0].get_window_extent(renderer)
        assert first_box.x0 >= axes_box.x0 - 1
        assert first_box.x1 <= axes_box.x1 + 1
        assert first_box.y0 >= axes_box.y0 - 1
        assert first_box.y1 <= axes_box.y1 + 1
    finally:
        _close(canvas, qapp)


def test_wide_spreadsheet_tooltip_names_only_the_hovered_column(qapp):
    from views.ui_spreadsheet import ScientificSpreadsheet

    long_name = "A very long measurement column name that cannot fit in the default header width"
    labels = [f"column_{index}" for index in range(101)]
    labels[-1] = long_name
    sheet = ScientificSpreadsheet()
    try:
        sheet.load_data(np.zeros((2, 101)), row_labels=["r1", "r2"], col_labels=labels)
        _show(sheet, qapp, 900, 400)
        header = sheet._table.horizontalHeader()
        scroll_bar = sheet._table.horizontalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())
        qapp.processEvents()
        position = QPoint(header.sectionViewportPosition(100) + header.sectionSize(100) // 2, header.height() // 2)
        event = QHelpEvent(QEvent.Type.ToolTip, position, header.viewport().mapToGlobal(position))
        QApplication.sendEvent(header.viewport(), event)
        assert QToolTip.text() == long_name
    finally:
        QToolTip.hideText()
        _close(sheet, qapp)


@pytest.mark.parametrize("dark", [False, True])
def test_checked_checkbox_paints_a_visible_check_mark(qapp, dark):
    palette = get_palette(dark)
    host = QWidget()
    host.setStyleSheet(get_stylesheet(dark))
    checkbox = QCheckBox("check", host)
    checkbox.setChecked(True)
    try:
        _show(host, qapp, 160, 60)
        option = QStyleOptionButton()
        checkbox.initStyleOption(option)
        indicator = checkbox.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, checkbox)
        image = checkbox.grab(indicator).toImage()
        checked_colour = QColor(palette.on_primary).name().upper()
        count = sum(
            image.pixelColor(x, y).name().upper() == checked_colour
            for y in range(image.height())
            for x in range(image.width())
        )
        assert count > 0, "the checked state is only a coloured block; no check mark is painted"
    finally:
        _close(host, qapp)
