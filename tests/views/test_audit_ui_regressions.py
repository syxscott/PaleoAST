"""UI regressions for the 2026-12-06 audit fixes."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

pytest.importorskip("PyQt6", reason="UI tests require PyQt6")

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QApplication

from models.data_matrix import DataMatrix
from models.state_manager import get_state_manager
from plugins.catalog import BUILTIN_ANALYSES, BuiltinAnalysisPlugin
from utils.exceptions import ValidationError
from views.analysis_runner import AnalysisRunnerDialog, ParameterSpec, _build_specs
from views.ui_main_window import _AnalysisSignals, _AnalysisTask
from views.ui_spreadsheet import ScientificSpreadsheet


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(["paleoast-audit-ui-tests"])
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


def _select(dialog, name: str) -> None:
    for index in range(dialog._list.count()):
        if dialog._list.item(index).data(Qt.ItemDataRole.UserRole) == name:
            dialog._list.setCurrentRow(index)
            return
    raise AssertionError(f"{name} is not in the list")


def _close(window, qapp) -> None:
    get_state_manager().mark_saved()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_optional_array_specs_keep_the_signature_default() -> None:
    for analysis_name, slot_name in (
        ("evolution_rate", "time_intervals"),
        ("correlation_confidence_interval", "x"),
        ("correlation_confidence_interval", "y"),
        ("lod_dimension", "values"),
    ):
        entry = next(item for item in BUILTIN_ANALYSES if item.name == analysis_name)
        specs = {spec.name: spec for spec in _build_specs(entry, BuiltinAnalysisPlugin(entry))}
        assert specs[slot_name].default is None


def test_correlation_interval_runs_with_one_column_when_xy_are_optional(qapp) -> None:
    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(10.0).reshape(-1, 1))
    try:
        _select(dialog, "correlation_confidence_interval")
        for spec in dialog._specs:
            if spec.name == "rho":
                spec.widget.setValue(0.5)
            elif spec.name == "n":
                spec.widget.setValue(10)
        dialog._on_run()
        text = dialog._output.toPlainText()
        assert "y is column" not in text
        assert "Traceback" not in text
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_required_integer_defaults_are_valid(qapp) -> None:
    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(20.0).reshape(-1, 1))
    try:
        _select(dialog, "cosine_taper")
        length = next(spec for spec in dialog._specs if spec.name == "length")
        assert length.value() >= 2

        _select(dialog, "fixed_count_summary")
        window = next(spec for spec in dialog._specs if spec.name == "window")
        assert window.value() >= 2

        _select(dialog, "correlation_confidence_interval")
        count = next(spec for spec in dialog._specs if spec.name == "n")
        assert count.value() >= 3
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_required_array_slot_cannot_be_left_unset(qapp) -> None:
    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(40.0).reshape(-1, 2))
    try:
        _select(dialog, "coherence")
        array_specs = [spec for spec in dialog._specs if spec.kind == "array"]
        for spec in array_specs:
            spec.widget.setValue(0)
        array_specs[0].widget.setValue(-1)
        dialog._on_run()
        text = dialog._output.toPlainText()
        assert "this field is required" in text
        assert "Traceback" not in text
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_radiocarbon_form_exposes_reservoir_parameters(qapp) -> None:
    dialog = AnalysisRunnerDialog(data_provider=lambda: np.array([[500.0], [20.0]]))
    try:
        _select(dialog, "radiocarbon_calibration")
        names = {spec.name for spec in dialog._specs}
        assert {"reservoir_age", "delta_r", "delta_r_sigma"} <= names
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_async_runtime_error_reaches_the_error_callback(qapp) -> None:
    signals = _AnalysisSignals(None)
    errors = []
    signals.error_raised.connect(errors.append)

    def work():
        raise RuntimeError("analysis boom")

    _AnalysisTask(work, signals).run()
    assert len(errors) == 1
    assert str(errors[0]) == "analysis boom"


def test_pca_uses_the_labels_from_the_dataset_it_analysed(qapp, isolated_settings, monkeypatch) -> None:
    from views.ui_main_window import MainWindow
    from views.ui_plot_canvas import InteractivePlotCanvas

    captured_labels = {}
    original_plot = InteractivePlotCanvas.plot_pca_scores

    def capture_labels(plot, result, **kwargs):
        captured_labels.update(kwargs)
        return original_plot(plot, result, **kwargs)

    monkeypatch.setattr(InteractivePlotCanvas, "plot_pca_scores", capture_labels)

    state = get_state_manager()
    state.clear()
    old_data = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
    state.set_data_matrix(
        DataMatrix(
            old_data,
            row_labels=["old1", "old2", "old3"],
            col_labels=["x", "y"],
        )
    )
    result = SimpleNamespace(
        scores=np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]]),
        explained_variance=np.array([50.0, 30.0]),
        n_components=2,
        eigenvalues_raw=np.array([5.0, 3.0, 1.0]),
        cumulative_variance=np.array([50.0, 80.0]),
        loadings=None,
    )
    window = MainWindow()
    try:
        seen = {}

        def run_pca(**kwargs):
            seen["data"] = kwargs.get("data")
            return result

        window._statistics_controller = SimpleNamespace(run_pca=run_pca)

        def run_inline(work, on_success, on_error, title, wants_reporter=False):
            state.set_data_matrix(
                DataMatrix(
                    np.array([[1.0], [2.0]]),
                    row_labels=["new1", "new2"],
                    col_labels=["new"],
                )
            )
            computed = work()
            on_success(computed)

        window._run_analysis_async = run_inline
        window._execute_pca(
            {
                "n_components": 2,
                "method": "pearson",
                "min_variance": 0.0,
                "show_loadings": False,
                "show_scores": True,
                "show_scree": False,
                "show_biplot": False,
                "biplot_scale": 1.0,
                "impute_missing": False,
                "parallel": False,
            }
        )
        assert window._workspace.currentWidget().__class__.__name__ == "InteractivePlotCanvas"
        assert captured_labels["labels"] == ["old1", "old2", "old3"]
        np.testing.assert_array_equal(seen["data"], old_data)
    finally:
        _close(window, qapp)


def test_sorting_keeps_state_groups_aligned_with_rows(qapp, isolated_settings) -> None:
    state = get_state_manager()
    state.clear()
    sheet = ScientificSpreadsheet()
    sheet.load_data(
        np.array([[3.0, 10.0], [1.0, 20.0], [2.0, 30.0]]),
        row_labels=["A", "B", "C"],
        col_labels=["x", "y"],
    )
    for index, group in enumerate((0, 1, 2)):
        state.set_row_metadata(index, {"group": group})
    sheet._sort_by_column(0, True)
    assert state.data_matrix.row_labels == ["B", "C", "A"]
    assert state.row_metadata.get_groups() == {0: 1, 1: 2, 2: 0}
    sheet.deleteLater()
    qapp.processEvents()


def test_point_list_parse_errors_use_the_project_error_type() -> None:
    spec = ParameterSpec(name="points", kind="point_list", default=inspect.Parameter.empty)
    spec.point_widget = SimpleNamespace(text=lambda: "bad")
    with pytest.raises(ValidationError):
        spec.value()


def test_point_list_validation_error_is_shown_in_the_dialog(qapp) -> None:
    dialog = AnalysisRunnerDialog(data_provider=lambda: np.arange(40.0).reshape(-1, 2))
    try:
        _select(dialog, "frequency_stabilization")
        point_spec = next(spec for spec in dialog._specs if spec.kind == "point_list")
        point_spec.point_widget.setText("bad")
        dialog._on_run()
        text = dialog._output.toPlainText()
        assert "Could not read" in text
        assert "each point must be written as x,y" in text
    finally:
        dialog.deleteLater()
        qapp.processEvents()
