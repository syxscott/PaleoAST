"""Regression coverage for the 2026-12-06 frontend/backend audit fixes."""

from __future__ import annotations

import logging
import tracemalloc

import numpy as np
import pytest

from stats.design_tests import DesignTestAnalyzer
from stratigraphy.age_depth_uncertainty import AgeDepthUncertaintyResult, _bootstrap_masks, undatable_age_depth_model
from stratigraphy.radiocarbon import (
    RadiocarbonCalibrationAnalyzer,
    _prepare_curve,
    calibrate_radiocarbon,
    read_calibration_curve,
)
from stratigraphy.recurrence import (
    _distance_matrix,
    _validate_min_line_length,
    _validate_theiler_window,
)
from stratigraphy.sliding_spectral_moments import (
    _even_window_layout,
    _resolve_step_points,
    _resolve_window_points,
    sliding_spectral_moments,
)
from utils.exceptions import ValidationError


def _curve() -> np.ndarray:
    return np.array(
        [
            [100.0, 1000.0, 1.0],
            [200.0, 1100.0, 1.0],
            [300.0, 1200.0, 1.0],
        ]
    )


def test_radiocarbon_nested_list_table_is_not_transposed() -> None:
    curve = _curve()
    from_array = _prepare_curve(curve)
    from_list = _prepare_curve(curve.tolist())
    for left, right in zip(from_array, from_list, strict=True):
        np.testing.assert_array_equal(left, right)


def test_radiocarbon_list_of_arrays_is_still_accepted() -> None:
    curve = _curve()
    expected = _prepare_curve(curve)
    actual = _prepare_curve([curve[:, index] for index in range(3)])
    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(left, right)


def test_sliding_duration_uses_half_up_rounding() -> None:
    times = np.arange(11.0)
    assert _resolve_window_points(times, None, 2.5) == 4
    assert _resolve_step_points(times, None, 2.5) == 3


def test_even_window_layout_uses_half_up_rounding() -> None:
    assert _even_window_layout(10, 3, 0.5) == (5, 3)


def test_n_windows_produces_unique_strictly_increasing_starts() -> None:
    times = np.arange(100.0)
    values = np.sin(2.0 * np.pi * times / 11.0) + 0.01 * times
    result = sliding_spectral_moments(times, values, n_windows=50, overlap=0.5, n_frequencies=32)
    starts = np.asarray(result.window_starts)
    assert starts.size == 50
    assert np.unique(starts).size == 50
    assert bool(np.all(np.diff(starts) > 0.0))


def test_n_windows_accepts_integer_valued_float() -> None:
    times = np.arange(100.0)
    values = np.sin(2.0 * np.pi * times / 11.0) + 0.01 * times
    result = sliding_spectral_moments(times, values, n_windows=50.0, overlap=0.5, n_frequencies=32)
    assert result.window_starts.size == 50


def test_bootpc_near_one_keeps_at_least_one_anchor() -> None:
    masks = _bootstrap_masks(3, 10, np.arange(10), 0.999, np.random.default_rng(0))
    np.testing.assert_array_equal(masks.sum(axis=1), np.full(3, 9))


def test_reversed_input_ages_emit_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="stratigraphy.age_depth_uncertainty"):
        undatable_age_depth_model(
            [0.0, 1.0, 2.0],
            [0.0, 100.0, 50.0],
            [1.0, 1.0, 1.0],
            nsim=20,
            seed=7,
            anchor_mode="none",
        )
    assert any("not strictly increasing" in record.message for record in caplog.records)


def test_extrapolation_mask_marks_extended_depths() -> None:
    result = undatable_age_depth_model(
        [0.0, 50.0, 100.0],
        [0.0, 500.0, 1000.0],
        [10.0, 10.0, 10.0],
        nsim=40,
        seed=7,
    )
    assert result.is_extrapolated.shape == result.depths.shape
    assert bool(result.is_extrapolated[0])
    assert bool(result.is_extrapolated[-1])
    middle = int(np.argmin(np.abs(result.depths - 50.0)))
    assert not bool(result.is_extrapolated[middle])


def test_no_extrapolation_has_no_marked_depths() -> None:
    result = undatable_age_depth_model(
        [0.0, 50.0, 100.0],
        [0.0, 500.0, 1000.0],
        [10.0, 10.0, 10.0],
        nsim=20,
        seed=7,
        anchor_mode="none",
    )
    assert result.is_extrapolated.shape == result.depths.shape
    assert not bool(np.any(result.is_extrapolated))


def test_age_depth_result_keeps_the_previous_constructor_contract() -> None:
    depths = np.array([0.0, 1.0])
    result = AgeDepthUncertaintyResult(
        depths=depths,
        age_depth_percentiles=np.zeros((99, depths.size)),
        median_age_depth=depths.copy(),
        mean_age_depth=depths.copy(),
        sigma1_age_depth=np.zeros((2, depths.size)),
        sigma2_age_depth=np.zeros((2, depths.size)),
        sedimentation_rate_percentiles=np.zeros((99, depths.size)),
        median_sedimentation_rate=np.zeros(depths.size),
        age_samples=np.zeros((depths.size, 1)),
        n_simulations=1,
        n_accepted=1,
    )
    assert result.is_extrapolated.size == 0
    assert "Extrapolated depth points" not in result.summary()


def test_recurrence_validators_raise_project_validation_error() -> None:
    with pytest.raises(ValidationError):
        _validate_theiler_window("bad")
    with pytest.raises(ValidationError):
        _validate_min_line_length(None)


@pytest.mark.parametrize("validator", [_validate_theiler_window, _validate_min_line_length])
@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
def test_recurrence_validators_wrap_non_finite_integers(validator, value) -> None:
    with pytest.raises(ValidationError):
        validator(value)


def test_recurrence_distance_matrix_avoids_three_dimensional_broadcast() -> None:
    points = np.zeros((500, 64), dtype=float)
    tracemalloc.start()
    try:
        matrix = _distance_matrix(points, "euclidean")
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert matrix.shape == (500, 500)
    assert peak < 64 * 1024 * 1024


def test_radiocarbon_facade_forwards_reservoir_parameters(tmp_path) -> None:
    curve_path = tmp_path / "curve.14c"
    curve_path.write_text(
        ("# header\n" * 11) + "100,1000,1\n200,1100,1\n300,1200,1\n",
        encoding="utf-8",
    )
    curve = read_calibration_curve(curve_path, header_lines=0)
    expected = calibrate_radiocarbon(
        500.0,
        20.0,
        curve,
        reservoir_age=200.0,
        delta_r=50.0,
        delta_r_sigma=150.0,
    )
    actual = RadiocarbonCalibrationAnalyzer().analyze(
        np.array([500.0]),
        np.array([20.0]),
        str(curve_path),
        reservoir_age=200.0,
        delta_r=50.0,
        delta_r_sigma=150.0,
    )
    assert actual.median_age == pytest.approx(expected.median_age)
    assert actual.hpd_intervals == expected.hpd_intervals
    np.testing.assert_allclose(actual.probability_density, expected.probability_density)


def test_malformed_delta14c_column_is_rejected(tmp_path) -> None:
    curve_path = tmp_path / "bad_delta_r.14c"
    curve_path.write_text(
        "100,1000,1,not-a-number\n200,1100,1,not-a-number\n300,1200,1,not-a-number\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Delta 14C"):
        read_calibration_curve(curve_path, header_lines=0)


def test_radiocarbon_fourth_column_is_reported_as_delta14c(tmp_path, caplog) -> None:
    curve_path = tmp_path / "intcal_like.14c"
    curve_path.write_text(
        "100,1000,1,2.5,0.1\n200,1100,1,2.6,0.1\n300,1200,1,2.7,0.1\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="stratigraphy.radiocarbon"):
        read_calibration_curve(curve_path, header_lines=0)
    assert any("Delta 14C" in record.message for record in caplog.records)
    assert not any("Delta R" in record.message for record in caplog.records)


def test_new_user_facing_messages_are_translated() -> None:
    from config.i18n.translations_en import TRANSLATIONS as EN
    from config.i18n.translations_zh import TRANSLATIONS as ZH

    keys = (
        "a calibration curve row has a non-numeric Delta 14C",
        "Extrapolated depth points: {0}",
        "n_windows cannot exceed the number of distinct window starts",
        "theiler_window must be a non-negative integer",
        "min_line_length must be a positive integer",
    )
    for key in keys:
        assert key in EN, f"missing English translation for {key!r}"
        assert key in ZH, f"missing Chinese translation for {key!r}"


def test_pca_snapshot_is_not_cached_into_a_different_dataset() -> None:
    from controllers.statistics_controller import StatisticsController
    from models.data_matrix import DataMatrix
    from models.state_manager import get_state_manager

    state = get_state_manager()
    state.clear()
    try:
        state.set_data_matrix(DataMatrix(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])))
        snapshot = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        controller = StatisticsController()
        controller.run_pca(data=snapshot, n_components=2, method="covariance")
        assert state.get_cached_result("pca_result") is None
    finally:
        state.clear()


def test_icc_zero_residual_tolerance_is_scale_invariant() -> None:
    matrix = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]]) * 1e-6
    result = DesignTestAnalyzer().intraclass_correlation(matrix, form="3,1")
    assert result.ms_error == pytest.approx(5e-13, rel=1e-12, abs=0.0)
    assert result.icc == pytest.approx(0.5)
    assert result.ci_upper == pytest.approx(0.983050847457627)
    assert result.ci_upper > result.ci_lower


def test_pca_result_is_cached_when_explicit_data_matches_state() -> None:
    from controllers.statistics_controller import StatisticsController
    from models.data_matrix import DataMatrix
    from models.state_manager import get_state_manager

    state = get_state_manager()
    state.clear()
    try:
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        state.set_data_matrix(DataMatrix(data))
        controller = StatisticsController()
        result = controller.run_pca(data=data.copy(), n_components=2, method="covariance")
        assert state.get_cached_result("pca_result") is result
    finally:
        state.clear()


def test_pca_snapshot_is_not_cached_if_dataset_changes_during_analysis(monkeypatch) -> None:
    from types import SimpleNamespace

    from controllers.statistics_controller import StatisticsController
    from models.data_matrix import DataMatrix
    from models.state_manager import get_state_manager

    state = get_state_manager()
    state.clear()
    try:
        snapshot = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        state.set_data_matrix(DataMatrix(snapshot.copy()))
        controller = StatisticsController()
        result = SimpleNamespace(explained_variance=np.array([100.0]))

        def replace_dataset(data, n_components, method):
            state.set_data_matrix(DataMatrix(np.array([[99.0], [98.0]])))
            return result

        monkeypatch.setattr(controller._pca_analyzer, "analyze", replace_dataset)
        assert controller.run_pca(data=snapshot, n_components=2, method="covariance") is result
        assert state.get_cached_result("pca_result") is None
    finally:
        state.clear()
