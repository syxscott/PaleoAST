import numpy as np
import pytest

from models.data_matrix import DataMatrix
from paleoast_agent.errors import AgentError
from paleoast_agent.matrix_codec import decode_matrix, encode_matrix


def test_matrix_round_trip_preserves_duplicate_column_metadata():
    matrix = DataMatrix(
        [[1.0, np.nan], [3.0, 4.0]],
        row_labels=["a", "b"],
        col_labels=["x", "x"],
        metadata={"project": "demo"},
        specimen_metadata=[{"id": "a"}, {"id": "b"}],
        column_metadata=[{"units": "m"}, {"units": "cm"}],
    )

    restored = decode_matrix(encode_matrix(matrix))

    assert restored.row_labels == ["a", "b"]
    assert restored.col_labels == ["x", "x"]
    assert restored.get_column_metadata(0) == {"units": "m"}
    assert restored.get_column_metadata(1) == {"units": "cm"}
    assert np.isnan(restored.data[0, 1])


def test_matrix_decode_rejects_integer_float_overflow():
    payload = {
        "format": "paleoast_matrix_v1",
        "data": [[10**400]],
        "row_labels": ["a"],
        "col_labels": ["x"],
    }
    with pytest.raises(AgentError) as caught:
        decode_matrix(payload)
    assert caught.value.code == "invalid_matrix"


def test_matrix_round_trip_preserves_dtype_and_large_integers():
    """A counter column must come back as the same integers, not as floats.

    ``int64`` values above 2**53 are not representable in a double, so the old
    all-floats payload rewrote 9007199254740993 as 9007199254740992.
    """

    cases = {
        "int64": np.array([[9007199254740993, -7]], dtype=np.int64),
        "int32": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "uint8": np.array([[0, 255]], dtype=np.uint8),
        "bool": np.array([[True, False], [False, True]], dtype=bool),
        "float32": np.array([[0.1, 0.2]], dtype=np.float32),
    }

    for name, array in cases.items():
        matrix = DataMatrix(array.copy(), name=name)
        restored = decode_matrix(encode_matrix(matrix))
        assert restored.raw_data.dtype == array.dtype, name
        assert np.array_equal(restored.raw_data, array), name


def test_matrix_round_trip_preserves_float_nan_dtype():
    array = np.array([[1.0, np.nan]], dtype=np.float64)
    restored = decode_matrix(encode_matrix(DataMatrix(array.copy())))
    assert restored.raw_data.dtype == np.float64
    assert np.isnan(restored.raw_data[0, 1])


def test_zero_row_matrix_round_trips_with_its_columns():
    """A 0-row matrix still owns its columns; it must reload, not fail validation."""

    matrix = DataMatrix(np.empty((0, 3), dtype=np.float64), col_labels=["a", "b", "c"], name="empty")

    restored = decode_matrix(encode_matrix(matrix))

    assert restored.shape == (0, 3)
    assert restored.col_labels == ["a", "b", "c"]


def test_matrix_without_dtype_loads_as_float64():
    """Payloads written before the dtype field keep loading, as float64."""

    payload = {
        "format": "paleoast_matrix_v1",
        "data": [[1, 2], [3, None]],
        "row_labels": ["a", "b"],
        "col_labels": ["x", "y"],
    }

    restored = decode_matrix(payload)

    assert restored.raw_data.dtype == np.float64
    assert restored.raw_data[0, 0] == 1.0
    assert np.isnan(restored.raw_data[1, 1])


def test_matrix_decode_rejects_unknown_dtype():
    payload = {
        "format": "paleoast_matrix_v1",
        "dtype": "complex128",
        "data": [[1.0]],
        "row_labels": ["a"],
        "col_labels": ["x"],
    }
    with pytest.raises(AgentError) as caught:
        decode_matrix(payload)
    assert caught.value.code == "invalid_matrix"
