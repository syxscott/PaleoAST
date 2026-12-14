from __future__ import annotations

import math
from typing import Any

import numpy as np

from models.data_matrix import DataMatrix

from .errors import AgentError

MATRIX_FORMAT = "paleoast_matrix_v1"

# The payload used to store every cell as a JSON float.  That silently rewrote
# the matrix on the way through a project file: an ``int64`` counter column came
# back as ``float64`` (and lost precision above 2**53), and a ``bool`` coding
# matrix came back as ``1.0``/``0.0``.  ``DataMatrix`` keeps whatever dtype the
# caller handed it, so the codec -- not the model -- has to carry the dtype and
# restore it.  Payloads written before this field existed have no ``dtype`` key
# and are read back as ``float64``, which is exactly what they are.
_BOOL_DTYPE = "bool"
_INT_DTYPES = frozenset({"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"})
_FLOAT_DTYPES = frozenset({"float16", "float32", "float64"})
SUPPORTED_DTYPES = frozenset({_BOOL_DTYPE}) | _INT_DTYPES | _FLOAT_DTYPES
LEGACY_DTYPE = "float64"


def _encode_dtype(array: np.ndarray) -> str:
    """Name the dtype that will be written, falling back to float64.

    Object and other exotic dtypes were never round-trippable, so they keep the
    historical float64 treatment instead of producing a payload no reader can
    restore.
    """

    name = array.dtype.name
    return name if name in SUPPORTED_DTYPES else LEGACY_DTYPE


def encode_matrix(matrix: DataMatrix) -> dict[str, Any]:
    if (
        not isinstance(matrix.name, str)
        or not isinstance(matrix.row_labels, list)
        or not isinstance(matrix.col_labels, list)
        or not all(isinstance(label, str) for label in matrix.row_labels)
        or not all(isinstance(label, str) for label in matrix.col_labels)
        or len(matrix.row_labels) != matrix.n_samples
        or len(matrix.col_labels) != matrix.n_variables
    ):
        raise AgentError("invalid_matrix", "Matrix name and labels must be strings matching the data shape")
    # ``raw_data`` avoids the full defensive copy that ``data`` makes; encoding
    # only reads, and a copy of a large matrix is pure peak-memory cost.
    array = matrix.raw_data
    native_name = array.dtype.name
    dtype = _encode_dtype(array)
    # ``tolist`` hands back native Python scalars in one C-level pass, which is
    # both exact for integers (no float round trip) and much faster than
    # iterating numpy scalars cell by cell.
    raw_rows = array.tolist()
    rows: list[list[Any]]
    if dtype == _BOOL_DTYPE:
        rows = [[bool(value) for value in row] for row in raw_rows]
    elif dtype in _INT_DTYPES:
        rows = [[int(value) for value in row] for row in raw_rows]
    elif native_name in _FLOAT_DTYPES:
        if np.isinf(array).any():
            raise AgentError("non_finite_value", "Infinite matrix values cannot be stored in project JSON")
        # Rewrite the missing cells in the list we already own instead of
        # building a second nested copy of the whole matrix: at 800x800 that
        # copy alone was most of the encoding peak.
        rows = raw_rows
        missing = np.isnan(array)
        if missing.any():
            for row_index, column_index in zip(*np.nonzero(missing), strict=True):
                rows[row_index][column_index] = None
    else:
        # Object (and other exotic) dtype: every cell has to be coerced by hand.
        rows = []
        for row in raw_rows:
            encoded: list[float | None] = []
            for value in row:
                number = float(value)
                if math.isinf(number):
                    raise AgentError("non_finite_value", "Infinite matrix values cannot be stored in project JSON")
                encoded.append(None if math.isnan(number) else number)
            rows.append(encoded)
    return {
        "format": MATRIX_FORMAT,
        "name": matrix.name,
        "dtype": dtype,
        "data": rows,
        "row_labels": matrix.row_labels,
        "col_labels": matrix.col_labels,
        "metadata": matrix.metadata,
        "specimen_metadata": matrix.specimen_metadata,
        "column_metadata": [matrix.get_column_metadata(index) for index in range(matrix.n_variables)],
    }


def _metadata_list(value: Any, expected_length: int, field: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise AgentError("invalid_matrix", f"Matrix {field} must contain one object per entry")
    if not all(isinstance(item, dict) for item in value):
        raise AgentError("invalid_matrix", f"Matrix {field} entries must be objects")
    return value


def _decode_bool_row(row: list[Any]) -> list[bool]:
    decoded: list[bool] = []
    for value in row:
        if isinstance(value, bool):
            decoded.append(value)
        elif isinstance(value, int) and value in (0, 1):
            decoded.append(bool(value))
        else:
            raise AgentError("invalid_matrix", "Boolean matrix cells must be true, false, 1 or 0")
    return decoded


def _decode_int_row(row: list[Any], dtype: str, bounds: tuple[int, int]) -> list[int]:
    lowest, highest = bounds
    decoded: list[int] = []
    for value in row:
        if isinstance(value, bool) or not isinstance(value, int):
            # An integer matrix that reached the file with a null or a fraction
            # was not written by this encoder; refusing is honest, silently
            # widening to float is the bug this dtype field exists to stop.
            raise AgentError("invalid_matrix", f"Matrix cells in a {dtype} matrix must be integers")
        if value < lowest or value > highest:
            raise AgentError("invalid_matrix", f"Matrix cell {value} does not fit dtype {dtype}")
        decoded.append(value)
    return decoded


def _decode_float_row(row: list[Any]) -> list[float]:
    decoded: list[float] = []
    for value in row:
        if value is None:
            decoded.append(np.nan)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentError("invalid_matrix", "Matrix cells must be numbers or null")
        else:
            try:
                number = float(value)
            except OverflowError as exc:
                raise AgentError("invalid_matrix", "Matrix cells must be finite numbers or null") from exc
            if not math.isfinite(number):
                raise AgentError("invalid_matrix", "Matrix cells must be finite numbers or null")
            decoded.append(number)
    return decoded


def decode_matrix(payload: Any) -> DataMatrix:
    if not isinstance(payload, dict) or payload.get("format") != MATRIX_FORMAT:
        raise AgentError("invalid_matrix", "Unsupported matrix format")
    rows = payload.get("data")
    if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
        raise AgentError("invalid_matrix", "Matrix data must be a two-dimensional array")
    dtype = payload.get("dtype", LEGACY_DTYPE)
    if not isinstance(dtype, str) or dtype not in SUPPORTED_DTYPES:
        raise AgentError("invalid_matrix", "Unsupported matrix dtype")
    col_labels = payload.get("col_labels")
    # A zero-row matrix still has columns, and its labels are the only record of
    # them.  Deriving the width from ``rows[0]`` made such a project impossible
    # to reload: it was created, then failed validation on the very next open.
    if rows:
        width = len(rows[0])
    elif isinstance(col_labels, list):
        width = len(col_labels)
    else:
        width = 0
    if any(len(row) != width for row in rows):
        raise AgentError("invalid_matrix", "Matrix rows must have equal length")
    data: list[list[Any]] = []
    if dtype == _BOOL_DTYPE:
        data = [_decode_bool_row(row) for row in rows]
    elif dtype in _INT_DTYPES:
        int_info = np.iinfo(np.dtype(dtype))
        data = [_decode_int_row(row, dtype, (int(int_info.min), int(int_info.max))) for row in rows]
    else:
        data = [_decode_float_row(row) for row in rows]
    row_labels = payload.get("row_labels")
    if (
        not isinstance(row_labels, list)
        or not isinstance(col_labels, list)
        or not all(isinstance(label, str) for label in row_labels)
        or not all(isinstance(label, str) for label in col_labels)
        or len(row_labels) != len(data)
        or len(col_labels) != width
    ):
        raise AgentError("invalid_matrix", "Matrix labels do not match the data shape")
    name = payload.get("name", "Unnamed")
    metadata = payload.get("metadata")
    specimen_metadata = _metadata_list(
        payload.get("specimen_metadata", [{} for _index in range(len(data))]), len(data), "specimen_metadata"
    )
    column_metadata = _metadata_list(
        payload.get("column_metadata", [{} for _index in range(width)]), width, "column_metadata"
    )
    if not isinstance(name, str):
        raise AgentError("invalid_matrix", "Matrix name must be a string")
    if metadata is not None and not isinstance(metadata, dict):
        raise AgentError("invalid_matrix", "Matrix metadata must be an object")
    try:
        array = np.array(data, dtype=np.dtype(dtype))
    except (TypeError, ValueError, OverflowError) as exc:
        raise AgentError("invalid_matrix", "Matrix payload cannot be converted to its declared dtype") from exc
    if array.ndim != 2 or array.shape != (len(data), width):
        # ``np.array([])`` is 1-D; a zero-row matrix needs its column count back.
        array = np.empty((len(data), width), dtype=np.dtype(dtype))
    try:
        return DataMatrix(
            data=array,
            row_labels=row_labels,
            col_labels=col_labels,
            name=name,
            metadata=metadata,
            specimen_metadata=specimen_metadata,
            column_metadata=column_metadata,
        )
    except Exception as exc:
        raise AgentError("invalid_matrix", "Matrix payload cannot be constructed") from exc
