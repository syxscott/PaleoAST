from __future__ import annotations

import math
from typing import Any

import numpy as np

from models.data_matrix import DataMatrix

from .errors import AgentError

MATRIX_FORMAT = "paleoast_matrix_v1"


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
    rows: list[list[float | None]] = []
    for row in matrix.data:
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


def decode_matrix(payload: Any) -> DataMatrix:
    if not isinstance(payload, dict) or payload.get("format") != MATRIX_FORMAT:
        raise AgentError("invalid_matrix", "Unsupported matrix format")
    rows = payload.get("data")
    if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
        raise AgentError("invalid_matrix", "Matrix data must be a two-dimensional array")
    width = len(rows[0]) if rows else 0
    if any(len(row) != width for row in rows):
        raise AgentError("invalid_matrix", "Matrix rows must have equal length")
    data: list[list[float]] = []
    for row in rows:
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
        data.append(decoded)
    row_labels = payload.get("row_labels")
    col_labels = payload.get("col_labels")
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
        return DataMatrix(
            data=data,
            row_labels=row_labels,
            col_labels=col_labels,
            name=name,
            metadata=metadata,
            specimen_metadata=specimen_metadata,
            column_metadata=column_metadata,
        )
    except Exception as exc:
        raise AgentError("invalid_matrix", "Matrix payload cannot be constructed") from exc
