from __future__ import annotations

import math
from typing import Any

import numpy as np

from models.data_matrix import DataMatrix

from .errors import AgentError

MATRIX_FORMAT = "paleoast_matrix_v1"


def encode_matrix(matrix: DataMatrix) -> dict[str, Any]:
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


def decode_matrix(payload: dict[str, Any]) -> DataMatrix:
    if payload.get("format") != MATRIX_FORMAT:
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
        or len(row_labels) != len(data)
        or len(col_labels) != width
    ):
        raise AgentError("invalid_matrix", "Matrix labels do not match the data shape")
    return DataMatrix(
        data=data,
        row_labels=payload["row_labels"],
        col_labels=payload["col_labels"],
        name=payload.get("name", "Unnamed"),
        metadata=payload.get("metadata"),
        specimen_metadata=payload.get("specimen_metadata"),
        column_metadata=payload.get("column_metadata"),
    )
