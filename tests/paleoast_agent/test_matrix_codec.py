import numpy as np

from models.data_matrix import DataMatrix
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
