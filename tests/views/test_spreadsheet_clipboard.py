"""Spreadsheet clipboard round-trip and scattered-selection copy."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

from PyQt6.QtCore import QItemSelectionModel
from PyQt6.QtWidgets import QApplication

from views.ui_spreadsheet import ScientificSpreadsheet


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    assert isinstance(application, QApplication)
    return application


def test_clipboard_round_trip_keeps_shape_and_missing_cells(app):
    """A missing first/last cell used to shift every value one column left.

    ``text.strip()`` removed the leading tab of a row whose first cell is
    missing and the trailing tab of a row whose last cell is missing, so a 2x3
    selection came back as 2x2.
    """

    sheet = ScientificSpreadsheet()
    original = np.array([[np.nan, 2.0, 3.0], [4.0, 5.0, np.nan]])
    sheet.load_data(original, update_state=False)

    sheet.export_to_clipboard()
    copied = QApplication.clipboard().text()
    sheet.import_from_clipboard()

    assert copied == "\t2.0\t3.0\n4.0\t5.0\t"
    restored = sheet.get_data()
    assert restored.shape == (2, 3)
    assert np.array_equal(restored, original, equal_nan=True)


def test_copy_of_a_scattered_selection_keeps_only_selected_cells(app):
    sheet = ScientificSpreadsheet()
    sheet.load_data(np.arange(1.0, 10.0).reshape(3, 3), update_state=False)
    selection = sheet._table.selectionModel()
    selection.clear()
    for row, column in ((0, 0), (2, 2)):
        selection.select(sheet._table.model().index(row, column), QItemSelectionModel.SelectionFlag.Select)

    sheet.export_to_clipboard()

    # The two cells the user selected, positioned in their own block; the
    # unselected corners used to be filled in from the bounding box.
    assert QApplication.clipboard().text() == "1.0\t\n\t9.0"
