# =============================================================================
# FILE: models/__init__.py
# =============================================================================
"""
PaleoAST Models Package

This package contains data model classes for managing paleontological data,
including the core DataMatrix class, column/row metadata, diversity results,
and the thread-safe StateManager.

Author: PaleoAST Development Team
version: 1.1.0
"""

from typing import Any

from .column_metadata import ColumnMetadata, ColumnMetadataManager
from .data_matrix import DataMatrix, DataMatrixView
from .diversity_result import DiversityIndexResult, DiversityResult
from .row_metadata import RowMetadata, RowMetadataManager

__all__ = [
    "ColumnMetadata",
    "ColumnMetadataManager",
    "DataMatrix",
    "DataMatrixView",
    "DiversityIndexResult",
    "DiversityResult",
    "RowMetadata",
    "RowMetadataManager",
    "StateManager",
    "get_state_manager",
]


def __getattr__(name: str) -> Any:
    if name in {"StateManager", "get_state_manager"}:
        from .state_manager import StateManager, get_state_manager

        globals().update(StateManager=StateManager, get_state_manager=get_state_manager)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
