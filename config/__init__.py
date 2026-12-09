# =============================================================================
# FILE: config/__init__.py
# =============================================================================
"""
PaleoAST Configuration Package

This package contains all configuration-related modules for the PaleoAST
application, including constants, color schemes, and validators.

Author: PaleoAST Development Team
version: 1.2.0
"""

from typing import Any

from .constants import (
    APP_AUTHOR,
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    DEFAULT_FONT_FAMILY,
    DEFAULT_FONT_SIZE,
    MAX_WORKERS,
    NMDS_MAX_ITERATIONS,
    NMDS_RANDOM_RESTARTS,
    PERMUTATION_TESTS,
    SPREADSHEET_MAX_COLS,
    SPREADSHEET_MAX_ROWS,
    WINDOW_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
)
from .i18n import (
    _,
    get_language,
    get_translator,
    register_translations,
    set_language,
)

# Eagerly register the built-in translation dictionaries so that
# ``_()`` returns translated strings even before ``main.py`` has run
# (unit tests, scripts, library use). ``register_translations`` is
# idempotent.
register_translations()

__all__ = [
    "ACCENT_COLOR",
    "APP_AUTHOR",
    "APP_DESCRIPTION",
    "APP_NAME",
    "APP_VERSION",
    "CHART_COLORS",
    "CHART_MARKERS",
    "COLORBLIND_FRIENDLY_PALETTE",
    "DEFAULT_FONT_FAMILY",
    "DEFAULT_FONT_SIZE",
    "MAX_WORKERS",
    "NMDS_MAX_ITERATIONS",
    "NMDS_RANDOM_RESTARTS",
    "PERMUTATION_TESTS",
    "PRIMARY_COLOR",
    "SECONDARY_COLOR",
    "SPREADSHEET_MAX_COLS",
    "SPREADSHEET_MAX_ROWS",
    "WINDOW_MIN_HEIGHT",
    "WINDOW_MIN_WIDTH",
    "_",
    "get_language",
    "get_translator",
    "register_translations",
    "set_language",
]

_COLOR_EXPORTS = frozenset(
    {
        "ACCENT_COLOR",
        "CHART_COLORS",
        "CHART_MARKERS",
        "COLORBLIND_FRIENDLY_PALETTE",
        "PRIMARY_COLOR",
        "SECONDARY_COLOR",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COLOR_EXPORTS:
        from . import colors

        value = getattr(colors, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
