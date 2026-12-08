"""
PaleoAST Internationalization Module

Provides Chinese/English language switching for the application.

Usage:
    from config.i18n import _

    # Simple translation
    label = _("PCA Scores Plot")

    # With format arguments
    label = _("Method: {0}").format(method_name)

    # Language switching
    from config.i18n import get_translator
    get_translator().set_language("zh")

Author: PaleoAST Development Team
"""

from __future__ import annotations

import sys
import threading


class _TranslatorBase:
    """Base translator without Qt dependency."""

    def __init__(self):
        self._lock = threading.RLock()
        self._current_lang: str = "en"
        self._dictionaries: dict[str, dict[str, str]] = {}

    def register_dictionary(self, lang: str, dictionary: dict[str, str]) -> None:
        with self._lock:
            self._dictionaries[lang] = dictionary

    def set_language(self, lang: str) -> None:
        with self._lock:
            self._current_lang = lang

    def get_language(self) -> str:
        with self._lock:
            return self._current_lang

    def translate(self, key: str, *args) -> str:
        with self._lock:
            d = self._dictionaries.get(self._current_lang, {})
            text = d.get(key, key)
            if args:
                # Defensive: if the source key provides more positional
                # placeholders than ``args`` (e.g. a translation drift
                # or a typo), ``str.format`` would raise ``IndexError``
                # and propagate up through the UI. ``TypeError`` covers
                # the case where a format-spec is incompatible with the
                # actual argument type (e.g. ``{0:.2%}`` with a string).
                # Fall back to a best-effort formatting that swallows
                # the error and returns the unformatted text instead so
                # the user still sees a useful message.
                try:
                    return text.format(*args)
                except (IndexError, KeyError, ValueError, TypeError):
                    return text
            return text


_Translator = _TranslatorBase


# Module-level singleton
_translator: _TranslatorBase | None = None
_init_lock = threading.Lock()


def _create_translator() -> _TranslatorBase:
    qt_widgets = sys.modules.get("PyQt6.QtWidgets")
    qapplication = getattr(qt_widgets, "QApplication", None)
    if qapplication is None or qapplication.instance() is None:
        return _TranslatorBase()

    from PyQt6.QtCore import QObject, pyqtSignal

    class _QtTranslator(QObject, _TranslatorBase):
        language_changed = pyqtSignal(str)

        def __init__(self) -> None:
            _TranslatorBase.__init__(self)
            QObject.__init__(self)

        def set_language(self, lang: str) -> None:
            with self._lock:
                old = self._current_lang
                self._current_lang = lang
            if old != lang:
                self.language_changed.emit(lang)

    return _QtTranslator()


def _get_or_create_translator() -> _TranslatorBase:
    global _translator
    if _translator is None:
        with _init_lock:
            if _translator is None:
                _translator = _create_translator()
    return _translator


def _reset_translator() -> None:
    """Reset the singleton, enabling Qt signals when QApplication exists."""
    global _translator
    with _init_lock:
        _translator = _create_translator()


def get_translator() -> _TranslatorBase:
    """Get the singleton translator instance."""
    return _get_or_create_translator()


def _(key: str, *args) -> str:
    """
    Translate a key to the current language.

    Args:
        key: English text to translate (also serves as fallback)
        *args: Positional format arguments

    Returns:
        Translated text, or the key itself if no translation found.

    Examples:
        >>> _("PCA Scores Plot")
        'PCA Scores Plot'  # (English)
        >>> get_translator().set_language("zh")
        >>> _("PCA Scores Plot")
        'PCA 得分图'  # (Chinese)
        >>> _("Method: {0}").format("correlation")
        'Method: correlation'
    """
    return _get_or_create_translator().translate(key, *args)


def get_language() -> str:
    """Get the current language code."""
    return _get_or_create_translator().get_language()


def set_language(lang: str) -> None:
    """Set the current language and emit change signal."""
    _get_or_create_translator().set_language(lang)


def register_translations() -> None:
    """Register built-in translation dictionaries."""
    from .translations_en import TRANSLATIONS as en_dict
    from .translations_zh import TRANSLATIONS as zh_dict

    translator = _get_or_create_translator()
    translator.register_dictionary("en", en_dict)
    translator.register_dictionary("zh", zh_dict)
