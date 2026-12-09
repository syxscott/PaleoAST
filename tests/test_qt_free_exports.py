from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_fresh_process(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_analysis_import_does_not_load_qt_in_fresh_process() -> None:
    run_fresh_process(
        """
        import sys

        import paleoast_agent.analysis

        qt_modules = sorted(
            name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
        )
        assert not qt_modules, qt_modules
        """
    )


def test_models_state_manager_export_is_lazy_and_compatible() -> None:
    run_fresh_process(
        """
        import sys
        import models

        assert "models.state_manager" not in sys.modules
        assert "StateManager" in dir(models)
        assert "get_state_manager" in dir(models)

        from models import StateManager, get_state_manager

        assert isinstance(get_state_manager(), StateManager)
        assert "models.state_manager" in sys.modules
        """
    )


def test_config_color_export_is_lazy_and_compatible() -> None:
    run_fresh_process(
        """
        import sys
        import config

        assert "config.colors" not in sys.modules
        assert "config.design_system" not in sys.modules
        assert "PRIMARY_COLOR" in dir(config)

        from config import APP_VERSION, PRIMARY_COLOR, _

        assert APP_VERSION
        assert isinstance(PRIMARY_COLOR, str)
        assert callable(_)
        assert "config.colors" in sys.modules
        """
    )


def test_i18n_base_translator_works_without_qt() -> None:
    run_fresh_process(
        """
        import sys

        from config.i18n import _, get_translator, register_translations, set_language

        register_translations()
        set_language("zh")
        assert _("Op: file loading") == "文件加载"
        assert not hasattr(get_translator(), "language_changed")
        qt_modules = sorted(
            name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
        )
        assert not qt_modules, qt_modules
        """
    )


def test_reset_translator_before_qapplication_does_not_load_qt() -> None:
    run_fresh_process(
        """
        import sys

        from config.i18n import _reset_translator, get_translator

        _reset_translator()
        assert not hasattr(get_translator(), "language_changed")
        qt_modules = sorted(
            name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
        )
        assert not qt_modules, qt_modules
        """
    )


def test_reset_translator_enables_language_signal_with_qapplication() -> None:
    pytest.importorskip("PyQt6", reason="GUI translator signal requires PyQt6")
    from PyQt6.QtWidgets import QApplication

    from config.i18n import _reset_translator, get_translator, register_translations

    app = QApplication.instance() or QApplication([])
    _reset_translator()
    register_translations()
    translator = get_translator()
    assert app is not None
    assert hasattr(translator, "language_changed")
    seen: list[str] = []
    translator.language_changed.connect(seen.append)
    previous = translator.get_language()
    target = "en" if previous == "zh" else "zh"
    try:
        translator.set_language(target)
        assert seen == [target]
    finally:
        translator.set_language(previous)
        _reset_translator()


def test_first_i18n_import_after_qapplication_enables_language_signal() -> None:
    pytest.importorskip("PyQt6", reason="GUI translator signal requires PyQt6")
    run_fresh_process(
        """
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])

        from config.i18n import get_translator

        translator = get_translator()
        assert app is not None
        assert hasattr(translator, "language_changed")
        seen = []
        translator.language_changed.connect(seen.append)
        translator.set_language("zh")
        assert seen == ["zh"]
        """
    )
