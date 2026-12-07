from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_core_package_does_not_import_qt() -> None:
    code = textwrap.dedent(
        """
        import importlib
        import pkgutil
        import sys

        import paleoast_agent

        for module in pkgutil.walk_packages(paleoast_agent.__path__, paleoast_agent.__name__ + "."):
            importlib.import_module(module.name)

        qt_modules = sorted(
            name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")
        )
        assert not qt_modules, qt_modules
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
