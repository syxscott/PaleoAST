# =============================================================================
# FILE: tests/test_r_export_ci.py
# =============================================================================
"""Tests for scripts/run_generated_r.py -- the CI R-export runner.

WHY THESE EXIST
---------------
The runner is what makes CI actually *run* a generated R script instead of
only checking its source text. It has four outcomes, and each one is a way the
feature can lie:

  * rscript_not_found -- R is absent. The runner must report that, not
    pretend the script ran.
  * rscript_failed -- R ran and returned non-zero. The stderr must reach
    the caller, because that is the only clue to why the script died.
  * ok -- R ran and wrote a non-empty figure. Anything less is a lie.
  * no_script -- the generator produced nothing to run.

The fake executables below are shell/batch scripts, not R: they let the four
outcomes be tested on every platform, without a real R. The one test that needs
a real R is skipped unless Rscript is installed *and* ggplot2 can be loaded
from it -- "R is installed" is not the same as "R can plot", and the GitHub
runner images ship Rscript without ggplot2.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.run_generated_r import main, run_generated_r
from visualization.r_export import RPlotSpec, RScriptExporter
from visualization.r_render import find_rscript

_IS_WINDOWS = os.name == "nt"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def pca_result():
    """A real PCAResult -- not a stub, so the CSV assertions test the truth."""
    from stats.pca import PCAAnalyzer

    rng = np.random.default_rng(20261003)
    loadings = np.array(
        [
            [3.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.3],
        ]
    )
    matrix = rng.normal(size=(24, 5)) @ loadings
    return PCAAnalyzer().analyze(matrix, n_components=3, method="correlation")


def _write_executable(directory: Path, *, posix_body: str, windows_body: str) -> Path:
    """A stand-in for Rscript that runs the given shell/batch body.

    The body is written as a POSIX shell script or a Windows batch file,
    depending on the platform, so the same test runs everywhere. The file is
    made executable on POSIX; on Windows a .cmd is launched by the OS shell.
    """
    if _IS_WINDOWS:
        path = directory / "Rscript.cmd"
        path.write_text(windows_body, encoding="ascii")
    else:
        path = directory / "Rscript"
        path.write_text(posix_body, encoding="ascii")
        path.chmod(0o700)
    return path


def _success_executable(directory: Path) -> Path:
    """A fake Rscript that writes a non-empty pca_scores.pdf and exits 0."""
    return _write_executable(
        directory,
        posix_body="#!/bin/sh\nprintf 'fake-pdf' > pca_scores.pdf\nexit 0\n",
        windows_body="@echo off\r\necho fake-pdf> pca_scores.pdf\r\nexit /b 0\r\n",
    )


def _failing_executable(directory: Path) -> Path:
    """A fake Rscript that writes to stderr and exits 1."""
    return _write_executable(
        directory,
        posix_body="#!/bin/sh\necho fake-rscript-failure >&2\nexit 1\n",
        windows_body="@echo off\r\necho fake-rscript-failure 1>&2\r\nexit /b 1\r\n",
    )


# ---------------------------------------------------------------------------
# 1. Rscript is absent
# ---------------------------------------------------------------------------


def test_rscript_not_found(tmp_path):
    missing = tmp_path / "does-not-exist" / "Rscript"
    result = run_generated_r(tmp_path, rscript=str(missing))

    assert result["status"] == "rscript_not_found"
    assert result["returncode"] is None
    assert result["output"] is None
    assert "not found" in result["stderr"].lower()
    # The script is still generated, so the caller can inspect it.
    assert Path(result["script"]).is_file()


# ---------------------------------------------------------------------------
# 2. Rscript runs and fails
# ---------------------------------------------------------------------------


def test_rscript_failed(tmp_path):
    fake = _failing_executable(tmp_path)
    result = run_generated_r(tmp_path / "out", rscript=str(fake), timeout_s=30.0)

    assert result["status"] == "rscript_failed"
    assert result["returncode"] == 1
    assert result["output"] is None
    assert "fake-rscript-failure" in result["stderr"]


# ---------------------------------------------------------------------------
# 3. Rscript runs and succeeds
# ---------------------------------------------------------------------------


def test_success(tmp_path):
    out_dir = tmp_path / "out"
    fake = _success_executable(tmp_path)
    result = run_generated_r(out_dir, rscript=str(fake), timeout_s=30.0)

    assert result["status"] == "ok"
    assert result["returncode"] == 0
    assert result["output"] == str(out_dir / "pca_scores.pdf")
    figure = out_dir / "pca_scores.pdf"
    assert figure.is_file()
    assert figure.stat().st_size > 0


# ---------------------------------------------------------------------------
# 4. The generated script is real
# ---------------------------------------------------------------------------


def test_generated_script_exists_and_contains_ggplot2(pca_result, tmp_path):
    export = RScriptExporter(stamp="test").export_pca_scores(pca_result, tmp_path, RPlotSpec(output_format="pdf"))

    assert export.script_path.is_file()
    text = export.script_path.read_text(encoding="utf-8")
    assert "library(ggplot2)" in text
    assert "ggsave(" in text


# ---------------------------------------------------------------------------
# 5. The CLI prints JSON and exits 0 on ok, 1 on failure
# ---------------------------------------------------------------------------


def test_cli_prints_json_and_exits_zero_on_success(tmp_path, capsys):
    fake = _success_executable(tmp_path)
    code = main(["--out", str(tmp_path / "out"), "--rscript", str(fake)])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["output"] == str(tmp_path / "out" / "pca_scores.pdf")


def test_cli_exits_one_on_failure(tmp_path, capsys):
    fake = _failing_executable(tmp_path)
    code = main(["--out", str(tmp_path / "out"), "--rscript", str(fake)])

    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "rscript_failed"


# ---------------------------------------------------------------------------
# 5b. The defensive "no script" branch
# ---------------------------------------------------------------------------


def test_no_script_branch_is_reported(tmp_path, monkeypatch):
    """The no_script branch is defensive: the exporter always writes a script.

    It cannot be reached by normal input, so it is pinned here rather than left
    looking covered. Forcing the exporter to return a path that was never
    written exercises the branch without touching the real generator.
    """
    import scripts.run_generated_r as runner

    class _MissingScriptExporter:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def export_pca_scores(self, *_args, **_kwargs) -> SimpleNamespace:
            return SimpleNamespace(script_path=tmp_path / "never-written.R")

    monkeypatch.setattr(runner, "RScriptExporter", _MissingScriptExporter)

    result = runner.run_generated_r(tmp_path, rscript="unused")

    assert result["status"] == "no_script"
    assert result["returncode"] is None
    assert result["output"] is None
    assert result["script"].endswith("never-written.R")


# ---------------------------------------------------------------------------
# 6. A real Rscript with a loadable ggplot2
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _rscript_with_ggplot2() -> str | None:
    """Rscript, but only when ggplot2 can actually be loaded from it.

    Mirrors the check in tests/test_r_plotting.py. Gating on the executable
    alone is not enough: the GitHub runner images ship Rscript without
    ggplot2, so the main test job would collect this test and fail it.
    """
    exe = find_rscript()
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [str(exe), "-e", "suppressMessages(library(ggplot2))"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return str(exe) if proc.returncode == 0 else None


needs_rscript_with_ggplot2 = pytest.mark.skipif(
    _rscript_with_ggplot2() is None,
    reason="Rscript with a loadable ggplot2 is not available",
)


@needs_rscript_with_ggplot2
def test_real_rscript_runs_the_generated_script(tmp_path):
    # The gate resolved the executable (and proved ggplot2 loads from it), so
    # hand that exact path over rather than relying on a bare "Rscript" being
    # on PATH -- find_rscript also searches the usual install roots.
    exe = _rscript_with_ggplot2()
    assert exe is not None
    result = run_generated_r(tmp_path, rscript=exe, timeout_s=300.0)

    assert result["status"] == "ok", result["stderr"]
    figure = tmp_path / "pca_scores.pdf"
    assert figure.is_file()
    assert figure.stat().st_size > 0
