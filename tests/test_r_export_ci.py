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
outcomes be tested on every platform, with and without a real R installed.
The one test that needs a real R is skipped when Rscript is not on PATH, since
R is something the user provides, not a packaged dependency.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.run_generated_r import main, run_generated_r
from visualization.r_export import RPlotSpec, RScriptExporter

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
# 6. A real Rscript (skipped when R is not installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is not installed")
def test_real_rscript_runs_the_generated_script(tmp_path):
    result = run_generated_r(tmp_path, timeout_s=300.0)

    assert result["status"] == "ok", result["stderr"]
    figure = tmp_path / "pca_scores.pdf"
    assert figure.is_file()
    assert figure.stat().st_size > 0
