# =============================================================================
# FILE: scripts/run_generated_r.py
# =============================================================================
"""Generate a PCA score-plot R script and run it with Rscript.

WHY THIS EXISTS
---------------
The test suite pins the *generator*: it checks that the .R script and its
companion CSV carry the right numbers and the right grammar. That is necessary
but not sufficient. A script that parses and reads correctly can still die the
moment R evaluates it, because the failure modes that matter -- a missing "+"
between ggplot layers, a colour aesthetic dropped by a stat, a package that is
not installed -- only appear at run time. This module closes that gap: it
generates the script and hands it to a real Rscript.

It is deliberately a *script*, not a test. The CI job that needs it
(.github/workflows/ci.yml, Cross-Validation vs R) installs R and the CRAN
packages itself and then runs this file. Nothing here imports rpy2, so the
machine that runs it needs only Rscript on PATH (or a path passed with
--rscript).

WHY A FIXED MATRIX
------------------
The point is to prove the generated script *runs*, not to prove a particular
statistic. A deterministic 24x5 matrix (fixed seed, correlated by a known
loading matrix) keeps the generated script byte-stable across runs, so a
failure is always the script's fault and never the data's.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stats.pca import PCAAnalyzer
from visualization.r_export import RPlotSpec, RScriptExporter

__all__ = ["main", "run_generated_r"]

# The deterministic input. 24 samples x 5 variables, correlated by a known
# loading matrix, so PC1 carries real variance instead of the noise-dominated
# PC1 a plain random matrix gives.
_SEED = 20261003
_N_SAMPLES = 24
_N_VARIABLES = 5
_LOADINGS = np.array(
    [
        [3.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.3],
    ]
)

# The generated script's stem, and therefore the name of the figure it writes.
_STEM = "pca_scores"
_FIGURE = f"{_STEM}.pdf"


def _build_pca_result():
    """A deterministic PCA result -- the same every run."""
    rng = np.random.default_rng(_SEED)
    matrix = rng.normal(size=(_N_SAMPLES, _N_VARIABLES)) @ _LOADINGS
    return PCAAnalyzer().analyze(matrix, n_components=3, method="correlation")


def _resolve_rscript(rscript: str) -> str | None:
    """The executable to run, or None when it cannot be found.

    A path that exists is used as-is; anything else (a bare Rscript) goes
    through shutil.which. None is a normal, reportable state -- R is an
    optional, user-provided tool, not a packaged dependency.
    """
    candidate = Path(rscript)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(rscript)


def run_generated_r(
    out_dir: Path,
    *,
    rscript: str = "Rscript",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Generate a PCA score-plot R script and run it with Rscript.

    Parameters
    ----------
    out_dir:
        Directory the script, its companion CSV and the figure are written to.
        Created if missing. It is also the working directory R runs in, because
        the generated script reads pca_scores_data.csv and writes
        pca_scores.pdf relative to it.
    rscript:
        The Rscript executable. A bare name is resolved on PATH; a path is
        used directly.
    timeout_s:
        Seconds to wait for R before giving up.

    Returns
    -------
    dict
        {"status", "script", "output", "returncode", "stderr"} where

        * "status" is one of "ok" (ran and wrote the figure),
          "rscript_not_found" (no executable), "rscript_failed" (ran and
          failed) or "no_script" (defensive: the generator produced nothing to
          run, which normal input cannot trigger);
        * "script" is the path of the generated .R file;
        * "output" is the path of the produced PDF -- not stdout -- or None;
        * "returncode" is R's exit code, or None when R never ran;
        * "stderr" is R's stderr (or the reason R never ran).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = _build_pca_result()
    export = RScriptExporter(stamp="ci").export_pca_scores(
        result,
        out_dir,
        RPlotSpec(output_format="pdf"),
        stem=_STEM,
    )
    script = export.script_path

    report: dict[str, Any] = {
        "status": "no_script",
        "script": str(script),
        "output": None,
        "returncode": None,
        "stderr": "",
    }
    if not script.is_file():
        report["stderr"] = f"generated script not found: {script}"
        return report

    exe = _resolve_rscript(rscript)
    if exe is None:
        report["status"] = "rscript_not_found"
        report["stderr"] = f"Rscript executable not found: {rscript!r}"
        return report

    try:
        proc = subprocess.run(
            [exe, script.name],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        report["status"] = "rscript_failed"
        report["stderr"] = f"Rscript timed out after {timeout_s:g}s"
        return report
    except OSError as exc:
        report["status"] = "rscript_failed"
        report["stderr"] = f"could not start Rscript: {exc}"
        return report

    report["returncode"] = proc.returncode
    report["stderr"] = proc.stderr or ""

    if proc.returncode != 0:
        report["status"] = "rscript_failed"
        return report

    figure = out_dir / _FIGURE
    if not figure.is_file() or figure.stat().st_size == 0:
        report["status"] = "rscript_failed"
        if not report["stderr"]:
            report["stderr"] = f"Rscript exited 0 but did not write a non-empty {_FIGURE}"
        return report

    report["status"] = "ok"
    report["output"] = str(figure)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: print the JSON report and exit 0 on ok, 1 otherwise."""
    parser = argparse.ArgumentParser(description="Generate a PCA score-plot R script and run it with Rscript.")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument(
        "--rscript",
        default="Rscript",
        help="Rscript executable (bare name resolved on PATH, or a full path)",
    )
    args = parser.parse_args(argv)

    report = run_generated_r(args.out, rscript=args.rscript)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
