#!/usr/bin/env python
"""Run a fixed headless analysis matrix twice and verify semantic equality."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.errors import AgentError
from paleoast_agent.project import ProjectStore
from paleoast_agent.repro_verify import verify_run
from paleoast_agent.snapshots import SnapshotService

SEED = 42
ANALYSIS_MATRIX = (
    {"analysis": "pca", "params": {"n_components": 2}},
    {"analysis": "pcoa", "params": {"n_components": 2}},
    {"analysis": "nmds", "params": {"n_dimensions": 2, "random_seed": SEED, "n_restarts": 2, "max_iterations": 100}},
)
FIXED_DATA = (
    (0.0, 1.0, 2.0, 2.828427, 3.0, 4.242641),
    (1.0, 0.0, 2.236068, 2.236068, 2.0, 3.605551),
    (2.0, 2.236068, 0.0, 2.0, 3.605551, 3.162278),
    (2.828427, 2.236068, 2.0, 0.0, 2.828427, 2.236068),
    (3.0, 2.0, 3.605551, 2.828427, 0.0, 3.0),
    (4.242641, 3.605551, 3.162278, 2.236068, 3.0, 0.0),
)


def _run_pass(work: Path) -> list[str]:
    service = AnalysisService()
    records = [service.run(work, step["analysis"], step["params"], seed=SEED) for step in ANALYSIS_MATRIX]
    return [record.run_id for record in records]


def run_matrix(
    root: str | Path | None = None,
    *,
    rtol: float = 1e-7,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Execute two independent passes from one immutable input snapshot."""

    destination_root = Path(root) if root is not None else Path.cwd()
    destination_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paleoast-repro-", dir=destination_root) as temporary:
        project_root = Path(temporary) / "project"
        store = ProjectStore(project_root)
        store.create(
            name="repro_matrix",
            matrix=DataMatrix(
                [list(row) for row in FIXED_DATA],
                row_labels=[f"sample_{index + 1}" for index in range(len(FIXED_DATA))],
                col_labels=[f"sample_{index + 1}" for index in range(len(FIXED_DATA))],
            ),
        )
        snapshots = SnapshotService(store)
        snapshots.create("base_001")
        work = snapshots.create_working_copy("base_001", "agent_001")
        first_run_ids = _run_pass(work)
        second_run_ids = _run_pass(work)
        checks = [
            verify_run(work, second_run_id, first_run_id, rtol=rtol, atol=atol)
            for first_run_id, second_run_id in zip(first_run_ids, second_run_ids, strict=True)
        ]

    return {
        "equivalent": all(check["equivalent"] for check in checks),
        "analysis_count": len(ANALYSIS_MATRIX),
        "pass_count": 2,
        "seed": SEED,
        "rtol": rtol,
        "atol": atol,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="parent directory for temporary run projects")
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--atol", type=float, default=1e-12)
    args = parser.parse_args(argv)
    try:
        report = run_matrix(args.root, rtol=args.rtol, atol=args.atol)
    except AgentError as exc:
        print(json.dumps({"equivalent": False, "error": exc.to_dict()}, sort_keys=True))
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if report["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
