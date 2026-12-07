from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.loader import load_moth_wings
from models.data_matrix import DataMatrix
from paleoast_agent.analysis import AnalysisService
from paleoast_agent.catalog import CatalogService
from paleoast_agent.project import ProjectStore
from paleoast_agent.snapshots import SnapshotService


def main() -> int:
    data, labels = load_moth_wings()
    matrix = DataMatrix(
        data,
        row_labels=labels,
        col_labels=[f"landmark_{index}" for index in range(data.shape[1])],
    )
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        root = Path(temporary) / "agent_smoke"
        store = ProjectStore(root)
        store.create(name="agent_smoke", matrix=matrix)
        snapshots = SnapshotService(store)
        snapshots.create("before_agent_001")
        work = snapshots.create_working_copy("before_agent_001", "agent_001")
        record = AnalysisService().run(work, "pca", {"n_components": 2}, seed=42)
        qt_modules = [name for name in sys.modules if name == "PyQt6" or name.startswith("PyQt6.")]
        assert not qt_modules, qt_modules
        print(
            json.dumps(
                {"analyses": len(CatalogService().list()), "run_id": record.run_id, "status": record.status},
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
