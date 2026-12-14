from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from models.data_matrix import DataMatrix
from plot_export import PlotExportOptions, export_figure
from visualization.pca_plot import PCAPlotter

from .hashing import sha256_bytes
from .jsoncodec import loads_strict
from .paths import atomic_write_bytes, checked_output_path
from .project import ProjectStore
from .runs import RunRecord


class ArtifactService:
    def save(
        self,
        working_root: Path,
        record: RunRecord,
        payload: Any,
        matrix: DataMatrix,
        *,
        staging_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        figures: list[tuple[str, Figure]] = []
        if record.analysis == "pca":
            plotter = PCAPlotter()
            if payload.scores.shape[1] == 1:
                figures.append(("pca_scores", self._plot_scores_1d(payload)))
            elif payload.scores.shape[1] >= 2:
                figures.append(("pca_scores", plotter.plot_scores(payload, labels=matrix.row_labels)))
            figures.append(("pca_scree", plotter.plot_scree(payload)))
        elif isinstance(payload, Figure):
            figures.append((record.analysis, payload))

        destination_root = Path(staging_root) if staging_root is not None else Path(working_root)
        artifacts: list[dict[str, Any]] = []
        for name, figure in figures:
            try:
                for image_format in ("png", "svg"):
                    relative = Path("figures") / f"{record.run_id}_{name}.{image_format}"
                    destination = checked_output_path(destination_root, relative)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    descriptor, temporary_name = tempfile.mkstemp(
                        prefix=f".{destination.name}.",
                        suffix=f".{image_format}",
                        dir=destination.parent,
                    )
                    os.close(descriptor)
                    temporary = Path(temporary_name)
                    try:
                        export_figure(
                            figure,
                            str(temporary),
                            PlotExportOptions(format=image_format, dpi=300, background="white"),
                        )
                        # Hash the bytes we just read instead of reading the
                        # destination back a second time: every figure used to
                        # be written once and fully read twice for the manifest.
                        image_bytes = temporary.read_bytes()
                        atomic_write_bytes(destination, image_bytes)
                    finally:
                        temporary.unlink(missing_ok=True)
                    artifacts.append(
                        {
                            "path": relative.as_posix(),
                            "kind": "figure",
                            "format": image_format,
                            "mime_type": "image/png" if image_format == "png" else "image/svg+xml",
                            "sha256": sha256_bytes(image_bytes),
                        }
                    )
            finally:
                figure.clear()
        if artifacts and staging_root is None:
            self._attach_manifest(working_root, record.run_id, artifacts)
        return artifacts

    @staticmethod
    def _plot_scores_1d(payload: Any) -> Figure:
        figure = Figure(figsize=(8, 6))
        axis = figure.add_subplot(111)
        scores = payload.scores[:, 0]
        axis.plot(scores, [0.0] * len(scores), "o", color="tab:blue")
        axis.axhline(0.0, color="gray", linewidth=0.5)
        axis.set_xlabel("PC1 score")
        axis.set_ylabel("Baseline")
        axis.set_title("PCA PC1 Scores (1-D)")
        axis.grid(True, linestyle="--", alpha=0.3)
        figure.tight_layout()
        return figure

    @staticmethod
    def _attach_manifest(working_root: Path, run_id: str, artifacts: list[dict[str, Any]]) -> None:
        store = ProjectStore(working_root)
        relative = Path("manifests") / f"{run_id}.json"
        path = checked_output_path(store.root, relative)
        manifest = loads_strict(path.read_text(encoding="utf-8"))
        manifest_artifacts = {item["path"]: item for item in manifest.get("artifacts", [])}
        for artifact in artifacts:
            manifest_artifacts[artifact["path"]] = artifact
        manifest["artifacts"] = list(manifest_artifacts.values())
        store.write_json_at(relative, manifest)
        store.save(store.load())


def reproducibility_payload(record: RunRecord, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "analysis": record.analysis,
        "status": record.status,
        "summary": record.summary,
        "data": record.data,
        "warnings": record.warnings,
        "error": record.error,
        "input_hash": record.input_hash,
        "params": record.params,
        "seed": record.seed,
    }
    if manifest is not None:
        payload["software"] = manifest["software"]
        payload["artifact_set"] = sorted(
            [
                {
                    "name": Path(item["path"]).name.replace(record.run_id, "<run_id>"),
                    "format": item.get("format") or Path(item["path"]).suffix.lstrip(".").lower(),
                }
                for item in manifest.get("artifacts", [])
            ],
            key=lambda item: (item["name"], item["format"]),
        )
    return payload
