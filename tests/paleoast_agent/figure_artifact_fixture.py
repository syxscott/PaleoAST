from __future__ import annotations

import inspect
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib.image as mpimg
from matplotlib.figure import Figure

import paleoast_agent.analysis as analysis_module
from paleoast_agent.artifacts import ArtifactService
from plugins import get_plugin_registry
from plugins.base import AnalysisPlugin

FIGURE_ANALYSIS = "figure_plot"


class FigurePlugin(AnalysisPlugin):
    @property
    def name(self) -> str:
        return FIGURE_ANALYSIS

    @property
    def description(self) -> str:
        return "Return a Matplotlib figure for artifact regression tests"

    def parameter_signature(self) -> inspect.Signature:
        return inspect.Signature()

    def analyze(self, data: Any, **kwargs: Any) -> Figure:
        figure = Figure(figsize=(4, 3))
        axis = figure.add_subplot(111)
        axis.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], color="tab:blue", linewidth=3)
        axis.set_title("Figure payload")
        return figure


@contextmanager
def figure_artifact_plugin(monkeypatch):
    registry = get_plugin_registry()
    registry.register(FigurePlugin())
    original_to_jsonable = analysis_module.to_jsonable
    original_save = ArtifactService.save
    save_calls: list[dict[str, Any]] = []

    def to_jsonable(value: Any) -> Any:
        if isinstance(value, Figure):
            return {"artifact_type": "figure"}
        return original_to_jsonable(value)

    def save(
        self,
        working_root: Path,
        record: Any,
        payload: Any,
        matrix: Any,
        *,
        staging_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        save_calls.append({"run_id": record.run_id, "payload": payload})
        return original_save(self, working_root, record, payload, matrix, staging_root=staging_root)

    monkeypatch.setattr(analysis_module, "to_jsonable", to_jsonable)
    monkeypatch.setattr(ArtifactService, "save", save)
    try:
        yield SimpleNamespace(analysis=FIGURE_ANALYSIS, save_calls=save_calls)
    finally:
        registry.unregister(FIGURE_ANALYSIS)


def assert_figure_artifacts_not_blank(working_root: Path, run_id: str) -> None:
    png_path = working_root / "figures" / f"{run_id}_{FIGURE_ANALYSIS}.png"
    svg_path = working_root / "figures" / f"{run_id}_{FIGURE_ANALYSIS}.svg"
    assert png_path.is_file()
    assert svg_path.is_file()
    assert png_path.stat().st_size > 1000
    pixels = mpimg.imread(png_path)
    assert float(pixels[..., :3].min()) < 0.95
    assert "stroke:" in svg_path.read_text(encoding="utf-8")
