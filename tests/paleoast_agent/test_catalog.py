from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import pytest

from paleoast_agent.catalog import CatalogService
from paleoast_agent.errors import AgentError
from plugins.catalog import AnalysisEntry, BuiltinAnalysisPlugin

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_catalog_lists_builtin_analyses() -> None:
    catalog = CatalogService()
    entries = catalog.list()

    assert len(entries) == 215
    assert [entry["name"] for entry in entries] == sorted(entry["name"] for entry in entries)
    assert catalog.describe("pca")["category"] == "ordination"


def test_catalog_describe_exposes_real_parameters() -> None:
    description = CatalogService().describe("pca")

    assert description["name"] == "pca"
    assert [parameter["name"] for parameter in description["parameters"]] == [
        "n_components",
        "method",
        "impute_missing",
    ]
    assert description["parameters"][0]["required"] is False
    assert description["parameters"][0]["default"] is None


def test_parameter_signature_removes_all_declared_data_slots_and_varargs(monkeypatch) -> None:
    module = ModuleType("_paleoast_agent_signature_fixture")

    class Analyzer:
        def analyze(
            self,
            time: object,
            values: object,
            n_components: int = 2,
            *extra: object,
            **options: object,
        ) -> None:
            return None

    module.Analyzer = Analyzer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = AnalysisEntry(
        name="signature_fixture",
        module=module.__name__,
        class_name="Analyzer",
        method="analyze",
        category="general",
        description="Signature fixture",
        data_slots=("time", "values"),
    )

    signature = BuiltinAnalysisPlugin(entry).parameter_signature()

    assert list(signature.parameters) == ["n_components"]
    assert signature.parameters["n_components"].default == 2


def test_parameter_signature_removes_automatically_detected_data_slot() -> None:
    catalog = CatalogService()
    plugin = catalog.registry.get("pca")

    assert plugin is not None
    assert list(plugin.parameter_signature().parameters) == ["n_components", "method", "impute_missing"]


def test_catalog_rejects_unknown_analysis_with_typed_error() -> None:
    with pytest.raises(AgentError) as caught:
        CatalogService().describe("not_an_analysis")

    assert caught.value.code == "analysis_not_found"


def test_agent_package_has_no_direct_qt_or_gui_state_imports() -> None:
    for path in sorted((PROJECT_ROOT / "paleoast_agent").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "PyQt6", path
                    assert alias.name not in {"models.state_manager", "utils.event_bus"}, path
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert module.split(".")[0] != "PyQt6", path
                assert module not in {"models.state_manager", "utils.event_bus"}, path
                if module == "models":
                    assert all(alias.name != "state_manager" for alias in node.names), path
                if module == "utils":
                    assert all(alias.name != "event_bus" for alias in node.names), path


def test_catalog_describes_every_builtin_analysis() -> None:
    catalog = CatalogService()

    for name in catalog.registry.list_plugins():
        description = catalog.describe(name)
        assert description["name"] == name
        assert all(
            parameter["kind"] not in {"VAR_POSITIONAL", "VAR_KEYWORD"} for parameter in description["parameters"]
        )
