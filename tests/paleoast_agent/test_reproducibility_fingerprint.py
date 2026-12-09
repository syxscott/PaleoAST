from __future__ import annotations

import hashlib
import inspect
import json
import platform
import sys
from functools import wraps
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from paleoast_agent.reproducibility import environment_fingerprint, plugin_fingerprint

REQUIRED_DEPENDENCIES = {
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "PyQt6",
    "mcp",
    "sklearn",
    "statsmodels",
    "networkx",
}


def distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def plugin_source_sha256(analyze) -> str:
    source_file = inspect.getsourcefile(analyze)
    assert source_file is not None
    module_source = Path(source_file).read_bytes()
    lines, start = inspect.findsource(analyze)
    callable_source = "".join(inspect.getblock(lines[start:])).encode("utf-8")
    return hashlib.sha256(module_source + b"\0" + callable_source).hexdigest()


def test_environment_fingerprint_reports_runtime_and_required_dependencies() -> None:
    fingerprint = environment_fingerprint()

    assert set(fingerprint) == {"python", "platform", "machine", "paleoast", "dependencies"}
    assert fingerprint["python"] == platform.python_version()
    assert fingerprint["platform"] == platform.platform()
    assert fingerprint["machine"] == platform.machine()
    assert fingerprint["paleoast"] == distribution_version("paleoast")
    assert set(fingerprint["dependencies"]) >= REQUIRED_DEPENDENCIES
    assert fingerprint["dependencies"]["sklearn"] == distribution_version("scikit-learn")
    assert all(version is None or isinstance(version, str) for version in fingerprint["dependencies"].values())


def test_environment_fingerprint_includes_extra_packages_and_missing_versions() -> None:
    missing = "_paleoast_dependency_that_does_not_exist"
    extra_packages = (name for name in ("packaging", missing))

    fingerprint = environment_fingerprint(extra_packages)

    assert fingerprint["dependencies"]["packaging"] == distribution_version("packaging")
    assert fingerprint["dependencies"][missing] is None


def test_environment_fingerprint_does_not_record_environment_variables(monkeypatch) -> None:
    secret = "paleoast-fingerprint-secret"
    monkeypatch.setenv("PALEOAST_FINGERPRINT_SECRET", secret)

    assert secret not in json.dumps(environment_fingerprint(), sort_keys=True)


def test_plugin_fingerprint_identifies_plugin_and_hashes_defining_module_source() -> None:
    class DemoPlugin:
        category = "test"
        description = "Demo plugin"

        def analyze(self, data, **kwargs):
            return data

    fingerprint = plugin_fingerprint(DemoPlugin())

    assert fingerprint == {
        "module": DemoPlugin.__module__,
        "qualname": DemoPlugin.__qualname__,
        "source_sha256": plugin_source_sha256(DemoPlugin().analyze),
        "category": "test",
        "description": "Demo plugin",
    }


def test_plugin_fingerprint_hashes_the_analyze_defining_module_source(tmp_path: Path) -> None:
    source_path = tmp_path / "analyze_source.py"
    source_path.write_text("def analyze(data, **kwargs):\n    return data\n", encoding="utf-8")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec"), namespace)

    class DemoPlugin:
        category = "test"
        description = "Demo plugin"

    plugin = DemoPlugin()
    plugin.analyze = namespace["analyze"]

    fingerprint = plugin_fingerprint(plugin)

    assert fingerprint["module"] == DemoPlugin.__module__
    assert fingerprint["qualname"] == DemoPlugin.__qualname__
    assert fingerprint["source_sha256"] == plugin_source_sha256(plugin.analyze)


def _add_one(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs) + 1

    return wrapper


def _add_two(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs) + 2

    return wrapper


def test_plugin_fingerprint_distinguishes_wrapper_source_constants() -> None:
    class DemoPlugin:
        category = "test"
        description = "Wrapped plugin"

        def analyze(self, data, **kwargs):
            return data

    first = DemoPlugin()
    second = DemoPlugin()
    first.analyze = _add_one(DemoPlugin().analyze)
    second.analyze = _add_two(DemoPlugin().analyze)

    assert first.analyze(0) == 1
    assert second.analyze(0) == 2
    first_fingerprint = plugin_fingerprint(first)
    second_fingerprint = plugin_fingerprint(second)

    assert first_fingerprint["source_sha256"] != second_fingerprint["source_sha256"]
    assert first_fingerprint["source_sha256"] == plugin_source_sha256(first.analyze)
    assert second_fingerprint["source_sha256"] == plugin_source_sha256(second.analyze)


def test_plugin_fingerprint_tracks_wrapper_constant_source_changes(tmp_path: Path) -> None:
    wrapper_path = tmp_path / "wrapper_source.py"
    wrapper_template = """from functools import wraps

def make_wrapper():
    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs) + {constant}
        return wrapper
    return decorate
"""

    class DemoPlugin:
        category = "test"
        description = "Wrapped plugin"

        def analyze(self, data, **kwargs):
            return data

    wrapper_path.write_text(wrapper_template.format(constant=3), encoding="utf-8")
    namespace: dict[str, object] = {}
    exec(compile(wrapper_path.read_text(encoding="utf-8"), str(wrapper_path), "exec"), namespace)
    first = DemoPlugin()
    first.analyze = namespace["make_wrapper"]()(DemoPlugin().analyze)
    first_hash = plugin_fingerprint(first)["source_sha256"]

    wrapper_path.write_text(wrapper_template.format(constant=4), encoding="utf-8")
    namespace = {}
    exec(compile(wrapper_path.read_text(encoding="utf-8"), str(wrapper_path), "exec"), namespace)
    second = DemoPlugin()
    second.analyze = namespace["make_wrapper"]()(DemoPlugin().analyze)

    assert first.analyze(0) == 3
    assert second.analyze(0) == 4
    assert len(first_hash) == 64
    assert plugin_fingerprint(second)["source_sha256"] != first_hash


def test_plugin_fingerprint_tracks_helper_changes_in_defining_module(tmp_path: Path) -> None:
    source_path = tmp_path / "plugin_source.py"
    source_template = """def helper(value):
    return value + {constant}

def analyze(data, **kwargs):
    return helper(data)
"""

    class DemoPlugin:
        category = "test"
        description = "Helper plugin"

    def load_plugin(constant: int):
        source_path.write_text(source_template.format(constant=constant), encoding="utf-8")
        namespace: dict[str, object] = {}
        exec(compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec"), namespace)
        plugin = DemoPlugin()
        plugin.analyze = namespace["analyze"]
        return plugin

    first = load_plugin(3)
    first_hash = plugin_fingerprint(first)["source_sha256"]
    second = load_plugin(4)

    assert first.analyze(0) == 3
    assert second.analyze(0) == 4
    assert plugin_fingerprint(second)["source_sha256"] != first_hash


def test_plugin_fingerprint_tracks_cross_module_helper_changes(tmp_path: Path, monkeypatch) -> None:
    helper_path = tmp_path / "helper_mod.py"
    plugin_path = tmp_path / "probe_plugin.py"
    helper_template = "def helper(value):\n    return value + {constant}\n"
    plugin_source = "from helper_mod import helper\n\ndef analyze(data, **kwargs):\n    return helper(data)\n"
    plugin_path.write_text(plugin_source, encoding="utf-8")

    class DemoPlugin:
        category = "test"
        description = "Cross-module helper plugin"

    def load_helper(constant: int) -> None:
        helper_path.write_text(helper_template.format(constant=constant), encoding="utf-8")
        module = ModuleType("helper_mod")
        module.__file__ = str(helper_path)
        exec(compile(helper_path.read_text(encoding="utf-8"), str(helper_path), "exec"), module.__dict__)
        monkeypatch.setitem(sys.modules, "helper_mod", module)

    def load_plugin():
        namespace: dict[str, object] = {"__name__": "probe_plugin", "__file__": str(plugin_path)}
        exec(compile(plugin_path.read_text(encoding="utf-8"), str(plugin_path), "exec"), namespace)
        plugin = DemoPlugin()
        plugin.analyze = namespace["analyze"]
        return plugin

    load_helper(3)
    first = load_plugin()
    first_hash = plugin_fingerprint(first)["source_sha256"]
    load_helper(4)
    second = load_plugin()

    assert first.analyze(0) == 3
    assert second.analyze(0) == 4
    assert plugin_fingerprint(second)["source_sha256"] != first_hash


@pytest.mark.parametrize("analyze", [len, None])
def test_plugin_fingerprint_returns_none_when_analyze_source_is_unavailable(analyze) -> None:
    plugin = SimpleNamespace(category="test", description="No source", analyze=analyze)

    fingerprint = plugin_fingerprint(plugin)

    assert fingerprint["source_sha256"] is None
    assert fingerprint["category"] == "test"
    assert fingerprint["description"] == "No source"
