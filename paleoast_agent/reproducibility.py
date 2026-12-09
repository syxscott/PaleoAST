from __future__ import annotations

import hashlib
import inspect
import platform
import sysconfig
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any

from .jsoncodec import dumps_canonical
from .paths import atomic_write_text

_REQUIRED_DEPENDENCIES = (
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "PyQt6",
    "mcp",
    "sklearn",
    "statsmodels",
    "networkx",
)
_DISTRIBUTION_ALIASES = {"sklearn": "scikit-learn"}


def _distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_fingerprint(extra_packages: Iterable[str] = ()) -> dict[str, Any]:
    """Return stable runtime and package-version metadata for a run."""
    dependencies = {
        name: _distribution_version(_DISTRIBUTION_ALIASES.get(name, name))
        for name in (*_REQUIRED_DEPENDENCIES, *extra_packages)
    }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "paleoast": _distribution_version("paleoast"),
        "dependencies": dependencies,
    }


def export_environment_lock(destination: str | Path) -> dict[str, Any]:
    """Write a deterministic JSON lock of exact installed distribution versions.

    Environment variables are deliberately excluded so the lock cannot leak
    credentials or machine-specific configuration.
    """

    distributions = sorted(
        {
            (distribution.metadata["Name"], distribution.version)
            for distribution in metadata.distributions()
            if distribution.metadata["Name"] and distribution.version
        },
        key=lambda item: (item[0].casefold(), item[0], item[1]),
    )
    lock: dict[str, Any] = {
        "format": "paleoast_environment_lock_v1",
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "distributions": [{"name": name, "version": version} for name, version in distributions],
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, dumps_canonical(lock))
    return lock


def _external_source_roots() -> tuple[Path, ...]:
    paths = sysconfig.get_paths()
    return tuple(Path(paths[key]).resolve() for key in ("stdlib", "platstdlib", "purelib", "platlib") if paths.get(key))


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_SOURCE_ROOTS = _external_source_roots()


def _local_source_path(source_file: str | None) -> Path | None:
    if not source_file:
        return None
    try:
        path = Path(source_file).resolve()
    except OSError:
        return None
    if path.suffix not in {".py", ".pyw"}:
        return None
    if path.is_relative_to(_PROJECT_ROOT):
        return path
    if any(path.is_relative_to(root) for root in _EXTERNAL_SOURCE_ROOTS):
        return None
    return path


def _local_dependency_sources(analyze: Any, *, exclude: Path) -> list[tuple[str, bytes]]:
    sources: dict[Path, tuple[str, bytes]] = {}
    seen_paths: set[Path] = set()
    seen_functions: set[int] = set()
    seen_classes: set[int] = set()
    seen_modules: set[int] = set()

    def add_source(source_file: str | None, module_name: str) -> bool:
        path = _local_source_path(source_file)
        if path is None:
            return False
        if path != exclude and path not in seen_paths:
            try:
                source = path.read_bytes()
            except OSError:
                return False
            seen_paths.add(path)
            sources[path] = (module_name, source)
        return True

    def visit_function(function: Any) -> None:
        if not inspect.isfunction(function) or id(function) in seen_functions:
            return
        seen_functions.add(id(function))
        module_name = str(getattr(function, "__module__", ""))
        try:
            source_file = inspect.getsourcefile(function)
        except (OSError, TypeError):
            return
        if not add_source(source_file, module_name):
            return
        visit_namespace(function.__globals__, function.__code__.co_names)
        wrapped = getattr(function, "__wrapped__", None)
        if wrapped is not None and wrapped is not function:
            visit_callable(wrapped)

    def visit_class(cls: Any) -> None:
        if not inspect.isclass(cls) or id(cls) in seen_classes:
            return
        seen_classes.add(id(cls))
        module_name = str(getattr(cls, "__module__", ""))
        try:
            source_file = inspect.getsourcefile(cls)
        except (OSError, TypeError):
            return
        if not add_source(source_file, module_name):
            return
        for value in vars(cls).values():
            if isinstance(value, (staticmethod, classmethod)):
                value = value.__func__
            if inspect.isfunction(value):
                visit_function(value)
            elif inspect.isclass(value):
                visit_class(value)

    def visit_module(module: Any) -> None:
        if not isinstance(module, ModuleType) or id(module) in seen_modules:
            return
        seen_modules.add(id(module))
        module_name = str(getattr(module, "__name__", ""))
        if not add_source(getattr(module, "__file__", None), module_name):
            return
        for value in tuple(vars(module).values()):
            if isinstance(value, ModuleType):
                visit_module(value)
            elif inspect.isfunction(value) and getattr(value, "__module__", None) == module_name:
                visit_function(value)
            elif inspect.isclass(value) and getattr(value, "__module__", None) == module_name:
                visit_class(value)

    def visit_namespace(namespace: dict[str, Any], names: Iterable[str]) -> None:
        for name in sorted(set(names)):
            value = namespace.get(name)
            if isinstance(value, ModuleType):
                visit_module(value)
            elif inspect.isfunction(value):
                visit_function(value)
            elif inspect.isclass(value):
                visit_class(value)
            elif inspect.ismethod(value):
                visit_function(value.__func__)

    def visit_callable(value: Any) -> None:
        if inspect.ismethod(value):
            visit_function(value.__func__)
        elif inspect.isfunction(value):
            visit_function(value)
        elif inspect.isclass(value):
            visit_class(value)
        else:
            visit_function(type(value).__call__)

    visit_callable(analyze)
    return sorted(sources.values(), key=lambda item: item[0])


def _analyze_source_sha256(plugin: Any) -> str | None:
    analyze = getattr(plugin, "analyze", None)
    if not callable(analyze):
        return None
    try:
        source_file = inspect.getsourcefile(analyze)
        if source_file is None:
            return None
        module_path = Path(source_file).resolve()
        module_source = module_path.read_bytes()
    except Exception:
        return None
    try:
        lines, start = inspect.findsource(analyze)
        callable_source = "".join(inspect.getblock(lines[start:])).encode("utf-8")
    except Exception:
        callable_source = b""
    digest = hashlib.sha256(module_source + b"\0" + callable_source)
    for module_name, source in _local_dependency_sources(analyze, exclude=module_path):
        digest.update(module_name.encode("utf-8") + b"\0" + len(source).to_bytes(8, "big") + source)
    return digest.hexdigest()


def plugin_fingerprint(plugin: Any) -> dict[str, Any]:
    """Return plugin identity, metadata, and a best-effort source hash."""
    plugin_type = plugin if isinstance(plugin, type) else type(plugin)
    return {
        "module": getattr(plugin_type, "__module__", None),
        "qualname": getattr(plugin_type, "__qualname__", None),
        "source_sha256": _analyze_source_sha256(plugin),
        "category": getattr(plugin, "category", None),
        "description": getattr(plugin, "description", None),
    }
