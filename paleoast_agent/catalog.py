from __future__ import annotations

import inspect
from typing import Any

from plugins import get_plugin_registry, register_builtin_analyses

from .errors import AgentError
from .jsoncodec import to_jsonable


class CatalogService:
    def __init__(self) -> None:
        register_builtin_analyses()
        self.registry = get_plugin_registry()

    def list(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "category": self.registry.get(name).category,
                "description": self.registry.get(name).description,
            }
            for name in sorted(self.registry.list_plugins())
        ]

    def describe(self, name: str) -> dict[str, Any]:
        plugin = self.registry.get(name)
        if plugin is None:
            raise AgentError("analysis_not_found", f"Unknown analysis: {name}")
        signature = plugin.parameter_signature()
        return {
            "name": name,
            "category": plugin.category,
            "description": plugin.description,
            "parameters": [
                {
                    "name": parameter.name,
                    "kind": parameter.kind.name,
                    "required": parameter.default is inspect.Parameter.empty,
                    "default": None if parameter.default is inspect.Parameter.empty else to_jsonable(parameter.default),
                    "annotation": str(parameter.annotation),
                }
                for parameter in signature.parameters.values()
            ],
        }
