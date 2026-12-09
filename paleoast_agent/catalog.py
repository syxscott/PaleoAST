from __future__ import annotations

import inspect
from typing import Any

from plugins import get_plugin_registry, register_builtin_analyses
from plugins.base import data_slot_names

from .contracts import signature_schema
from .errors import AgentError
from .jsoncodec import to_jsonable


def plugin_parameter_signature(plugin: Any) -> inspect.Signature:
    """Return a plugin signature, falling back to its bound analyze method."""
    signature_method = getattr(plugin, "parameter_signature", None)
    if callable(signature_method):
        return signature_method()
    signature = inspect.signature(plugin.analyze)
    data_slots = set(data_slot_names(signature))
    if not data_slots:
        first_positional = next(
            (
                name
                for name, parameter in signature.parameters.items()
                if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ),
            None,
        )
        if first_positional is not None:
            data_slots.add(first_positional)
    parameters = [
        parameter
        for name, parameter in signature.parameters.items()
        if name != "self"
        and name not in data_slots
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    return signature.replace(parameters=parameters)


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
        signature = plugin_parameter_signature(plugin)
        schema = signature_schema(signature)
        for property_schema in schema.get("properties", {}).values():
            if "default" in property_schema:
                property_schema["default"] = to_jsonable(property_schema["default"])
        return {
            "name": name,
            "category": plugin.category,
            "description": plugin.description,
            "schema": schema,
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
