from __future__ import annotations

import inspect
import types
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Union, get_args, get_origin


def annotation_schema(annotation: Any) -> dict[str, Any]:
    """Convert a supported Python annotation into a JSON Schema fragment."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Annotated:
        return annotation_schema(args[0])
    if origin in (Union, types.UnionType):
        return {"anyOf": [annotation_schema(item) for item in args]}
    if origin is Literal:
        return {"enum": list(args)}
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}

    if origin is tuple or annotation is tuple:
        if not args:
            return {"type": "array"}
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": annotation_schema(args[0])}
        return {
            "type": "array",
            "prefixItems": [annotation_schema(item) for item in args],
            "minItems": len(args),
            "maxItems": len(args),
        }

    if any(item is origin or item is annotation for item in (list, set, frozenset)):
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = annotation_schema(args[0])
        if any(item is origin or item is annotation for item in (set, frozenset)):
            schema["uniqueItems"] = True
        return schema

    if any(item is origin or item is annotation for item in (dict, Mapping)):
        schema = {"type": "object"}
        if len(args) == 2:
            schema["additionalProperties"] = annotation_schema(args[1])
        return schema

    if origin is Sequence or annotation is Sequence:
        schema = {"type": "array"}
        if args:
            schema["items"] = annotation_schema(args[0])
        return schema

    return {}


def signature_schema(signature: inspect.Signature) -> dict[str, Any]:
    """Convert an inspect signature into a strict object JSON Schema."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for parameter in signature.parameters.values():
        property_schema = annotation_schema(parameter.annotation)
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
        else:
            property_schema["default"] = parameter.default
        properties[parameter.name] = property_schema

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
