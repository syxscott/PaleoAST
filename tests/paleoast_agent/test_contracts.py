from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Union

import pytest

from paleoast_agent.contracts import annotation_schema, signature_schema


class UnsupportedAnnotation:
    pass


class UncomparableMeta(type):
    def __eq__(cls, other: object) -> bool:
        raise AssertionError("unknown annotations must not be compared")


class UncomparableAnnotation(metaclass=UncomparableMeta):
    pass


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (None, {"type": "null"}),
        (type(None), {"type": "null"}),
        (bool, {"type": "boolean"}),
        (int, {"type": "integer"}),
        (float, {"type": "number"}),
        (str, {"type": "string"}),
    ],
)
def test_annotation_schema_supports_primitives(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    "annotation",
    [Any, UnsupportedAnnotation, UncomparableAnnotation, "int", inspect.Parameter.empty],
)
def test_annotation_schema_returns_empty_schema_for_unknown_annotations(annotation: Any) -> None:
    assert annotation_schema(annotation) == {}


def test_annotation_schema_unwraps_annotated_metadata() -> None:
    annotation = Annotated[list[Annotated[int, "positive"]], "metadata"]

    assert annotation_schema(annotation) == {"type": "array", "items": {"type": "integer"}}


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Union[int, str], {"anyOf": [{"type": "integer"}, {"type": "string"}]}),
        (int | None, {"anyOf": [{"type": "integer"}, {"type": "null"}]}),
        (Union[None, float], {"anyOf": [{"type": "null"}, {"type": "number"}]}),
    ],
)
def test_annotation_schema_supports_unions(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Literal["small", "large"], {"enum": ["small", "large"]}),
        (Literal[1, 2], {"enum": [1, 2]}),
        (Literal[True], {"enum": [True]}),
    ],
)
def test_annotation_schema_supports_literals(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (list[int], {"type": "array", "items": {"type": "integer"}}),
        (list, {"type": "array"}),
        (set[str], {"type": "array", "items": {"type": "string"}, "uniqueItems": True}),
        (set, {"type": "array", "uniqueItems": True}),
        (frozenset[float], {"type": "array", "items": {"type": "number"}, "uniqueItems": True}),
        (frozenset, {"type": "array", "uniqueItems": True}),
    ],
)
def test_annotation_schema_supports_array_annotations(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (
            tuple[int, str],
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "minItems": 2,
                "maxItems": 2,
            },
        ),
        (tuple[int, ...], {"type": "array", "items": {"type": "integer"}}),
        (tuple, {"type": "array"}),
    ],
)
def test_annotation_schema_supports_tuples(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (dict[str, int], {"type": "object", "additionalProperties": {"type": "integer"}}),
        (dict, {"type": "object"}),
        (Mapping[str, bool], {"type": "object", "additionalProperties": {"type": "boolean"}}),
        (Mapping, {"type": "object"}),
    ],
)
def test_annotation_schema_supports_mappings(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Sequence[int], {"type": "array", "items": {"type": "integer"}}),
        (Sequence, {"type": "array"}),
    ],
)
def test_annotation_schema_supports_sequences(annotation: Any, expected: dict[str, Any]) -> None:
    assert annotation_schema(annotation) == expected


def test_signature_schema_builds_strict_object_schema() -> None:
    signature = inspect.Signature(
        [
            inspect.Parameter("count", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=int),
            inspect.Parameter(
                "label",
                inspect.Parameter.KEYWORD_ONLY,
                default="sample",
                annotation=str,
            ),
            inspect.Parameter("enabled", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=bool | None),
            inspect.Parameter(
                "payload",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=dict[str, list[int]],
            ),
            inspect.Parameter("extra", inspect.Parameter.KEYWORD_ONLY, annotation=UnsupportedAnnotation),
        ]
    )

    schema = signature_schema(signature)

    assert schema == {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "label": {"type": "string", "default": "sample"},
            "enabled": {
                "anyOf": [{"type": "boolean"}, {"type": "null"}],
                "default": None,
            },
            "payload": {
                "type": "object",
                "additionalProperties": {"type": "array", "items": {"type": "integer"}},
            },
            "extra": {},
        },
        "required": ["count", "payload", "extra"],
        "additionalProperties": False,
    }
    assert json.dumps(schema)


@pytest.mark.parametrize("default", [None, False, 0, "", [], {}])
def test_signature_schema_treats_falsey_defaults_as_optional(default: Any) -> None:
    signature = inspect.Signature(
        [inspect.Parameter("value", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=default, annotation=Any)]
    )

    schema = signature_schema(signature)

    assert schema["required"] == []
    assert schema["properties"]["value"] == {"default": default}


def test_signature_schema_handles_empty_signature() -> None:
    assert signature_schema(inspect.Signature()) == {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
