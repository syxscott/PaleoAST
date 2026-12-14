from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AgentError


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            raise AgentError("non_finite_value", "Infinite values cannot be stored in project JSON")
        return value
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            string_key = str(key)
            if string_key in converted:
                raise AgentError("key_collision", f"Mapping keys collide after string conversion: {string_key}")
            converted[string_key] = to_jsonable(item)
        return converted
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [to_jsonable(item) for item in value]
    raise AgentError("unsupported_type", f"Cannot serialize {type(value).__name__} as project JSON")


_NATIVE_SCALARS = (bool, int, float, str, type(None))
_POSITIVE_INFINITY = float("inf")
_NEGATIVE_INFINITY = float("-inf")


def _is_canonical_native(value: Any) -> bool:
    """True when ``value`` can go straight to ``json.dumps`` unchanged.

    ``to_jsonable`` already walks every node of the payload, and the walk is the
    expensive half for a large matrix: it rebuilds the whole nested list, so one
    800x800 matrix (~0.4 MB of JSON) peaked around 6x its own size before the
    string was even built.  Data that came back from ``json.loads`` is already
    canonical, so this cheaper read-only walk replaces the copying one instead of
    adding to it, and the peak drops to the encoded string.
    """

    if isinstance(value, _NATIVE_SCALARS):
        if isinstance(value, float):
            # NaN has to become null and infinities are rejected, so they cannot
            # take the shortcut even though json would otherwise emit them.
            return value == value and value != _POSITIVE_INFINITY and value != _NEGATIVE_INFINITY
        return True
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_canonical_native(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(_is_canonical_native(item) for item in value)
    return False


def dumps_canonical(value: Any) -> str:
    # Both branches produce the same text; the fast path just skips the copy.
    payload = value if _is_canonical_native(value) else to_jsonable(value)
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def loads_strict(text: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    def parse_finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"non-finite JSON number: {value}")
        return number

    try:
        return json.loads(text, parse_constant=reject_constant, parse_float=parse_finite_float)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AgentError("invalid_json", str(exc)) from exc
