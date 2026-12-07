# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""JSON values: the one equality rule (SPEC §6), strict parsing, and display helpers."""

from __future__ import annotations

import json
import math
import re
from typing import Any

# The JSON number grammar (RFC 8259), used by the `loose` matcher (SPEC §8.1).
NUMERIC_STRING = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_INT_STRING = re.compile(r"-?(?:0|[1-9][0-9]*)")


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def jeq(a: Any, b: Any) -> bool:
    """Value equality: strict JSON types, except ints and floats compare numerically.

    true is not 1, "123" is not 123, null is not a missing key, objects compare by keys
    and values, lists compare in order.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if is_number(a) and is_number(b):
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(jeq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(jeq(x, y) for x, y in zip(a, b))
    return False


def non_json_path(v: Any, path: str = "") -> str | None:
    """Return the path of the first value that isn't a JSON type (or is NaN/Infinity), else None."""
    if v is None or isinstance(v, (bool, str)):
        return None
    if isinstance(v, int):
        return None
    if isinstance(v, float):
        return None if math.isfinite(v) else path or "(value)"
    if isinstance(v, list):
        for i, x in enumerate(v):
            p = non_json_path(x, f"{path}[{i}]")
            if p is not None:
                return p
        return None
    if isinstance(v, dict):
        for k, x in v.items():
            if not isinstance(k, str):
                return f"{path}.{k!r}" if path else repr(k)
            p = non_json_path(x, f"{path}.{k}" if path else k)
            if p is not None:
                return p
        return None
    return path or "(value)"


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def strict_loads(text: str) -> Any:
    """json.loads under RFC 8259: NaN and Infinity are errors."""
    return json.loads(text, parse_constant=_reject_constant)


def dumps_result(v: Any) -> str:
    """How a tool result is sent to the model (SPEC §9.1)."""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)


def numeric_value(v: Any) -> int | float | None:
    """For `loose`: a number, or a numeric string as a number. Bools are never converted."""
    if is_number(v):
        return v
    if isinstance(v, str) and NUMERIC_STRING.fullmatch(v):
        if _INT_STRING.fullmatch(v):
            return int(v)
        return float(v)
    return None


def loose_eq(expected: Any, actual: Any) -> bool:
    a = numeric_value(expected)
    b = numeric_value(actual)
    if a is not None and b is not None:
        return a == b
    if isinstance(expected, str) and isinstance(actual, str):
        return expected == actual
    return False


def show(v: Any) -> str:
    """Short display of a value for reports: strings bare, everything else as JSON."""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(v)


def show_json(v: Any) -> str:
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(v)
