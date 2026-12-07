# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Strict YAML 1.2 loading (SPEC §4): JSON types only, duplicate keys invalid, errors with lines."""

from __future__ import annotations

import pathlib
import re
from typing import Any

from botcage.errors import LoadError
from botcage.values import non_json_path


def _yaml(typ: str):
    from ruamel.yaml import YAML

    y = YAML(typ=typ, pure=True)
    y.allow_duplicate_keys = False
    return y


class Doc:
    """A loaded YAML file: its data, plus a way to find the line of a key path."""

    def __init__(self, path: pathlib.Path, text: str, data: Any):
        self.path = path
        self.text = text
        self.data = data
        self._rt: Any = None
        self._rt_loaded = False

    def line_of(self, keys: tuple) -> int | None:
        """The 1-based line of a key path like ("expect", "world", "refunds"), best effort."""
        if not self._rt_loaded:
            self._rt_loaded = True
            try:
                self._rt = _yaml("rt").load(self.text)
            except Exception:
                self._rt = None
        node = self._rt
        line = None
        for k in keys:
            try:
                lc = getattr(node, "lc", None)
                if isinstance(k, int):
                    if lc is not None:
                        line = lc.item(k)[0] + 1
                    node = node[k]
                else:
                    if lc is not None and k in node:
                        line = lc.key(k)[0] + 1
                    node = node[k]
            except Exception:
                break
        return line

    def error(self, message: str, keys: tuple = ()) -> LoadError:
        return LoadError(message, str(self.path), self.line_of(keys) if keys else None)


def _split_path(path: str) -> tuple:
    out: list = []
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["):
            out.append(int(part[1:-1]))
        else:
            out.append(part)
    return tuple(out)


def load_text(text: str, path: pathlib.Path) -> Doc:
    try:
        data = _yaml("safe").load(text)
    except Exception as e:  # ruamel raises many types; all are invalid files
        mark = getattr(e, "problem_mark", None) or getattr(e, "context_mark", None)
        line = mark.line + 1 if mark is not None else None
        msg = str(getattr(e, "problem", None) or e).strip().splitlines()[0]
        if type(e).__name__ == "DuplicateKeyError":
            msg = "duplicate key: " + msg.replace("found duplicate key", "").strip(' "')
        raise LoadError(f"not valid YAML: {msg}", str(path), line) from None
    doc = Doc(path, text, data)
    bad = non_json_path(data)
    if bad is not None:
        keys = _split_path(bad)
        raise doc.error(f"{bad}: {_describe(_value_at(data, keys))}", keys)
    return doc


def _value_at(data: Any, keys: tuple) -> Any:
    node = data
    for k in keys:
        try:
            node = node[k]
        except Exception:
            return _MISSING
    return node


_MISSING = object()


def _describe(v: Any) -> str:
    import datetime
    import math

    if isinstance(v, datetime.datetime):
        text = v.isoformat().replace("+00:00", "Z")
        return f'this is a date, not a string; quote it: "{text}"'
    if isinstance(v, datetime.date):
        return f'this is a date, not a string; quote it: "{v.isoformat()}"'
    if isinstance(v, float) and math.isnan(v):
        return ".nan isn't allowed. Use a number."
    if isinstance(v, float) and math.isinf(v):
        return f"{'-' if v < 0 else ''}.inf isn't allowed. Use a number."
    if isinstance(v, (set, frozenset)):
        return "this is a set, not a list; write it as a list: [a, b]"
    if v is _MISSING:
        return "keys must be strings; quote it"
    return f"this isn't a JSON value ({type(v).__name__}); quote it"


def load_file(path: pathlib.Path) -> Doc:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise LoadError("file not found", str(path)) from None
    except (OSError, UnicodeDecodeError) as e:
        raise LoadError(f"can't read file: {e}", str(path)) from None
    return load_text(text, path)
