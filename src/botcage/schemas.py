# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Tool schema files (SPEC §5): detect the format, validate, convert to the test's provider."""

from __future__ import annotations

import copy
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any

from botcage.errors import LoadError
from botcage.values import strict_loads

NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
EMPTY_PARAMS = {"type": "object", "properties": {}}

FORMAT_LABEL = {"chat": "OpenAI Chat", "responses": "OpenAI Responses", "anthropic": "Anthropic"}
DEFAULT_PROVIDER = {"chat": "openai_chat", "responses": "openai_chat", "anthropic": "anthropic_messages"}
# 0.3 SPEC §4: the loader's default stays above; init writes provider: openai_responses for a Responses-format file.
INIT_PROVIDER = {"chat": "openai_chat", "responses": "openai_responses", "anthropic": "anthropic_messages"}


@dataclass
class ToolDef:
    name: str
    description: str | None
    parameters: dict | None  # None when the source left it out
    strict: Any = None
    original: dict = field(default_factory=dict)

    @property
    def properties(self) -> list[str]:
        p = (self.parameters or {}).get("properties")
        return list(p.keys()) if isinstance(p, dict) else []

    @property
    def required(self) -> list[str]:
        r = (self.parameters or {}).get("required")
        return [x for x in r if isinstance(x, str)] if isinstance(r, list) else []


@dataclass
class ToolSet:
    path: pathlib.Path
    format: str  # chat | responses | anthropic
    tools: list[ToolDef]

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def get(self, name: str) -> ToolDef | None:
        for t in self.tools:
            if t.name == name:
                return t
        return None

    def for_provider(self, provider: str) -> list[dict]:
        out = []
        for t in self.tools:
            if provider == "openai_chat":
                if self.format == "chat":
                    out.append(copy.deepcopy(t.original))
                    continue
                fn: dict = {"name": t.name}
                if t.description is not None:
                    fn["description"] = t.description
                fn["parameters"] = copy.deepcopy(t.parameters) if t.parameters is not None else dict(EMPTY_PARAMS)
                if t.strict is not None:
                    fn["strict"] = t.strict
                out.append({"type": "function", "function": fn})
            elif provider == "openai_responses":
                if self.format == "responses":  # 0.3 SPEC §4: sent verbatim
                    out.append(copy.deepcopy(t.original))
                    continue
                item_r: dict = {"type": "function", "name": t.name}
                if t.description is not None:
                    item_r["description"] = t.description
                item_r["parameters"] = copy.deepcopy(t.parameters) if t.parameters is not None else dict(EMPTY_PARAMS)
                if t.strict is not None:  # only when the source sets it
                    item_r["strict"] = t.strict
                out.append(item_r)
            else:
                if self.format == "anthropic":
                    out.append(copy.deepcopy(t.original))
                    continue
                item: dict = {"name": t.name}
                if t.description is not None:
                    item["description"] = t.description
                item["input_schema"] = copy.deepcopy(t.parameters) if t.parameters is not None else dict(EMPTY_PARAMS)
                out.append(item)
        return out


def _detect(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    if item.get("type") == "function" and isinstance(item.get("function"), dict):
        return "chat"
    if item.get("type") == "function" and "name" in item and "function" not in item:
        return "responses"
    if "input_schema" in item and item.get("type", "custom") == "custom":
        return "anthropic"
    return None


def load_tools(path: pathlib.Path) -> ToolSet:
    p = str(path)
    try:
        data = strict_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoadError("tools file not found", p) from None
    except (OSError, UnicodeDecodeError) as e:
        raise LoadError(f"can't read tools file: {e}", p) from None
    except ValueError as e:
        line = getattr(e, "lineno", None)
        raise LoadError(f"tools file is not valid JSON: {getattr(e, 'msg', e)}", p, line) from None
    if isinstance(data, dict) and set(data.keys()) == {"tools"}:
        data = data["tools"]
    if not isinstance(data, list):
        raise LoadError('tools file must hold a list of tools, or {"tools": [...]}', p)
    if not data:
        raise LoadError("no tools. botcage tests tool-calling bots, so it needs at least one.", p)
    fmt = None
    tools: list[ToolDef] = []
    seen: set[str] = set()
    for i, item in enumerate(data):
        f = _detect(item)
        if f is None:
            if isinstance(item, dict) and "type" in item and item.get("type") not in ("function", "custom"):
                label = item.get("name") or item.get("type")
                raise LoadError(f"item {i + 1} ({label}) is a built-in server tool. botcage can only fake function tools.", p)
            raise LoadError(f"item {i + 1} isn't a function tool in OpenAI Chat, OpenAI Responses or Anthropic format.", p)
        if fmt is None:
            fmt = f
        elif f != fmt:
            raise LoadError(f"item {i + 1} is in {FORMAT_LABEL[f]} format but item 1 is {FORMAT_LABEL[fmt]}. Use one format.", p)
        if f == "chat":
            fn = item["function"]
            name, desc, params, strict = fn.get("name"), fn.get("description"), fn.get("parameters"), fn.get("strict")
        elif f == "responses":
            name, desc = item.get("name"), item.get("description")
            params, strict = item.get("parameters"), item.get("strict")
        else:
            name, desc, params, strict = item.get("name"), item.get("description"), item.get("input_schema"), None
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise LoadError(f"item {i + 1}: tool names may use letters, digits, _ and -, up to 64 characters.", p)
        if name in seen:
            raise LoadError(f"two tools are named {name}.", p)
        if params is not None and not isinstance(params, dict):
            raise LoadError(f"item {i + 1} ({name}): the parameters schema must be an object.", p)
        seen.add(name)
        tools.append(ToolDef(name, desc if isinstance(desc, str) else None, params, strict, item))
    assert fmt is not None
    return ToolSet(path, fmt, tools)
