# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`botcage init` (SPEC §12): a starter world, fakes and test from your tool schemas."""

from __future__ import annotations

import keyword
import os
import pathlib
import sys

from botcage.errors import LoadError
from botcage.schemas import DEFAULT_PROVIDER, load_tools

GUESSES = (
    (("get_", "list_", "find_"), "read"),
    (("create_", "add_"), "append"),
    (("update_", "cancel_"), "update"),
    (("delete_",), "delete"),
)


def py_name(tool: str) -> str:
    """A Python function name for a tool: `-` becomes `_`, and keywords get a `_` suffix."""
    name = tool.replace("-", "_")
    if not name.isidentifier():
        name = "_" + name
    if keyword.iskeyword(name):
        name += "_"
    return name


def guess(tool: str, args: list[str]) -> str | None:
    """A commented one-line fake guessed from the tool name's prefix. Never used silently."""
    by = args[0] if args else "id"
    name = py_name(tool)
    for prefixes, op in GUESSES:
        if not name.startswith(prefixes):
            continue
        if op == "read":
            if name.startswith("list_") and args:
                return f"{tool}: {{read: <table>, where: [{', '.join(args)}]}}"
            return f"{tool}: {{read: <table>, by: {by}}}"
        if op == "append":
            return f"{tool}: {{append: <table>}}"
        if op == "update":
            rest = ", ".join(args[1:])
            return f"{tool}: {{update: <table>, by: {by}" + (f", set: [{rest}]" if rest else "") + "}"
        return f"{tool}: {{delete: <table>, by: {by}}}"
    return None


def _ident_ok(a: str) -> bool:
    return a.isidentifier() and not keyword.iskeyword(a) and a != "world"


def _params(tool) -> str:
    args = [a for a in tool.properties if _ident_ok(a)]
    required = set(tool.required)
    parts = ["world"]
    parts += [a for a in args if a in required]
    parts += [f"{a}=None" for a in args if a not in required]
    if len(args) != len(tool.properties):
        parts.append("**args")
    return ", ".join(parts)


def fakes_py(toolset) -> str:
    out = [
        '"""Fakes for botcage: each function gets the world, plus the tool call\'s arguments.',
        "",
        "Read and write the world with world.get, find, append, update and delete.",
        'Raise ToolError to send an error back to the model."""',
        "",
        "from botcage import ToolError  # noqa: F401",
        "",
    ]
    for t in toolset.tools:
        g = guess(t.name, t.properties)
        out.append("")
        if g:
            out.append("# Guess from the name: a one-line fake in the test file could be")
            out.append(f"#   {g}")
            out.append("# If that fits, use it and delete this function.")
        else:
            out.append('# No guess from the name. See "Fakes" in the README.')
        out.append(f"def {py_name(t.name)}({_params(t)}):")
        out.append(f'    raise NotImplementedError("write a fake for {t.name}")')
        out.append("")
    return "\n".join(out)


WORLD_YAML = """\
# The world: tables of rows. Each row is keyed by `id`, unless _keys names another field.
# Every run starts from a fresh copy. To add a table:
#
# orders:
#   - {id: "123", status: delivered, total: 40}
# refunds: []
# _keys: {orders: id}
{}
"""


def _example_args(tool) -> str:
    """The tool's first required field with a placeholder value, for the commented script example."""
    if not tool.required:
        return ""
    name = tool.required[0]
    key = name if name.replace("_", "").replace("-", "").isalnum() else f'"{name}"'
    return f'{key}: "1"'


def example_yaml(toolset, provider: str, tools_ref: str) -> str:
    first = toolset.tools[0]
    lines = [
        "name: example",
        f"provider: {provider}",
        "# model: <your model id>           # needed to call a live model",
        'system_prompt: "You are a helpful assistant."',
        f"tools: {tools_ref}",
        "world: world.yaml",
        "",
        "fakes:",
    ]
    for t in toolset.tools:
        lines.append(f'  {t.name}: {{python: "fakes.py:{py_name(t.name)}"}}')
    lines += [
        "",
        "turns:",
        '  - user: "Hello"',
        "",
        "expect: {}",
        "  # Add at least one check. For example:",
        "  # world:",
        '  #   refunds: [{order_id: "123", amount: 40}]',
        f"  # not_called: [{first.name}]",
        "",
        "# A scripted model, for free CI. Each step is one model reply:",
        "# script:",
        f"#   - tool_calls: [{{name: {first.name}, args: {{{_example_args(first)}}}}}]",
        '#   - text: "Done."',
        "",
    ]
    return "\n".join(lines)


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def cmd_init(args) -> int:
    tools_path = pathlib.Path(args.tools)
    try:
        toolset = load_tools(tools_path)
    except LoadError as e:
        print(f"botcage: {e}", file=sys.stderr)
        print("botcage: 1 problem; nothing ran.", file=sys.stderr)
        return 3
    provider = args.provider or DEFAULT_PROVIDER[toolset.format]
    out = pathlib.Path(args.out)
    names = ("world.yaml", "fakes.py", "example.botcage.yaml")
    existing = [n for n in names if (out / n).exists()]
    if existing:
        verb = "already exists" if len(existing) == 1 else "already exist"
        print(f"botcage init: {_and(existing)} {verb}; nothing was written. Move them, or use --out DIR.", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    try:
        tools_ref = os.path.relpath(tools_path.resolve(), out.resolve())
    except ValueError:
        tools_ref = str(tools_path.resolve())
    files = {
        "world.yaml": WORLD_YAML,
        "fakes.py": fakes_py(toolset),
        "example.botcage.yaml": example_yaml(toolset, provider, tools_ref),
    }
    for n, text in files.items():
        (out / n).write_text(text, encoding="utf-8")
    n = len(toolset.tools)
    print(f"Wrote world.yaml, fakes.py and example.botcage.yaml for {n} tool{'s' if n != 1 else ''} ({provider}).")
    print()
    print("Next:")
    print("  1. Write the fakes. fakes.py has a stub per tool, with a one-line guess above each.")
    print("  2. Add a check under expect in example.botcage.yaml.")
    print("  3. Run botcage validate, then botcage check.")
    return 0
