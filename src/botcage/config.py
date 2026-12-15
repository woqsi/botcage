# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Loading and validating test files (SPEC §4–§9.2). Every problem is a LoadError (exit 3)."""

from __future__ import annotations

import difflib
import json
import pathlib
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from botcage.errors import LoadError
from botcage.fakeops import DECLARATIVE, OPS, Fake, import_fresh, release, user_traceback
from botcage.schemas import DEFAULT_PROVIDER, ToolSet, load_tools
from botcage.values import is_number, non_json_path, strict_loads
from botcage.world import DEFAULT_KEY, valid_key
from botcage.yamlio import Doc, load_file

PROVIDERS = ("openai_chat", "anthropic_messages", "openai_responses")
KEY_ENV = {"openai_chat": "OPENAI_API_KEY", "anthropic_messages": "ANTHROPIC_API_KEY", "openai_responses": "OPENAI_API_KEY"}
DEFAULT_CLOCK = "2026-01-01T00:00:00Z"
DEFAULT_LIMITS = {"max_tool_rounds_per_turn": 8, "max_calls_per_run": 50}
RESERVED_PARAMS = ("model", "messages", "input", "system", "tools", "stream")
# 0.3 SPEC §2: what openai_responses reserves, each with its reason (PRODUCT.md §3.1).
RESPONSES_RESERVED = {
    "store": "botcage sends store: false itself, so transcripts stay complete. Remove it.",
    "include": 'botcage sends include: ["reasoning.encrypted_content"] itself, so the model\'s reasoning can be passed '
               "back. Remove it.",
    "previous_response_id": "botcage sends the whole conversation itself and keeps no state on OpenAI's side, so every "
                            "run is complete and repeatable. Remove it.",
    "conversation": "botcage sends the whole conversation itself and keeps no state on OpenAI's side. Remove it.",
    "prompt": "saved prompt templates live on OpenAI's side; botcage sends your system_prompt as instructions instead. "
              "Remove it.",
    "background": "botcage waits for each reply; background mode isn't supported. Remove it.",
    "instructions": "botcage sends your system_prompt as instructions. Set system_prompt instead.",
    "input": "botcage builds the conversation from turns. Remove it.",
    "messages": "botcage builds the conversation from turns. Remove it.",
    "system": "botcage sends your system_prompt as instructions on this provider. Set system_prompt instead.",
    "model": "set the model with model: (or --model in compare), not in params.",
    "tools": "botcage sets tools itself. Remove it from params.",
    "stream": "botcage doesn't stream replies. Remove it.",
}

TOP_KEYS = (
    "name", "provider", "model", "system_prompt", "tools", "world", "clock", "fakes", "turns", "expect",
    "repeat", "require", "limits", "script", "params", "description", "tags",
)
CONFIG_KEYS = ("provider", "model", "params", "limits", "pricing", "repeat", "require", "clock", "model_params")
EXPECT_KEYS = (
    "called", "not_called", "calls_in_order", "calls_order", "max_calls", "args", "world",
    "reply_contains", "reply_not_contains", "reply_regex", "reply_not_regex",
)
ORDER_MODES = ("in_order", "strict", "any_order")
MATCHERS = ("regex", "range", "present", "loose")
STEP_KEYS = ("text", "tool_calls", "http_error", "raw", "usage", "reasoning")


@dataclass
class ArgsCheck:
    tool: str
    match: dict
    times: int | None


@dataclass
class WorldCheck:
    table: str
    form: str  # exact | contains | count | unchanged
    value: Any = None


@dataclass
class Expect:
    called: list[str] = field(default_factory=list)
    not_called: list[str] = field(default_factory=list)
    calls_in_order: list[str] | None = None
    calls_order: str = "in_order"
    max_calls: dict[str, int] = field(default_factory=dict)
    args: list[ArgsCheck] = field(default_factory=list)
    world: list[WorldCheck] = field(default_factory=list)
    reply: list[tuple[str, str]] = field(default_factory=list)  # (check name, value)

    def count(self) -> int:
        return (
            len(self.called) + len(self.not_called) + (1 if self.calls_in_order else 0) + len(self.max_calls)
            + len(self.args) + len(self.world) + len(self.reply)
        )


@dataclass
class Test:
    file: pathlib.Path
    name: str
    provider: str
    model: str | None
    system: str | None
    toolset: ToolSet
    tables: dict[str, list[dict]]
    keys: dict[str, str]
    clock: str
    fakes: dict[str, Fake]
    turns: list[str]
    expect: Expect
    repeat: int
    require: Any  # "all" or a Fraction
    limits: dict[str, int]
    scripts: list[list[dict]] | None
    params: dict
    pricing: dict
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    base_params: dict | None = None  # the test's own params, before model_params (0.3 SPEC §5); None = params
    model_params: dict = field(default_factory=dict)  # botcage.yaml's model_params
    params_file: Any = None  # the file base_params came from (for error locations)
    config_file: Any = None  # the botcage.yaml this test used, if any
    free_text: dict = field(default_factory=dict)  # world _free_text: {table: [fields]} (0.4 SPEC §2.2)
    world_id: str = ""  # the world file (or the test file, for an inline world), for once-per-world notes

    @property
    def tool_names(self) -> list[str]:
        return self.toolset.names

    def key_field(self, table: str) -> str:
        return self.keys.get(table, DEFAULT_KEY)

    def required_passes(self, n: int) -> int:
        if self.require == "all":
            return n
        q = self.require * n
        return -((-q.numerator) // q.denominator)  # ceil, exactly

    def script_for(self, run_index: int) -> list[dict] | None:
        if self.scripts is None:
            return None
        return self.scripts[(run_index - 1) % len(self.scripts)]


def _rel(p: pathlib.Path) -> str:
    import os

    try:
        return os.path.relpath(p)
    except ValueError:
        return str(p)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def find_test_files(paths: list[str]) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for p in paths:
        path = pathlib.Path(p)
        if path.is_dir():
            found.extend(sorted(x for x in path.rglob("*.botcage.yaml") if x.is_file()))
        elif path.is_file():
            found.append(path)
        else:
            raise LoadError(f"no such file or folder: {p}")
    seen: set[pathlib.Path] = set()
    out = []
    for f in found:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


# ---- small validators ------------------------------------------------------------------


class _V:
    """Validation context for one YAML document."""

    def __init__(self, doc: Doc):
        self.doc = doc

    def err(self, msg: str, keys: tuple = ()) -> LoadError:
        return self.doc.error(msg, keys)

    @staticmethod
    def path(keys: tuple) -> str:
        out = ""
        for k in keys:
            out += f"[{k}]" if isinstance(k, int) else (f".{k}" if out else str(k))
        return out

    def mapping(self, v: Any, keys: tuple, allowed: tuple | None = None) -> dict:
        if not isinstance(v, dict):
            raise self.err(f"{self.path(keys)}: must be a mapping", keys)
        if allowed is not None:
            for k in v:
                if k not in allowed:
                    hint = difflib.get_close_matches(str(k), allowed, n=1)
                    extra = f". Did you mean {hint[0]}?" if hint else "."
                    p = self.path(keys + (k,))
                    raise self.err(f"{p}: unknown key{extra}", keys + (k,))
        return v

    def string(self, v: Any, keys: tuple, nonempty: bool = True) -> str:
        if not isinstance(v, str) or (nonempty and not v):
            raise self.err(f"{self.path(keys)}: must be a{' non-empty' if nonempty else ''} string", keys)
        return v

    def int_min(self, v: Any, keys: tuple, lo: int) -> int:
        if not isinstance(v, int) or isinstance(v, bool) or v < lo:
            raise self.err(f"{self.path(keys)}: must be an integer >= {lo}", keys)
        return v

    def str_list(self, v: Any, keys: tuple, nonempty: bool = False) -> list[str]:
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or (nonempty and not v):
            raise self.err(f"{self.path(keys)}: must be a{' non-empty' if nonempty else ''} list of strings", keys)
        return v


def _nearest_config(start: pathlib.Path) -> pathlib.Path | None:
    d = start.resolve()
    while True:
        c = d / "botcage.yaml"
        if c.is_file():
            return c
        if d.parent == d:
            return None
        d = d.parent


def _validate_require(v: _V, value: Any, keys: tuple) -> Any:
    if value == "all":
        return "all"
    if isinstance(value, dict):
        v.mapping(value, keys, ("min_pass_rate",))
        rate = value.get("min_pass_rate")
        if not is_number(rate) or not (0 < rate <= 1):
            raise v.err(f"{v.path(keys + ('min_pass_rate',))}: must be a number in (0, 1]", keys + ("min_pass_rate",))
        return Fraction(str(rate))
    raise v.err(f"{v.path(keys)}: must be `all` or {{min_pass_rate: <number in (0, 1]>}}", keys)


def _validate_limits(v: _V, value: Any, keys: tuple) -> dict:
    v.mapping(value, keys, tuple(DEFAULT_LIMITS))
    out = dict(DEFAULT_LIMITS)
    for k, x in value.items():
        out[k] = v.int_min(x, keys + (k,), 1)
    return out


def _validate_params(v: _V, value: Any, keys: tuple, provider: str | None = None) -> dict:
    """Reserved and wrong-API keys. Without a provider (botcage.yaml with no provider:), 0.1's reserved keys only."""
    v.mapping(value, keys)
    for k, msg in params_problems(provider, value):
        raise v.err(f"{v.path(keys + (k,))}: {msg}", keys + (k,))
    return value


def _validate_pricing(v: _V, value: Any, keys: tuple) -> dict:
    v.mapping(value, keys)
    for model, p in value.items():
        v.mapping(p, keys + (model,), ("input_per_mtok", "output_per_mtok"))
        for k in ("input_per_mtok", "output_per_mtok"):
            x = p.get(k)
            if not is_number(x) or x < 0:
                raise v.err(f"{v.path(keys + (model, k))}: must be a number >= 0", keys + (model, k))
    return value


def _validate_model_params(v: _V, value: Any, keys: tuple) -> dict:
    """Shape only. The keys are checked once merged, for the provider each run uses (0.3 SPEC §5)."""
    if not isinstance(value, dict):
        raise v.err("model_params: must map a model id to its params, like <model id>: {reasoning: {effort: low}}.", keys)
    for model, p in value.items():
        if not isinstance(model, str) or not model:
            raise v.err("model_params: must map a model id to its params, like <model id>: {reasoning: {effort: low}}.",
                        keys)
        if not isinstance(p, dict):
            raise v.err(f"model_params.{model}: must be a mapping of params, like {{reasoning: {{effort: low}}}}.",
                        keys + (model,))
        bad = non_json_path(p)
        if bad is not None:  # pragma: no cover - YAML already checked
            raise v.err(f"{v.path(keys + (model,))}: {bad} is not a JSON value", keys + (model,))
    return value


def model_params_key(model_params: dict, provider: str, model: str | None) -> str | None:
    """The model_params entry a run uses: the most specific match, provider:id before id (0.3 SPEC §5).

    Only that one entry applies. Layering id under provider:id would break the SPEC's own example: the openai_chat
    side would get both reasoning (from the id entry) and reasoning_effort, and reasoning is a wrong-API key there.
    """
    if not model:
        return None
    for key in (f"{provider}:{model}", model):
        if isinstance(model_params.get(key), dict):
            return key
    return None


def effective_params(params: dict, model_params: dict, provider: str, model: str | None) -> dict:
    """0.3 SPEC §5: the matching model_params entry, shallow-merged over the test's params."""
    out = dict(params)
    key = model_params_key(model_params, provider, model)
    if key is not None:
        out.update(model_params[key])
    return out


def _shown(x: Any) -> str:
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def params_problems(provider: str | None, params: dict) -> list[tuple[str, str]]:
    """(key, message) for each param the provider can't take: reserved keys (0.1 §9.1, 0.3 SPEC §2) and the other
    API's reasoning key. openai_chat and anthropic_messages keep 0.1's reserved keys and message."""
    out: list[tuple[str, str]] = []
    for k, x in params.items():
        if provider == "openai_responses":
            if k in RESPONSES_RESERVED:
                out.append((k, RESPONSES_RESERVED[k]))
            elif k == "reasoning_effort":
                out.append((k, f"openai_responses takes reasoning: {{effort: {_shown(x)}}}, not reasoning_effort."))
            continue
        if k in RESERVED_PARAMS:
            out.append((k, f"botcage sets {k} itself. Remove it from params."))
        elif provider == "openai_chat" and k == "reasoning":
            effort = x.get("effort") if isinstance(x, dict) else None
            shown = _shown(effort) if effort is not None else "<effort>"
            out.append((k, f"openai_chat takes reasoning_effort: {shown}, not reasoning: {{effort: …}}."))
    return out


def param_error(k: str, msg: str, model_params: dict, provider: str, model: str | None,
                params_file: Any, cfg_path: Any, side: str = "") -> LoadError:
    """Where a bad merged param came from (PRODUCT.md §3): the model_params entry, else the file that set params."""
    key = model_params_key(model_params, provider, model)
    if key is not None and k in model_params[key] and cfg_path:
        keys: tuple = ("model_params", key, k)
        where = cfg_path
    else:
        keys = ("params", k)
        where = params_file
    label = ".".join(str(x) for x in keys)
    text = f"{label}: {msg}" + (f" (side {side})" if side else "")
    try:
        return load_file(pathlib.Path(where)).error(text, keys)
    except LoadError:  # pragma: no cover - the file loaded a moment ago
        return LoadError(text, str(where))


def load_config(path: pathlib.Path) -> dict:
    doc = load_file(path)
    v = _V(doc)
    data = doc.data if doc.data is not None else {}
    v.mapping(data, (), CONFIG_KEYS)
    out: dict = {}
    if "provider" in data:
        if data["provider"] not in PROVIDERS:
            raise v.err(f"provider: must be one of {', '.join(PROVIDERS)}", ("provider",))
        out["provider"] = data["provider"]
    if "model" in data:
        out["model"] = v.string(data["model"], ("model",))
    if "params" in data:
        out["params"] = _validate_params(v, data["params"], ("params",), data.get("provider"))
    if "limits" in data:
        out["limits"] = _validate_limits(v, data["limits"], ("limits",))
    if "pricing" in data:
        out["pricing"] = _validate_pricing(v, data["pricing"], ("pricing",))
    if "model_params" in data:
        out["model_params"] = _validate_model_params(v, data["model_params"], ("model_params",))
    if "repeat" in data:
        out["repeat"] = v.int_min(data["repeat"], ("repeat",), 1)
    if "require" in data:
        out["require"] = _validate_require(v, data["require"], ("require",))
    if "clock" in data:
        out["clock"] = v.string(data["clock"], ("clock",))
    return out


# ---- world --------------------------------------------------------------------------------


def _load_world(v: _V, value: Any, base: pathlib.Path) -> tuple[dict, dict, dict]:
    keys0: tuple = ("world",)
    if isinstance(value, str):
        wpath = base / value
        wdoc = load_file(wpath)
        v = _V(wdoc)
        value = wdoc.data if wdoc.data is not None else {}
        keys0 = ()
    v.mapping(value, keys0)
    keymap: dict[str, str] = {}
    if "_keys" in value:
        km = v.mapping(value["_keys"], keys0 + ("_keys",))
        for t, kf in km.items():
            v.string(kf, keys0 + ("_keys", t))
            if t not in value or t == "_keys":
                raise v.err(f"{v.path(keys0 + ('_keys', t))}: there's no {t} table in the world. Add {t}: [] to the "
                            "world, or fix the name.", keys0 + ("_keys", t))
            keymap[t] = kf
    free_text: dict[str, list[str]] = {}
    if "_free_text" in value:  # 0.4 SPEC §2.2: tables are checked; fields can't be (tables often start empty)
        ft = value["_free_text"]
        fk = keys0 + ("_free_text",)
        if not isinstance(ft, dict):
            raise v.err(f"{v.path(fk)}: must map a table to a list of field names, like {{refunds: [reason]}}.", fk)
        for t, fields in ft.items():
            if t not in value or t in ("_keys", "_free_text"):
                raise v.err(f"{v.path(fk + (t,))}: there's no {t} table in the world. Add it ({t}: []) or fix the "
                            "name.", fk + (t,))
            if not isinstance(fields, list) or not all(isinstance(x, str) for x in fields):
                raise v.err(f"{v.path(fk + (t,))}: must be a list of field names, like [reason].", fk + (t,))
            free_text[t] = list(fields)
    tables: dict[str, list[dict]] = {}
    for t, rows in value.items():
        if t in ("_keys", "_free_text"):
            continue
        tk = keys0 + (t,)
        if not isinstance(rows, list):
            raise v.err(f"world table {t!r}: must be a list of rows (use [] for an empty table)", tk)
        kf = keymap.get(t, DEFAULT_KEY)
        seen: list = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise v.err(f"world table {t!r}, row {i}: must be a mapping", tk + (i,))
            if kf not in row:
                raise v.err(f"world table {t!r}, row {i}: has no key field {kf!r}", tk + (i,))
            key = row[kf]
            if not valid_key(key):
                raise v.err(f"world table {t!r}, row {i}: key {kf!r} must be a string or an integer", tk + (i, kf))
            for s in seen:
                if s == key and type(s) is type(key):
                    raise v.err(f"world table {t!r}: two rows have key {json.dumps(key)}", tk + (i, kf))
            seen.append(key)
        tables[t] = rows
    return tables, keymap, free_text


# ---- fakes --------------------------------------------------------------------------------


def _stub(tool: str) -> str:
    return f'{tool}: {{python: "fakes.py:{tool}"}}'


def _load_fakes(v: _V, value: Any, toolset: ToolSet, tables: dict, keymap: dict, base: pathlib.Path) -> dict[str, Fake]:
    v.mapping(value, ("fakes",))
    names = toolset.names
    out: dict[str, Fake] = {}
    for tool, spec in value.items():
        k = ("fakes", tool)
        if tool not in names:
            hint = difflib.get_close_matches(tool, names, n=1)
            extra = f" Did you mean {hint[0]}?" if hint else ""
            raise v.err(f"fakes.{tool}: there's no tool with this name in {toolset.path.name}.{extra}", k)
        if not isinstance(spec, dict):
            raise v.err(f"fakes.{tool}: must be a mapping such as {{read: <table>}} or {{python: \"fakes.py:{tool}\"}}", k)
        known = OPS + ("by", "where", "set", "const")
        for key in spec:
            if key not in known:
                hint = difflib.get_close_matches(str(key), known, n=1)
                extra = f". Did you mean {hint[0]}?" if hint else "."
                raise v.err(f'fakes.{tool}: unknown key "{key}"{extra}', k + (key,))
        ops = [o for o in OPS if o in spec]
        if len(ops) != 1:
            raise v.err(f"fakes.{tool}: needs exactly one of {', '.join(OPS)}", k)
        op = ops[0]
        allowed = {
            "read": ("read", "by", "where"),
            "append": ("append",),
            "update": ("update", "by", "set", "const"),
            "delete": ("delete", "by"),
            "error": ("error",),
            "python": ("python",),
        }[op]
        v.mapping(spec, k, allowed)
        fake = Fake(tool=tool, op=op)
        tooldef = toolset.get(tool)
        assert tooldef is not None
        props = tooldef.properties
        if op in DECLARATIVE:
            table = v.string(spec[op], k + (op,))
            if table not in tables:
                raise v.err(f"fakes.{tool}.{op}: there's no {table} table in the world. Add {table}: [] to the world, "
                            "or fix the name.", k + (op,))
            fake.table = table
            kf = keymap.get(table, DEFAULT_KEY)
            if op == "read" and "by" in spec and "where" in spec:
                raise v.err(f"fakes.{tool}: use either by or where, not both", k)
            if op in ("read", "update", "delete") and "where" not in spec:
                fake.by = v.string(spec["by"], k + ("by",)) if "by" in spec else kf
            if "where" in spec:
                fake.where = v.str_list(spec["where"], k + ("where",), nonempty=True)
            if "set" in spec:
                fake.set = v.str_list(spec["set"], k + ("set",))
                if kf in fake.set:
                    raise v.err(f"fakes.{tool}.set: {kf} is the key of {table} and can't be changed.", k + ("set",))
            if "const" in spec:
                fake.const = v.mapping(spec["const"], k + ("const",))
                if kf in fake.const:
                    raise v.err(f"fakes.{tool}.const: {kf} is the key of {table} and can't be changed.", k + ("const", kf))
            if props:
                used: list[tuple[str, str]] = []
                if fake.by is not None:
                    used.append((fake.by, "by"))
                used += [(a, "where") for a in (fake.where or [])]
                used += [(a, "set") for a in fake.set]
                for a, which in used:
                    if a not in props:
                        raise v.err(
                            f"fakes.{tool}.{which}: {a} is not an argument of {tool}. Its arguments are: {', '.join(props)}."
                            + (f" Set by: to the argument that holds the {table} key." if which == "by" and "by" not in spec
                               else ""),
                            k + ((which,) if which in spec else ()),
                        )
        elif op == "error":
            fake.message = v.string(spec["error"], k + ("error",), nonempty=False)
        else:
            ref = v.string(spec["python"], k + ("python",))
            if ":" not in ref:
                raise v.err(f'fakes.{tool}.python: must look like "fakes.py:function"', k + ("python",))
            fpath, fn = ref.rsplit(":", 1)
            if not fn.isidentifier():
                raise v.err(f"fakes.{tool}.python: {fn!r} isn't a Python function name", k + ("python",))
            pyfile = (base / fpath).resolve()
            if not pyfile.is_file():
                raise v.err(f"fakes.{tool}.python: {fpath} doesn't exist (paths are relative to this test file).",
                            k + ("python",))
            fake.py_file = pyfile
            fake.py_fn = fn
        out[tool] = fake
    missing = [t for t in names if t not in out]
    if missing:
        stubs = "\n".join("  " + _stub(t) for t in missing)
        has = "has" if len(missing) == 1 else "have"
        raise v.err(f"fakes: {', '.join(missing)} {has} no fake. Paste this under fakes:\n{stubs}", ("fakes",))
    # Python fakes: the module imports and the function exists.
    checked: dict[pathlib.Path, Any] = {}
    for tool, fake in out.items():
        if fake.op != "python":
            continue
        assert fake.py_file is not None
        if fake.py_file not in checked:
            try:
                mod = import_fresh(fake.py_file)
            except KeyboardInterrupt:
                raise
            except BaseException as e:
                line = getattr(e, "lineno", None) if isinstance(e, SyntaxError) else None
                frames = [x for x in user_traceback(e).splitlines() if x.strip().startswith("File ")]
                if line is None and frames:
                    m = re.search(r"line (\d+)", frames[-1])
                    line = int(m.group(1)) if m else None
                at = f" (line {line})" if line else ""
                raise v.err(f"fakes.{tool}: {fake.py_file.name} failed to import: {type(e).__name__}: {e}{at}",
                            ("fakes", tool, "python")) from None
            checked[fake.py_file] = mod
        mod = checked[fake.py_file]
        if not callable(getattr(mod, fake.py_fn or "", None)):
            raise v.err(f"fakes.{tool}: {fake.py_file.name} has no function {fake.py_fn}.", ("fakes", tool, "python"))
    for mod in checked.values():
        release(mod)
    return out


# ---- expect -------------------------------------------------------------------------------


def _is_matcher(x: Any) -> bool:
    return isinstance(x, dict) and len(x) == 1 and next(iter(x)) in MATCHERS


def _has_nested_matcher(x: Any) -> bool:
    if _is_matcher(x):
        return True
    if isinstance(x, dict):
        return any(_has_nested_matcher(y) for y in x.values())
    if isinstance(x, list):
        return any(_has_nested_matcher(y) for y in x)
    return False


def _validate_matcher(v: _V, m: dict, keys: tuple) -> None:
    kind, val = next(iter(m.items()))
    k = keys + (kind,)
    if kind == "regex":
        if not isinstance(val, str):
            raise v.err(f"{v.path(k)}: must be a string", k)
        try:
            re.compile(val)
        except re.error as e:
            raise v.err(f"{v.path(keys)}: not a valid regex: {e}", k) from None
    elif kind == "range":
        if not (isinstance(val, list) and len(val) == 2 and all(is_number(x) for x in val) and val[0] <= val[1]):
            raise v.err(f"{v.path(keys)}: range needs two numbers, smallest first, like [0, 40].", k)
    elif kind == "present":
        if val is not True:
            raise v.err(f"{v.path(k)}: must be true (to check a key is absent, there's no matcher in 0.1.0)", k)
    elif kind == "loose":
        if not (isinstance(val, str) or is_number(val)):
            raise v.err(f"{v.path(k)}: must be a string or a number", k)


def _load_expect(v: _V, value: Any, test_tools: list[str], tables: dict, tools_file: str = "the tools file") -> Expect:
    k0 = ("expect",)
    v.mapping(value, k0, EXPECT_KEYS)
    e = Expect()

    def tool_list(key: str) -> list[str]:
        lst = v.str_list(value[key], k0 + (key,))
        for i, name in enumerate(lst):
            if name not in test_tools:
                hint = difflib.get_close_matches(name, test_tools, n=1)
                extra = f" Did you mean {hint[0]}?" if hint else ""
                raise v.err(f"expect.{key}: {name} is not in {tools_file}.{extra}", k0 + (key, i))
        return lst

    if "called" in value:
        e.called = list(dict.fromkeys(tool_list("called")))
    if "not_called" in value:
        e.not_called = list(dict.fromkeys(tool_list("not_called")))
    both = set(e.called) & set(e.not_called)
    if both:
        raise v.err(f"expect: {sorted(both)[0]} is in both called and not_called.", k0 + ("not_called",))
    if "calls_in_order" in value:
        e.calls_in_order = tool_list("calls_in_order")
        if not e.calls_in_order:
            raise v.err("expect.calls_in_order: must list at least one tool", k0 + ("calls_in_order",))
    if "calls_order" in value:
        if value["calls_order"] not in ORDER_MODES:
            raise v.err(f"expect.calls_order: must be one of {', '.join(ORDER_MODES)}", k0 + ("calls_order",))
        if "calls_in_order" not in value:
            raise v.err("expect.calls_order: needs calls_in_order.", k0 + ("calls_order",))
        e.calls_order = value["calls_order"]
    if "max_calls" in value:
        mc = v.mapping(value["max_calls"], k0 + ("max_calls",))
        for name, n in mc.items():
            if name not in test_tools:
                hint = difflib.get_close_matches(name, test_tools, n=1)
                extra = f" Did you mean {hint[0]}?" if hint else ""
                raise v.err(f"expect.max_calls: {name} is not in {tools_file}.{extra}", k0 + ("max_calls", name))
            if isinstance(n, int) and not isinstance(n, bool) and n == 0:
                raise v.err(f"expect.max_calls.{name}: must be >= 1; for 0, use not_called", k0 + ("max_calls", name))
            e.max_calls[name] = v.int_min(n, k0 + ("max_calls", name), 1)
    if "args" in value:
        items = value["args"]
        if not isinstance(items, list):
            raise v.err("expect.args: must be a list of {tool, match, times}", k0 + ("args",))
        for i, item in enumerate(items):
            ki = k0 + ("args", i)
            v.mapping(item, ki, ("tool", "match", "times"))
            if "tool" not in item or "match" not in item:
                raise v.err(f"expect.args[{i}]: needs tool and match", ki)
            tool = v.string(item["tool"], ki + ("tool",))
            if tool not in test_tools:
                hint = difflib.get_close_matches(tool, test_tools, n=1)
                extra = f" Did you mean {hint[0]}?" if hint else ""
                raise v.err(f"expect.args[{i}].tool: {tool} is not in {tools_file}.{extra}", ki + ("tool",))
            match = v.mapping(item["match"], ki + ("match",))
            for mk, mv in match.items():
                if _is_matcher(mv):
                    _validate_matcher(v, mv, ki + ("match", mk))
                elif isinstance(mv, dict) and len(mv) == 1 and next(iter(mv)) == "any":
                    raise v.err(f"expect.args[{i}].match.{mk}: `any` is now `present: true`", ki + ("match", mk))
                elif _has_nested_matcher(mv):
                    raise v.err(
                        f"expect.args[{i}].match.{mk}: matchers work only on top-level arguments in 0.1.0", ki + ("match", mk)
                    )
            times = v.int_min(item["times"], ki + ("times",), 1) if "times" in item else None
            e.args.append(ArgsCheck(tool, match, times))
    if "world" in value:
        w = v.mapping(value["world"], k0 + ("world",))
        named: set[str] = set()

        def declared(t: str, keys: tuple) -> None:
            if t not in tables:
                hint = difflib.get_close_matches(t, list(tables), n=1)
                extra = f" Did you mean {hint[0]}?" if hint else ""
                where = "expect.world.unchanged" if keys[:3] == k0 + ("world", "unchanged") else f"expect.world.{t}"
                raise v.err(f"{where}: there's no {t} table in the world. Add {t}: [] to the world, or fix the name.{extra}",
                            keys)
            if t in named:
                raise v.err(f"expect.world: table {t!r} is checked twice; use one form per table", keys)
            named.add(t)

        for t, form in w.items():
            kt = k0 + ("world", t)
            if t == "unchanged":
                for i, name in enumerate(v.str_list(form, kt)):
                    declared(name, kt + (i,))
                    e.world.append(WorldCheck(name, "unchanged"))
                continue
            declared(t, kt)
            if isinstance(form, list):
                for i, row in enumerate(form):
                    if not isinstance(row, dict):
                        raise v.err(f"expect.world.{t}[{i}]: each row must be a mapping", kt + (i,))
                    if _has_nested_matcher(row):
                        raise v.err(f"expect.world.{t}[{i}]: world rows are literals; matchers aren't allowed in 0.1.0", kt + (i,))
                e.world.append(WorldCheck(t, "exact", form))
            elif isinstance(form, dict):
                v.mapping(form, kt, ("contains", "count"))
                if len(form) != 1:
                    raise v.err(f"expect.world.{t}: use one of a row list, {{contains: [...]}} or {{count: n}}", kt)
                if "contains" in form:
                    rows = form["contains"]
                    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                        raise v.err(f"expect.world.{t}.contains: must be a list of rows", kt + ("contains",))
                    if _has_nested_matcher(rows):
                        raise v.err(f"expect.world.{t}.contains: world rows are literals; matchers aren't allowed in 0.1.0",
                                    kt + ("contains",))
                    e.world.append(WorldCheck(t, "contains", rows))
                else:
                    e.world.append(WorldCheck(t, "count", v.int_min(form["count"], kt + ("count",), 0)))
            else:
                raise v.err(f"expect.world.{t}: use a row list, {{contains: [...]}} or {{count: n}}", kt)
    for key in ("reply_contains", "reply_not_contains", "reply_regex", "reply_not_regex"):
        if key in value:
            s = v.string(value[key], k0 + (key,), nonempty=False)
            if key.endswith("regex"):
                try:
                    re.compile(s)
                except re.error as err:
                    raise v.err(f"expect.{key}: not a valid regex: {err}", k0 + (key,)) from None
            e.reply.append((key, s))
    if e.count() == 0:
        raise v.err("expect: expect has no checks; add at least one", k0)
    return e


# ---- scripts ------------------------------------------------------------------------------


def _validate_steps(steps: Any, where: str, err) -> list[dict]:
    if not isinstance(steps, list):
        raise err(f"{where}: a script must be a list of steps")
    for i, step in enumerate(steps):
        w = f"{where}[{i}]"
        if not isinstance(step, dict):
            raise err(f"{w}: each step must be a mapping")
        for k in step:
            if k not in STEP_KEYS:
                hint = difflib.get_close_matches(str(k), STEP_KEYS, n=1)
                raise err(f"{w}.{k}: unknown key" + (f". Did you mean {hint[0]}?" if hint else "."))
        if "http_error" in step:
            if len(step) != 1:
                raise err(f"{w}: an http_error step can't hold other keys")
            code = step["http_error"]
            if not isinstance(code, int) or isinstance(code, bool) or not (400 <= code <= 599):
                raise err(f"{w}.http_error: must be an HTTP error status, 400-599")
        if "raw" in step:
            if set(step) - {"raw"}:
                raise err(f"{w}: a raw step can't hold other keys (put usage inside the raw body)")
            if not isinstance(step["raw"], dict):
                raise err(f"{w}.raw: must be a provider response body (a mapping)")
        if "text" in step and not isinstance(step["text"], str):
            raise err(f"{w}.text: must be a string")
        if "reasoning" in step and not isinstance(step["reasoning"], str):
            raise err(f"{w}.reasoning: must be a string (the reasoning summary)")
        if "usage" in step:
            u = step["usage"]
            if not isinstance(u, dict) or set(u) - {"input_tokens", "output_tokens"}:
                raise err(f"{w}.usage: must be {{input_tokens, output_tokens}}")
            for k2, x in u.items():
                if not isinstance(x, int) or isinstance(x, bool) or x < 0:
                    raise err(f"{w}.usage.{k2}: must be an integer >= 0")
        if "tool_calls" in step:
            calls = step["tool_calls"]
            if not isinstance(calls, list) or not calls:
                raise err(f"{w}.tool_calls: must be a non-empty list")
            for j, c in enumerate(calls):
                wc = f"{w}.tool_calls[{j}]"
                if not isinstance(c, dict):
                    raise err(f"{wc}: must be a mapping")
                for k2 in c:
                    if k2 not in ("name", "args", "args_raw", "id"):
                        raise err(f"{wc}.{k2}: unknown key")
                if not isinstance(c.get("name"), str) or not c["name"]:
                    raise err(f"{wc}.name: must be a non-empty string")
                if ("args" in c) == ("args_raw" in c):
                    raise err(f"{wc}: needs exactly one of args or args_raw")
                if "args" in c and not isinstance(c["args"], dict):
                    raise err(f"{wc}.args: must be a mapping (use args_raw for anything else)")
                if "args_raw" in c and not isinstance(c["args_raw"], str):
                    raise err(f"{wc}.args_raw: must be a string")
                if "id" in c and (not isinstance(c["id"], str) or not c["id"]):
                    raise err(f"{wc}.id: must be a non-empty string")
    return steps


def script_provider_problem(scripts: list[list[dict]], provider: str) -> tuple[str, tuple] | None:
    """0.3 SPEC §6: the reasoning step key is for openai_responses only. Returns (message, key path)."""
    if provider == "openai_responses":
        return None
    for j, steps in enumerate(scripts):
        for i, step in enumerate(steps):
            if "reasoning" in step:
                where: tuple = ("script", i) if len(scripts) == 1 else ("script", j, i)
                label = "script" + "".join(f"[{x}]" for x in where[1:])
                return (f"{label}.reasoning: only openai_responses scripts can hold reasoning; this test runs on "
                        f"{provider}.", where)
    return None


def _load_script_file(path: pathlib.Path) -> Any:
    try:
        return strict_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoadError("script file not found", str(path)) from None
    except (OSError, UnicodeDecodeError) as e:
        raise LoadError(f"can't read script file: {e}", str(path)) from None
    except ValueError as e:
        raise LoadError(f"script is not valid JSON: {getattr(e, 'msg', e)}", str(path), getattr(e, "lineno", None)) from None


def _load_scripts(v: _V, value: Any, base: pathlib.Path) -> list[list[dict]]:
    k = ("script",)

    def one(item: Any, where: str, keys: tuple) -> list[dict]:
        if isinstance(item, str):
            p = base / item
            data = _load_script_file(p)

            def ferr(msg: str) -> LoadError:
                return LoadError(msg, str(p))

            return _validate_steps(data, "script", ferr)

        def yerr(msg: str) -> LoadError:
            return v.err(msg, keys)

        return _validate_steps(item, where, yerr)

    if isinstance(value, str):
        return [one(value, "script", k)]
    if not isinstance(value, list) or not value:
        raise v.err("script: must be a path, a list of steps, or a list of those (one per repeat)", k)
    if all(isinstance(x, dict) for x in value):
        return [one(value, "script", k)]
    if all(isinstance(x, (str, list)) for x in value):
        return [one(x, f"script[{i}]", k + (i,)) for i, x in enumerate(value)]
    raise v.err("script: mixes steps with paths or lists; use a list of steps, or a list of scripts (one per repeat)", k)


# ---- the test file ------------------------------------------------------------------------


def load_test(path: pathlib.Path) -> Test:
    doc = load_file(path)
    v = _V(doc)
    data = doc.data
    if data is None:
        raise LoadError("the test file is empty", str(path))
    v.mapping(data, (), TOP_KEYS)
    base = path.parent
    for req in ("name", "tools", "fakes", "turns", "expect"):
        if req not in data:
            extra = f" Every tool in {data.get('tools', 'the tools file')} needs a fake." if req == "fakes" else ""
            raise v.err(f"{req}: required.{extra}")

    cfg_path = _nearest_config(base)
    cfg = load_config(cfg_path) if cfg_path else {}
    merged: dict = dict(cfg)
    for key in ("provider", "model", "params", "limits", "repeat", "require", "clock"):
        if key in data:
            merged[key] = data[key]

    name = v.string(data["name"], ("name",))
    toolset = load_tools(base / v.string(data["tools"], ("tools",)))

    provider = merged.get("provider", DEFAULT_PROVIDER[toolset.format])
    if provider not in PROVIDERS:
        raise v.err(f"provider: must be one of {', '.join(PROVIDERS)}", ("provider",))
    model = merged.get("model")
    if model is not None and "model" in data:
        v.string(model, ("model",))

    system = None
    if "system_prompt" in data:
        sp = v.string(data["system_prompt"], ("system_prompt",), nonempty=False)
        if sp.endswith((".md", ".txt")):
            sp_path = base / sp
            if not sp_path.is_file():
                raise v.err(f"system_prompt: {sp} doesn't exist (paths are relative to this test file).", ("system_prompt",))
            try:
                system = sp_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as e:
                raise v.err(f"system_prompt: can't read {sp}: {e}", ("system_prompt",)) from None
        else:
            system = sp

    tables, keymap, free_text = _load_world(v, data.get("world", {}), base)
    world_v = data.get("world", {})
    world_id = str((base / world_v).resolve()) if isinstance(world_v, str) else str(path.resolve())

    clock = merged.get("clock", DEFAULT_CLOCK)
    if "clock" in data:
        v.string(clock, ("clock",))

    fakes = _load_fakes(v, data["fakes"], toolset, tables, keymap, base)

    turns_v = data["turns"]
    if not isinstance(turns_v, list) or not turns_v:
        raise v.err("turns: must be a list of 1 or more {user: \"...\"}", ("turns",))
    turns = []
    for i, t in enumerate(turns_v):
        v.mapping(t, ("turns", i), ("user",))
        if "user" not in t:
            raise v.err(f"turns[{i}]: needs user", ("turns", i))
        turns.append(v.string(t["user"], ("turns", i, "user"), nonempty=False))

    expect = _load_expect(v, data["expect"], toolset.names, tables, toolset.path.name)

    repeat = v.int_min(merged["repeat"], ("repeat",), 1) if "repeat" in data else merged.get("repeat", 1)
    require = _validate_require(v, data["require"], ("require",)) if "require" in data else merged.get("require", "all")
    limits = _validate_limits(v, data["limits"], ("limits",)) if "limits" in data else merged.get("limits", dict(DEFAULT_LIMITS))
    params = _validate_params(v, data["params"], ("params",), provider) if "params" in data else merged.get("params", {})
    scripts = _load_scripts(v, data["script"], base) if "script" in data else None
    if scripts is not None:
        problem = script_provider_problem(scripts, provider)
        if problem:
            raise v.err(problem[0], ("script",))
    model_params = cfg.get("model_params", {})
    base_params = params
    params_file = path if "params" in data else cfg_path
    params = effective_params(base_params, model_params, provider, model)
    for k, msg in params_problems(provider, params):
        raise param_error(k, msg, model_params, provider, model, params_file, cfg_path)

    description = v.string(data["description"], ("description",), nonempty=False) if "description" in data else None
    tags = v.str_list(data["tags"], ("tags",)) if "tags" in data else []

    bad = non_json_path(params)
    if bad is not None:  # pragma: no cover - YAML already checked
        raise v.err(f"params: {bad} is not a JSON value", ("params",))

    return Test(
        file=path, name=name, provider=provider, model=model, system=system, toolset=toolset, tables=tables,
        keys=keymap, free_text=free_text, world_id=world_id, clock=clock, fakes=fakes, turns=turns, expect=expect,
        repeat=repeat, require=require,
        limits=limits, scripts=scripts, params=params, pricing=cfg.get("pricing", {}),
        description=description, tags=tags, base_params=base_params, model_params=model_params,
        params_file=params_file, config_file=cfg_path,
    )


def load_tests(paths: list[str]) -> tuple[list[Test], list[LoadError]]:
    """Load and validate every test. Returns (tests, errors); any error means exit 3."""
    errors: list[LoadError] = []
    try:
        files = find_test_files(paths)
    except LoadError as e:
        return [], [e]
    if not files:
        return [], [LoadError(f"no tests found in {', '.join(paths)}\nTest files end in .botcage.yaml.")]
    tests: list[Test] = []
    for f in files:
        try:
            tests.append(load_test(f))
        except LoadError as e:
            if e.file is None:
                e.file = str(f)
            errors.append(e)
    by_name: dict[str, Test] = {}
    by_slug: dict[str, Test] = {}
    for t in tests:
        if t.name in by_name:
            errors.append(LoadError(f'name: "{t.name}" is also used by {_rel(by_name[t.name].file)}. Test names must be '
                                    "unique.", str(t.file)))
            continue
        by_name[t.name] = t
        s = slug(t.name)
        if not s:
            errors.append(LoadError(f"test name {t.name!r} needs at least one letter or digit", str(t.file)))
        elif s in by_slug:
            errors.append(LoadError(
                f'name: "{by_slug[s].name}" and "{t.name}" would write the same transcript file. Rename one test.',
                str(t.file)))
        else:
            by_slug[s] = t
    return tests, errors
