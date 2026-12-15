# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Fakes (SPEC §7): five declarative operations, error, and Python functions."""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import json
import os
import pathlib
import sys
import threading
import traceback
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from botcage.errors import ToolError, WorldMisuse
from botcage.world import World

DECLARATIVE = ("read", "append", "update", "delete")
OPS = DECLARATIVE + ("error", "python")

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_module_counter = itertools.count(1)


@dataclass
class Fake:
    tool: str
    op: str  # read | append | update | delete | error | python
    table: str | None = None
    by: str | None = None  # argument name
    where: list[str] | None = None
    set: list[str] = field(default_factory=list)
    const: dict = field(default_factory=dict)
    message: str | None = None
    py_file: pathlib.Path | None = None
    py_fn: str | None = None

    def needed_args(self) -> list[str]:
        if self.op == "read":
            return list(self.where) if self.where is not None else [self.by or ""]
        if self.op == "update":
            return [self.by or ""] + list(self.set)
        if self.op == "delete":
            return [self.by or ""]
        return []


class FakeCrash(Exception):
    """A bug in a fake: the run ends as errored/fake_crashed."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.message = message
        self.detail = detail


class BindError(Exception):
    """The arguments don't fit the Python fake's signature: a malformed call."""


_IMPORT_LOCK = threading.RLock()  # 0.4 SPEC §3: sys.path is process-wide, so imports go one at a time


def import_fresh(path: pathlib.Path) -> ModuleType:
    """Import a fakes module under a new, unique name, with its folder on sys.path during the import."""
    with _IMPORT_LOCK:
        return _import_fresh(path)


def _import_fresh(path: pathlib.Path) -> ModuleType:
    name = f"_botcage_fakes_{next(_module_counter)}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"can't import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    folder = str(path.parent)
    sys.path.insert(0, folder)
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        try:
            sys.path.remove(folder)
        except ValueError:
            pass
    return mod


def release(mod: ModuleType) -> None:
    sys.modules.pop(mod.__name__, None)


def _user_frames(exc: BaseException) -> list:
    return [f for f in traceback.extract_tb(exc.__traceback__) if not os.path.abspath(f.filename).startswith(_PKG_DIR)]


def where(exc: BaseException) -> str:
    """" (fakes.py, line 3)" for the last user frame, or ""."""
    frames = _user_frames(exc)
    if not frames:
        return ""
    return f" ({os.path.basename(frames[-1].filename)}, line {frames[-1].lineno})"


def crash_message(tool: str, what: str) -> str:
    return f"your fake {tool} crashed: {what}. This is a bug in the fake, not the model."


def user_traceback(exc: BaseException) -> str:
    """The traceback without botcage's own frames, so it points at the user's line."""
    frames = _user_frames(exc)
    lines = ["Traceback (most recent call last):\n"] + traceback.format_list(frames)
    lines += traceback.format_exception_only(type(exc), exc)
    return "".join(lines).rstrip()


class Modules:
    """The fakes modules of one run, imported fresh on first use."""

    def __init__(self) -> None:
        self._mods: dict[pathlib.Path, ModuleType] = {}

    def function(self, fake: Fake):
        assert fake.py_file is not None and fake.py_fn is not None
        mod = self._mods.get(fake.py_file)
        if mod is None:
            try:
                mod = import_fresh(fake.py_file)
            except KeyboardInterrupt:
                raise
            except BaseException as e:
                raise FakeCrash(crash_message(fake.tool, f"{fake.py_file.name} failed to import: {type(e).__name__}: {e}"
                                              f"{where(e)}"), user_traceback(e)) from None
            self._mods[fake.py_file] = mod
        fn = getattr(mod, fake.py_fn, None)
        if not callable(fn):
            raise FakeCrash(crash_message(fake.tool, f"{fake.py_file.name} has no function {fake.py_fn}"))
        return fn

    def close(self) -> None:
        for m in self._mods.values():
            release(m)
        self._mods.clear()


def bind(fake: Fake, args: dict, world: World, modules: Modules) -> inspect.BoundArguments | None:
    """For Python fakes: bind the arguments first. A failure is a malformed call (SPEC §7)."""
    if fake.op != "python":
        return None
    fn = modules.function(fake)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    try:
        return sig.bind(world, **args)
    except TypeError as e:
        raise BindError(str(e)) from None


def _arg(args: dict, name: str) -> Any:
    if name not in args:
        raise ToolError(f"missing argument {name}")
    return args[name]


def dispatch(fake: Fake, args: dict, world: World, modules: Modules, bound: inspect.BoundArguments | None) -> Any:
    """Run a fake. Returns the result for the model; raises ToolError, or FakeCrash for a fake bug."""
    try:
        if fake.op == "read":
            assert fake.table is not None
            if fake.where is not None:
                eq = {a: _arg(args, a) for a in fake.where}
                return {"rows": world.find_where(fake.table, eq)}
            return world.get(fake.table, _arg(args, fake.by or world.key_field(fake.table)))
        if fake.op == "append":
            assert fake.table is not None
            return world.append(fake.table, dict(args))
        if fake.op == "update":
            assert fake.table is not None
            key = _arg(args, fake.by or world.key_field(fake.table))
            fields = {a: _arg(args, a) for a in fake.set}
            fields.update(fake.const)
            return world.update_fields(fake.table, key, fields)
        if fake.op == "delete":
            assert fake.table is not None
            return {"deleted": world.delete(fake.table, _arg(args, fake.by or world.key_field(fake.table)))}
        if fake.op == "error":
            raise ToolError(fake.message or "")
    except WorldMisuse as e:
        raise FakeCrash(crash_message(fake.tool, str(e))) from None

    # python
    fn = modules.function(fake)
    try:
        if bound is not None:
            value = fn(*bound.args, **bound.kwargs)
        else:
            value = fn(world, **args)
    except ToolError:
        raise
    except KeyboardInterrupt:
        raise
    except WorldMisuse as e:
        raise FakeCrash(crash_message(fake.tool, f"{e}{where(e)}"), user_traceback(e)) from None
    except NotImplementedError as e:
        if str(e) == f"write a fake for {fake.tool}":
            raise FakeCrash(f"{fake.tool} still has the stub that init wrote. Write it in fakes.py, or replace it with a "
                            "one-line fake in the test file.", user_traceback(e)) from None
        raise FakeCrash(crash_message(fake.tool, f"NotImplementedError: {e}{where(e)}"), user_traceback(e)) from None
    except BaseException as e:  # SystemExit included: a bug in a fake must never look like model behaviour
        raise FakeCrash(crash_message(fake.tool, f"{type(e).__name__}: {e}{where(e)}"), user_traceback(e)) from None
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise FakeCrash(crash_message(fake.tool, f"it returned a value that isn't JSON ({e})")) from None
