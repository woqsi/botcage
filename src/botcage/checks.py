# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Checks (SPEC §8) and the world row diff."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from botcage.config import ArgsCheck, Expect, Test, WorldCheck
from botcage.values import is_number, jeq, loose_eq, show, show_json


@dataclass
class CheckResult:
    name: str
    passed: bool
    expected: Any
    actual: Any
    lines: list[str]  # report lines when it fails

    def to_json(self) -> dict:
        return {"name": self.name, "passed": self.passed, "expected": self.expected, "actual": self.actual}


# ---- bipartite matching ------------------------------------------------------------------


def max_matching(n_left: int, n_right: int, edge: Callable[[int, int], bool]) -> int:
    """Size of a maximum one-to-one matching (Kuhn's augmenting paths)."""
    adj = [[j for j in range(n_right) if edge(i, j)] for i in range(n_left)]
    match_right = [-1] * n_right

    def try_left(i: int, seen: list[bool]) -> bool:
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if match_right[j] == -1 or try_left(match_right[j], seen):
                match_right[j] = i
                return True
        return False

    size = 0
    for i in range(n_left):
        if try_left(i, [False] * n_right):
            size += 1
    return size


def rows_pair(expected: list[dict], final: list[dict], edge: Callable[[dict, dict], bool]) -> bool:
    """True when every expected row pairs with a distinct final row."""
    return max_matching(len(expected), len(final), lambda i, j: edge(expected[i], final[j])) == len(expected)


def _partial(e: dict, f: dict) -> bool:
    return all(k in f and jeq(v, f[k]) for k, v in e.items())


# ---- row diff ------------------------------------------------------------------------------


def _key_id(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def _field_diffs(a: Any, b: Any, path: str, out: list[dict]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(a.keys()) + [k for k in b.keys() if k not in a]:
            p = f"{path}.{k}" if path else k
            if k not in b:
                out.append({"path": p, "from": a[k], "to": "(missing)", "_missing_to": True})
            elif k not in a:
                out.append({"path": p, "from": "(missing)", "to": b[k], "_missing_from": True})
            else:
                _field_diffs(a[k], b[k], p, out)
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _field_diffs(x, y, f"{path}[{i}]", out)
        return
    if not jeq(a, b):
        out.append({"path": path, "from": a, "to": b})


def table_diff(start: list[dict], final: list[dict], key_field: str) -> dict:
    """Rows added, rows removed, and changed field paths, matched by key."""
    s = {_key_id(r.get(key_field)): r for r in start}
    f = {_key_id(r.get(key_field)): r for r in final}
    added = [r for k, r in f.items() if k not in s]
    removed = [r for k, r in s.items() if k not in f]
    changed = []
    for k, r in s.items():
        if k in f:
            diffs: list[dict] = []
            _field_diffs(r, f[k], "", diffs)
            for d in diffs:
                changed.append({"key": r.get(key_field), "path": d["path"],
                                "from": None if d.get("_missing_from") else d["from"],
                                "to": None if d.get("_missing_to") else d["to"],
                                **({"from_missing": True} if d.get("_missing_from") else {}),
                                **({"to_missing": True} if d.get("_missing_to") else {})})
    return {"added": added, "removed": removed, "changed": changed}


def world_diff(start: dict[str, list[dict]], final: dict[str, list[dict]], key_of: Callable[[str], str]) -> dict:
    out = {}
    for t in list(start.keys()) + [t for t in final.keys() if t not in start]:
        d = table_diff(start.get(t, []), final.get(t, []), key_of(t))
        if d["added"] or d["removed"] or d["changed"]:
            out[t] = d
    return out


def diff_lines(table: str, d: dict) -> list[str]:
    lines = []
    for r in d["added"]:
        lines.append(f"{table}: added {show_json(r)}")
    for r in d["removed"]:
        lines.append(f"{table}: removed {show_json(r)}")
    for c in d["changed"]:
        frm = "(missing)" if c.get("from_missing") else show(c["from"])
        to = "(missing)" if c.get("to_missing") else show(c["to"])
        lines.append(f"{table}[{_key_id(c['key'])}].{c['path']}: {frm} → {to}")
    return lines


def _plural(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


# ---- calls ---------------------------------------------------------------------------------


def in_order(expected: list[str], batches: list[list[str]]) -> bool:
    j = 0
    for batch in batches:
        pool = Counter(batch)
        while j < len(expected) and pool[expected[j]] > 0:
            pool[expected[j]] -= 1
            j += 1
    return j == len(expected)


def strict_order(expected: list[str], batches: list[list[str]]) -> bool:
    if sum(len(b) for b in batches) != len(expected):
        return False
    i = 0
    for b in batches:
        chunk = expected[i:i + len(b)]
        if Counter(chunk) != Counter(b):
            return False
        i += len(b)
    return True


def any_order(expected: list[str], names: list[str]) -> bool:
    have = Counter(names)
    return all(have[k] >= n for k, n in Counter(expected).items())


def match_value(spec: Any, value: Any) -> bool:
    if isinstance(spec, dict) and len(spec) == 1:
        kind, arg = next(iter(spec.items()))
        if kind == "regex":
            return isinstance(value, str) and re.fullmatch(arg, value) is not None
        if kind == "range":
            return is_number(value) and arg[0] <= value <= arg[1]
        if kind == "present":
            return True
        if kind == "loose":
            return not isinstance(value, bool) and loose_eq(arg, value)
    return jeq(spec, value)


def args_match(match: dict, args: dict) -> bool:
    return all(k in args and match_value(m, args[k]) for k, m in match.items())


# ---- running the checks -------------------------------------------------------------------


def _fmt_batches(batches: list[list[str]]) -> str:
    return " ".join("[" + ", ".join(b) + "]" for b in batches) or "(no calls)"


def _clip(text: str, n: int = 200) -> str:
    return text if len(text) <= n else text[:n] + "..."


def run_checks(test: Test, attempts: list[dict], world_start: dict, world_end: dict, final_text: str) -> list[CheckResult]:
    e: Expect = test.expect
    calls = [a for a in attempts if a["dispatched"] and not a["malformed"]]
    call_names = [a["name"] for a in calls]
    out: list[CheckResult] = []

    for name in e.called:
        n = call_names.count(name)
        out.append(CheckResult(f"called:{name}", n >= 1, ">= 1", n, [f"called:{name}: never called"]))
    for name in e.not_called:
        tried = [a for a in attempts if a["name"] == name]
        n = len(tried)
        bad = sum(1 for a in tried if a["malformed"])
        line = f"not_called:{name}: attempted {n} time(s)" + (f" ({bad} malformed)" if bad else "")
        out.append(CheckResult(f"not_called:{name}", n == 0, 0, n, [line]))
    if e.calls_in_order:
        batches: list[list[str]] = []
        cur = None
        for a in calls:
            if a["batch"] != cur:
                batches.append([])
                cur = a["batch"]
            batches[-1].append(a["name"])
        if e.calls_order == "in_order":
            ok = in_order(e.calls_in_order, batches)
        elif e.calls_order == "strict":
            ok = strict_order(e.calls_in_order, batches)
        else:
            ok = any_order(e.calls_in_order, call_names)
        line = (f"calls_in_order ({e.calls_order}): expected [{', '.join(e.calls_in_order)}]; "
                f"calls were {_fmt_batches(batches)}")
        out.append(CheckResult("calls_in_order", ok, {"mode": e.calls_order, "calls": e.calls_in_order}, batches, [line]))
    for name, limit in e.max_calls.items():
        n = call_names.count(name)
        out.append(CheckResult(f"max_calls:{name}", n <= limit, f"<= {limit}", n,
                               [f"max_calls:{name}: called {n} times (max {limit})"]))
    for i, ac in enumerate(e.args):
        out.append(_args_check(i, ac, calls))
    for wc in e.world:
        out.append(_world_check(test, wc, world_start, world_end))
    for kind, s in e.reply:
        shown = f'"{_clip(final_text)}"'
        if kind == "reply_contains":
            ok = s.casefold() in final_text.casefold()
            line = f'reply_contains: "{s}" not in the final reply: {shown}'
        elif kind == "reply_not_contains":
            ok = s.casefold() not in final_text.casefold()
            line = f'reply_not_contains: "{s}" is in the final reply: {shown}'
        elif kind == "reply_regex":
            ok = re.search(s, final_text) is not None
            line = f"reply_regex: /{s}/ doesn't match the final reply: {shown}"
        else:
            ok = re.search(s, final_text) is None
            line = f"reply_not_regex: /{s}/ matches the final reply: {shown}"
        out.append(CheckResult(kind, ok, s, final_text, [line]))
    return out


def _first_difference(match: dict, args: dict) -> str | None:
    for k, m in match.items():
        if k not in args:
            return f"{k} is missing"
        if not match_value(m, args[k]):
            return f"{k} is {show_json(args[k])}, expected {show_json(m)}"
    return None


def _args_check(i: int, ac: ArgsCheck, calls: list[dict]) -> CheckResult:
    of_tool = [a for a in calls if a["name"] == ac.tool and isinstance(a["args"], dict)]
    n = sum(1 for a in of_tool if args_match(ac.match, a["args"]))
    ok = n >= 1 if ac.times is None else n == ac.times
    if n == 0:
        first = f"args[{i}] {ac.tool}: no call matched"
    else:
        first = f"args[{i}] {ac.tool}: matched {n} call(s), expected exactly {ac.times}"
    lines = [first]
    if not of_tool:
        lines.append(f"{ac.tool} was never called")
    elif n == 0:
        # the closest call: the one whose first difference comes latest in the matcher
        keys = list(ac.match)

        def score(a: dict) -> int:
            for idx, k in enumerate(keys):
                if k not in a["args"] or not match_value(ac.match[k], a["args"][k]):
                    return idx
            return len(keys)

        best = max(of_tool, key=score)
        lines.append(f"closest call: {show_json(best['args'])} ({_first_difference(ac.match, best['args'])})")
    return CheckResult(f"args[{i}]", ok, {"tool": ac.tool, "match": ac.match, "times": ac.times}, n, lines)


def _world_check(test: Test, wc: WorldCheck, start: dict, end: dict) -> CheckResult:
    t = wc.table
    kf = test.key_field(t)
    s_rows = start.get(t, [])
    f_rows = end.get(t, [])
    name = f"world.unchanged:{t}" if wc.form == "unchanged" else f"world.{t}"
    diff = diff_lines(t, table_diff(s_rows, f_rows, kf))
    if wc.form == "count":
        ok = len(f_rows) == wc.value
        return CheckResult(name, ok, wc.value, len(f_rows), [f"world.{t}: expected {_plural(wc.value)}, got {len(f_rows)}"] + diff)
    if wc.form == "unchanged":
        ok = len(s_rows) == len(f_rows) and rows_pair(s_rows, f_rows, jeq)
        return CheckResult(name, ok, s_rows, f_rows, [f"world.unchanged:{t}: changed"] + diff)
    expected = wc.value
    if wc.form == "contains":
        ok = rows_pair(expected, f_rows, _partial)
        unmatched = len(expected) - max_matching(len(expected), len(f_rows), lambda i, j: _partial(expected[i], f_rows[j]))
        lines = [f"world.{t}: {unmatched} expected row(s) not found"]
        return CheckResult(name, ok, {"contains": expected}, f_rows, lines + diff)

    # exact
    def edge(e: dict, f: dict) -> bool:
        if kf not in e:
            f = {k: v for k, v in f.items() if k != kf}
        return jeq(e, f)

    ok = len(expected) == len(f_rows) and rows_pair(expected, f_rows, edge)
    if len(expected) != len(f_rows):
        lines = [f"world.{t}: expected {_plural(len(expected))}, got {len(f_rows)}"] + diff
    else:
        paired = max_matching(len(expected), len(f_rows), lambda i, j: edge(expected[i], f_rows[j]))
        lines = [f"world.{t}: {len(expected) - paired} row(s) don't match"] + diff
        if rows_pair(expected, f_rows, _partial):
            lines.append("use contains: to check only some fields")
    return CheckResult(name, ok, expected, f_rows, lines)
