# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`botcage compare` (0.2 SPEC): run the same tests on two sides, plus an A/A, and label what changed.

Every run is a normal 0.1 run: compare builds an overridden copy of each Test and calls run_once.
Nothing in the 0.1 engine changes.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from botcage import compare_stats as st
from botcage.compare_features import (
    COLLAPSE_OVER,
    WORLD_KINDS,
    FieldChange,
    call_features,
    check_features,
    sort_key,
    world_features,
)
from botcage.config import (
    KEY_ENV,
    PROVIDERS,
    Test,
    _validate_steps,
    effective_params,
    load_tests,
    param_error,
    params_problems,
    script_provider_problem,
    slug,
)
from botcage.engine import RunResult, model_source, run_cost, run_once
from botcage.errors import LoadError
from botcage.values import strict_loads

SIDE_KEYS = ("A", "B", "A_prime")
OUTCOMES = ("completed", "unknown_tool", "turn_limit", "errored", "cost_cap", "skipped")
UNFINISHED = ("cost_cap", "skipped")
_4XX = re.compile(r"^HTTP (\d{3}) from ")


# ---- sides --------------------------------------------------------------------------------------


@dataclass
class Side:
    name: str  # "A" or "B"
    value: str  # the CLI value, used as the column name
    axis: str  # model | prompt
    kind: str  # live | scripted | prompt
    provider: str | None = None
    model: str | None = None
    script_path: pathlib.Path | None = None
    prompt_text: str | None = None

    @property
    def label(self) -> str:
        if self.axis == "prompt":
            return pathlib.Path(self.value).name
        return self.value


_SHORTENED = ("openai_chat:", "anthropic_messages:", "openai_responses:")


def _short(side: Side) -> str:
    if side.axis == "model" and side.kind == "live" and side.value.startswith(_SHORTENED):
        return side.value.split(":", 1)[1]
    return side.label


def parse_side(name: str, value: str, axis: str) -> Side:
    if axis == "prompt":
        p = pathlib.Path(value)
        if not p.is_file():
            raise LoadError(f"--prompt {value}: file not found (paths are relative to the current folder).")
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise LoadError(f"--prompt {value}: can't read it: {e}") from None
        return Side(name, value, axis, "prompt", prompt_text=text)
    if not value:
        raise LoadError("--model needs a value.")
    if value.startswith("scripted:"):
        path = pathlib.Path(value[len("scripted:"):])
        if not str(path) or not path.exists():
            raise LoadError(f"--model {value}: no such file or folder (paths are relative to the current folder).")
        return Side(name, value, axis, "scripted", script_path=path)
    for prov in PROVIDERS:
        if value.startswith(prov + ":"):
            model = value[len(prov) + 1:]
            if not model:
                raise LoadError(f"--model {value}: give a model id after {prov}:")
            return Side(name, value, axis, "live", provider=prov, model=model)
    return Side(name, value, axis, "live", model=value)


def _load_script_value(path: pathlib.Path) -> list[list[dict]]:
    try:
        data = strict_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoadError("script file not found", str(path)) from None
    except (OSError, UnicodeDecodeError) as e:
        raise LoadError(f"can't read script file: {e}", str(path)) from None
    except ValueError as e:
        raise LoadError(f"script is not valid JSON: {getattr(e, 'msg', e)}", str(path), getattr(e, "lineno", None)) from None

    def err(msg: str) -> LoadError:
        return LoadError(msg, str(path))

    if not isinstance(data, list) or not data:
        raise err("script: must be a list of steps, or a list of scripts (one per run)")
    if all(isinstance(x, list) for x in data):
        return [_validate_steps(x, f"script[{i}]", err) for i, x in enumerate(data)]
    if all(isinstance(x, dict) for x in data):
        return [_validate_steps(data, "script", err)]
    raise err("script: mixes steps and scripts; use a list of steps, or a list of scripts (one per run)")


def side_test(test: Test, side: Side, n_tests: int) -> Test:
    """The test as this side runs it."""
    if side.kind == "prompt":
        if test.scripts is not None:
            raise LoadError("a prompt compare needs a live model: the scripted model ignores the system prompt.",
                            str(test.file))
        return dataclasses.replace(test, system=side.prompt_text)
    if side.kind == "live":
        provider = side.provider or test.provider
        return _with_params(dataclasses.replace(test, model=side.model, provider=provider, scripts=None), side.name)
    assert side.script_path is not None
    if side.script_path.is_dir():
        f = side.script_path / f"{slug(test.name)}.json"
        if not f.is_file():
            raise LoadError(f'--model {side.value}: no script for "{test.name}"; expected {f}.')
        scripts = _load_script_value(f)
        where = str(f)
    else:
        if n_tests != 1:
            raise LoadError(f"--model {side.value}: a script file works for one test, and {n_tests} tests were found. "
                            "Use scripted:<folder>/ with one <test-slug>.json per test.")
        scripts = _load_script_value(side.script_path)
        where = str(side.script_path)
    problem = script_provider_problem(scripts, test.provider)
    if problem:
        raise LoadError(problem[0], where)
    return dataclasses.replace(test, scripts=scripts)


def _with_params(t: Test, side: str) -> Test:
    """0.3 SPEC §5: each live side merges model_params for its own model and provider, then checks the result."""
    base = t.base_params if t.base_params is not None else t.params
    params = effective_params(base, t.model_params, t.provider, t.model)
    for k, msg in params_problems(t.provider, params):
        raise param_error(k, msg, t.model_params, t.provider, t.model, t.params_file or t.file, t.config_file, side)
    return dataclasses.replace(t, params=params)


# ---- runs ---------------------------------------------------------------------------------------


@dataclass
class TestCompare:
    test: Test
    tests: dict[str, Test]  # side key -> overridden test
    sources: dict[str, str]  # side key -> scripted | live
    runs: dict[str, list[RunResult]] = field(default_factory=dict)
    analysis: Any = None


@dataclass
class Compare:
    axis: str
    sides: dict[str, Side]
    k: int
    aa: bool
    tests: list[TestCompare]
    cap: float | None
    spent: float = 0.0
    cap_hit: bool = False
    skipped_sides: dict[str, str] = field(default_factory=dict)  # side -> provider error text
    planned: int = 0

    @property
    def side_keys(self) -> list[str]:
        return ["A", "B", "A_prime"] if self.aa else ["A", "B"]

    def side_label(self, key: str, full: bool = False) -> str:
        """The side's column name. SPEC §11.4: a leading openai_chat: or anthropic_messages: is dropped,
        unless A and B would then read the same. `full` gives the value as typed (header, warnings)."""
        base = "A" if key == "A_prime" else key
        name = self.sides[base].label
        if not full:
            short = {k: _short(self.sides[k]) for k in ("A", "B")}
            if short["A"] != short["B"]:
                name = short[base]
        return f"{name} again" if key == "A_prime" else name

    @property
    def any_live(self) -> bool:
        return any(tc.sources[s] == "live" for tc in self.tests for s in self.side_keys)

    @property
    def finished(self) -> int:
        return sum(1 for tc in self.tests for s in self.side_keys for r in tc.runs[s] if r.outcome not in UNFINISHED)

    @property
    def skipped_runs(self) -> int:
        return sum(1 for tc in self.tests for s in self.side_keys for r in tc.runs[s] if r.outcome == "skipped")

    @property
    def partial(self) -> bool:
        return self.cap_hit or self.skipped_runs > 0

    @property
    def partial_reason(self) -> str | None:
        if self.cap_hit:
            return "cost_cap"
        if self.skipped_runs:
            return "skipped"
        return None

    @property
    def incomplete(self) -> bool:
        return any(sum(1 for r in tc.runs[s] if r.outcome == "completed") < 2
                   for tc in self.tests for s in self.side_keys)


def build(paths: list[str], axis: str, values: list[str], k: int, aa: bool, cap: float | None) -> Compare:
    """Load and validate everything. Raises LoadError (exit 3); collects all problems it can."""
    tests, errors = load_tests(paths)
    if errors:
        raise _Many(errors)
    tests = sorted(tests, key=lambda t: str(t.file))
    sides = {"A": parse_side("A", values[0], axis), "B": parse_side("B", values[1], axis)}
    out: list[TestCompare] = []
    problems: list[LoadError] = []
    for t in tests:
        per: dict[str, Test] = {}
        for key in ("A", "B"):
            try:
                per[key] = side_test(t, sides[key], len(tests))
            except LoadError as e:
                problems.append(e)
        if len(per) < 2:
            continue
        if aa:
            per["A_prime"] = per["A"]
        sources = {key: model_source(per[key], "auto") for key in per}
        out.append(TestCompare(t, per, sources))
    if problems:
        raise _Many(_dedupe(problems))
    cmp = Compare(axis, sides, k, aa, out, cap)
    problems = _preflight(cmp)
    if problems:
        raise _Many(problems)
    cmp.planned = len(out) * len(cmp.side_keys) * k
    return cmp


class _Many(Exception):
    def __init__(self, errors: list[LoadError]):
        super().__init__("; ".join(str(e) for e in errors))
        self.errors = errors


def _dedupe(errors: list[LoadError]) -> list[LoadError]:
    seen: set[str] = set()
    out = []
    for e in errors:
        if str(e) not in seen:
            seen.add(str(e))
            out.append(e)
    return out


def _preflight(cmp: Compare) -> list[LoadError]:
    errors: list[LoadError] = []
    missing: dict[str, int] = {}
    unpriced: set[str] = set()
    for tc in cmp.tests:
        for key in ("A", "B"):
            if tc.sources[key] != "live":
                continue
            t = tc.tests[key]
            if not t.model:
                errors.append(LoadError(f"model: required, because side {key} calls a live model. Add model:, or use "
                                        "--model.", str(t.file)))
            env = KEY_ENV[t.provider]
            if not os.environ.get(env):
                missing[env] = missing.get(env, 0) + 1
            if t.model and t.model not in t.pricing:
                unpriced.add(t.model)
    if cmp.any_live and cmp.cap is None:
        planned = len(cmp.tests) * len(cmp.side_keys) * cmp.k
        errors.append(LoadError(f"compare calls a live model, so --max-cost-usd is required. The plan is {planned} test "
                                "runs, each a full conversation."))
    for env, n in missing.items():
        sides = "1 test side calls" if n == 1 else f"{n} test sides call"
        errors.append(LoadError(f"{env} is not set. {sides} the model. Set the key, or compare "
                                "scripted sides."))
    for m in sorted(unpriced):
        errors.append(LoadError(f"--max-cost-usd needs a price for every live model. Add pricing for {m} to botcage.yaml."))
    return _dedupe(errors)


def _blank(index: int, outcome: str, detail: str) -> RunResult:
    return RunResult(index=index, outcome=outcome, reason=outcome, detail=detail)


def _non_retryable_4xx(r: RunResult) -> bool:
    if r.reason != "provider_error":
        return False
    m = _4XX.match(r.detail or "")
    return bool(m) and 400 <= int(m.group(1)) < 500 and int(m.group(1)) != 429


def execute(cmp: Compare, err=None) -> None:
    """Run everything, interleaved A1, B1, A'1, A2, ... per test. Writes progress notes to `err`."""
    err = err or sys.stderr
    k = cmp.k
    first_seen: set[str] = set()  # sides whose first run happened
    live_done: dict[str, int] = {"A": 0, "B": 0, "A_prime": 0}
    live_finished = 0
    estimate_printed = False
    planned_live = sum(k for tc in cmp.tests for s in cmp.side_keys if tc.sources[s] == "live")
    live_sides = {s for s in cmp.side_keys if any(tc.sources[s] == "live" for tc in cmp.tests)}
    for tc in cmp.tests:
        tc.runs = {s: [] for s in cmp.side_keys}
        for i in range(1, k + 1):
            for s in cmp.side_keys:
                index = k + i if s == "A_prime" else i
                base = "A" if s == "A_prime" else s
                t = tc.tests[s]
                live = tc.sources[s] == "live"
                if base in cmp.skipped_sides:
                    tc.runs[s].append(_blank(index, "skipped", f"skipped: side {base} couldn't run"))
                    continue
                if live and cmp.cap is not None and cmp.spent >= cmp.cap:
                    cmp.cap_hit = True
                    tc.runs[s].append(_blank(index, "cost_cap",
                                             f"skipped: the estimated cost had reached {money(cmp.spent)} "
                                             f"(--max-cost-usd {cmp.cap:g})."))
                    continue
                r = run_once(t, index, tc.sources[s])
                c = run_cost(t, r.usage)
                if live and c is not None:
                    cmp.spent += c
                tc.runs[s].append(r)
                if live:
                    live_finished += 1
                    live_done[s] += 1
                if s != "A_prime" and s not in first_seen:
                    first_seen.add(s)
                    if _non_retryable_4xx(r):
                        cmp.skipped_sides[s] = r.detail.splitlines()[0]
            # SPEC §11.2: once, after the first round in which every live side (A' included) has a finished run.
            if not estimate_printed and live_sides and live_finished and all(live_done[x] >= 1 for x in live_sides):
                estimate_printed = True
                per_run = cmp.spent / live_finished
                print(f"spent {money(cmp.spent)} so far; at this rate the plan costs about "
                      f"{money(per_run * planned_live)}.", file=err)


def money(x: float | None) -> str:
    """compare's money format (SPEC §10.3): 2 decimals, and <$0.01 under a cent."""
    x = x or 0.0
    if 0 < x < 0.01:
        return "<$0.01"
    return f"${x:.2f}"


def cap_text(cap: float | None) -> str:
    """0.3 SPEC §7.1: the cap as typed (Python's :g) when rounding it to 2 decimals would change it."""
    if cap is not None and round(cap, 2) != cap:
        return f"${cap:g}"
    return money(cap)


def plan_line(cmp: Compare) -> str:
    t = len(cmp.tests)
    names = "A, B, A again" if cmp.aa else "A, B"
    s = len(cmp.side_keys)
    tail = f"Spend stops at {cap_text(cmp.cap)} (--max-cost-usd)." if cmp.any_live else "No model is called."
    return (f"Plan: {t} test{'s' if t != 1 else ''} × {s} sides ({names}) × {cmp.k} runs = {cmp.planned} test runs, "
            f"each a full conversation. {tail}")


# ---- analysis -----------------------------------------------------------------------------------


@dataclass
class FeatureRow:
    kind: str
    feature: str
    counts: dict[str, int]
    n: dict[str, int]
    p_ab: Fraction | None = None
    p_adj: Fraction | None = None
    p_aa: Fraction | None = None
    label: str = st.SAME_RATE
    k_needed: int | str | None = None

    @property
    def is_world(self) -> bool:
        return self.kind in WORLD_KINDS

    def rate_text(self, key: str) -> str:
        return f"{self.counts.get(key, 0)}/{self.n.get(key, 0)}"


@dataclass
class Analysis:
    rows: list[FeatureRow]
    run_features: dict[str, list[list[tuple[str, str]]]]  # side -> per run (in run order) feature list
    signatures: dict[str, list[tuple[tuple[str, ...], int]]]
    outcomes: dict[str, dict[str, int]]
    completed: dict[str, int]
    finished: dict[str, int]
    checks: list[str]
    tested: int
    compared: bool = True


def analyse(cmp: Compare, tc: TestCompare) -> Analysis:
    keys = cmp.side_keys
    t = tc.tests["A"]
    per_run: dict[str, list[set[tuple[str, str]]]] = {s: [] for s in keys}
    changes: dict[str, list[list[FieldChange]]] = {s: [] for s in keys}
    for s in keys:
        for r in tc.runs[s]:
            feats: set[tuple[str, str]] = set()
            ch: list[FieldChange] = []
            if r.outcome == "completed":
                w, ch = world_features(r.world_start, r.world_end, t.key_field)
                feats |= w | call_features(r.attempts) | check_features(r.checks)
            if r.outcome not in UNFINISHED:
                feats.add(("outcome", f"outcome: {r.outcome}"))
            per_run[s].append(feats)
            changes[s].append(ch)
    # collapse free-text paths: more than 3 distinct `to` values on any one side
    distinct: dict[str, dict[str, set[str]]] = {}
    for s in keys:
        for ch in changes[s]:
            for c in ch:
                distinct.setdefault(c.path_id, {}).setdefault(s, set()).add(c.to)
    collapsed = {p for p, by in distinct.items() if any(len(v) > COLLAPSE_OVER for v in by.values())}
    total_distinct = {p: len(set().union(*distinct[p].values())) for p in collapsed}
    for s in keys:
        for feats, ch in zip(per_run[s], changes[s]):
            for c in ch:
                if c.path_id in collapsed:
                    feats.add(("world_field_collapsed", f"{c.path_id}: changed ({total_distinct[c.path_id]} distinct values)"))
                else:
                    feats.add(c.feature())

    completed = {s: sum(1 for r in tc.runs[s] if r.outcome == "completed") for s in keys}
    finished = {s: sum(1 for r in tc.runs[s] if r.outcome not in UNFINISHED) for s in keys}
    outcomes = {s: {o: sum(1 for r in tc.runs[s] if r.outcome == o) for o in OUTCOMES} for s in keys}

    # A test is compared only when every side has >= 2 completed runs (SPEC §10.1). Otherwise only
    # outcome features are listed, so no world, call, check or order difference appears from too few runs.
    compared = all(completed[s] >= 2 for s in keys)
    if not compared:
        per_run = {s: [{f for f in feats if f[0] == "outcome"} for feats in per_run[s]] for s in keys}
    seen = set().union(*[f for s in keys for f in per_run[s]])
    if compared:
        seen |= {("world_unchanged", f"world.{table}: unchanged") for table in t.tables}  # every declared table
    universe = sorted(seen, key=sort_key)
    rows: list[FeatureRow] = []
    for feat in universe:
        kind, display = feat
        denom = finished if kind == "outcome" else completed
        counts = {s: sum(1 for f in per_run[s] if feat in f) for s in keys}
        rows.append(FeatureRow(kind, display, counts, dict(denom)))

    # exact tests and Holm within the test
    family: list[int] = []
    for i, row in enumerate(rows):
        a, b, na, nb = row.counts["A"], row.counts["B"], row.n["A"], row.n["B"]
        if na > 0 and nb > 0:
            row.p_ab = st.fisher(a, na, b, nb)
            if Fraction(a, na) != Fraction(b, nb):
                family.append(i)
        if cmp.aa and na > 0 and row.n["A_prime"] > 0:
            row.p_aa = st.fisher(a, na, row.counts["A_prime"], row.n["A_prime"])
    raw = [rows[i].p_ab for i in family]
    adj = st.holm(raw) if raw else []
    pos = {i: j for j, i in enumerate(family)}
    for i, row in enumerate(rows):
        if i in pos:
            row.p_adj = adj[pos[i]]
        row.label = st.label(row.n["A"], row.n["B"], row.n.get("A_prime"), row.counts["A"], row.counts["B"],
                             cmp.aa, row.p_aa, row.p_adj)
        if row.label == st.CANT_TELL:
            row.k_needed = st.k_needed(row.counts["A"], row.n["A"], row.counts["B"], row.n["B"], cmp.k, raw, pos[i])

    run_features = {s: [sorted(f, key=sort_key) for f in per_run[s]] for s in keys}
    signatures: dict[str, list[tuple[tuple[str, ...], int]]] = {}
    for s in keys:
        tally: dict[tuple[str, ...], int] = {}
        for r, f in zip(tc.runs[s], per_run[s]):
            if r.outcome != "completed":
                continue
            sig = tuple(sorted(d for kd, d in f if kd in WORLD_KINDS and kd != "world_unchanged"))
            tally[sig] = tally.get(sig, 0) + 1
        signatures[s] = sorted(tally.items(), key=lambda x: (-x[1], x[0])) if compared else []
    checks = [c.name for r in tc.runs["A"] + tc.runs["B"] for c in r.checks] if compared else []
    checks = list(dict.fromkeys(checks))
    return Analysis(rows, run_features, signatures, outcomes, completed, finished, checks, len(family), compared)


def run_compare(cmp: Compare, err=None) -> None:
    execute(cmp, err)
    for tc in cmp.tests:
        tc.analysis = analyse(cmp, tc)


def exit_code(cmp: Compare) -> int:
    return 2 if (cmp.partial or cmp.incomplete) else 0


def side_usage(cmp: Compare, tests: list[TestCompare] | None = None) -> dict[str, dict | None]:
    tests = cmp.tests if tests is None else tests
    out: dict[str, dict | None] = {}
    for s in SIDE_KEYS:
        if s not in cmp.side_keys:
            out[s] = None
            continue
        inp = sum(r.usage["input_tokens"] for tc in tests for r in tc.runs[s])
        outp = sum(r.usage["output_tokens"] for tc in tests for r in tc.runs[s])
        cost = None
        for tc in tests:
            t = tc.tests[s]
            if tc.sources[s] == "live" or (t.model and t.model in t.pricing):
                c = run_cost(t, {"input_tokens": sum(r.usage["input_tokens"] for r in tc.runs[s]),
                                 "output_tokens": sum(r.usage["output_tokens"] for r in tc.runs[s])})
                if c is not None:
                    cost = (cost or 0.0) + c
        out[s] = {"input_tokens": inp, "output_tokens": outp, "cost_usd": cost}
        if any(tc.tests[s].provider == "openai_responses" for tc in tests):  # 0.3 SPEC §3
            out[s] = {"input_tokens": inp, "output_tokens": outp,
                      "reasoning_tokens": sum(r.usage.get("reasoning_tokens", 0) for tc in tests for r in tc.runs[s]),
                      "cost_usd": cost}
    return out
