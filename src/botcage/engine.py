# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Running tests (SPEC §7.4, §9): the tool loop, run outcomes, repeats and verdicts."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass, field
from math import comb
from typing import Any

from botcage.backends import LiveBackend, ProviderError, ScriptedBackend, ScriptExhausted
from botcage.checks import CheckResult, run_checks, world_diff
from botcage.config import KEY_ENV, Test
from botcage.errors import ToolError
from botcage.fakeops import BindError, FakeCrash, Modules, bind, dispatch
from botcage.providers import adapter_for
from botcage.values import dumps_result, show_json
from botcage.world import World

PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"


@dataclass
class RunResult:
    index: int
    outcome: str
    reason: str | None
    detail: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    world_start: dict = field(default_factory=dict)
    world_end: dict = field(default_factory=dict)
    world_diff: dict = field(default_factory=dict)
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    messages: list[dict] = field(default_factory=list)  # provider format, without the system prompt
    final_text: str = ""
    model_called: bool = False
    notes: list[str] = field(default_factory=list)  # 0.3: e.g. reasoning input the provider withheld

    @property
    def verdict(self) -> str:
        if self.outcome == "completed":
            return PASS if all(c.passed for c in self.checks) else FAIL
        if self.outcome == "unknown_tool":
            return FAIL
        return ERROR


@dataclass
class TestResult:
    test: Test
    model_source: str  # scripted | live
    runs: list[RunResult]
    verdict: str
    cost_usd: float | None
    seconds: float = 0.0

    @property
    def passed(self) -> int:
        return sum(1 for r in self.runs if r.verdict == PASS)

    @property
    def usage(self) -> dict:
        out = {
            "input_tokens": sum(r.usage["input_tokens"] for r in self.runs),
            "output_tokens": sum(r.usage["output_tokens"] for r in self.runs),
        }
        if self.test.provider == "openai_responses":
            out["reasoning_tokens"] = sum(r.usage.get("reasoning_tokens", 0) for r in self.runs)
        return out

    def pass_at_1(self) -> float:
        return self.passed / len(self.runs) if self.runs else 0.0

    def pass_hat_k(self) -> dict | None:
        n, c = len(self.runs), self.passed
        if n <= 1:
            return None
        return {str(k): comb(c, k) / comb(n, k) for k in range(2, n + 1)}

    def pass_at_k(self) -> dict:
        n, c = len(self.runs), self.passed
        return {str(k): 1 - comb(n - c, k) / comb(n, k) for k in range(1, n + 1)}

    @property
    def model_called(self) -> bool:
        return any(r.model_called for r in self.runs)


def model_source(test: Test, backend: str) -> str:
    if backend == "scripted":
        return "scripted"
    if backend == "live":
        return "live"
    return "scripted" if test.scripts is not None else "live"


def run_cost(test: Test, usage: dict) -> float | None:
    price = test.pricing.get(test.model) if test.model else None
    if not price:
        return None
    return usage["input_tokens"] * price["input_per_mtok"] / 1e6 + usage["output_tokens"] * price["output_per_mtok"] / 1e6


class _Ids:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}{self.n}"


def _missing_required(tooldef, args: dict) -> list[str]:
    return [r for r in tooldef.required if r not in args]


def run_once(test: Test, index: int, source: str) -> RunResult:
    """One run of a test: fresh world, fresh fakes modules, the tool loop, then the checks."""
    adapter = adapter_for(test.provider)
    world = World(test.tables, test.keys, test.clock)
    world_start = world.snapshot()
    result = RunResult(index=index, outcome="completed", reason=None, world_start=world_start)

    if source == "scripted":
        steps = test.script_for(index)
        if steps is None:
            result.outcome, result.reason = "errored", "no_script"
            result.detail = "--model-backend scripted was set, and this test has no script."
            result.world_end = world.snapshot()
            return result
        backend: Any = ScriptedBackend(adapter, steps, _Ids())
    else:
        key = os.environ.get(KEY_ENV[test.provider], "")
        backend = LiveBackend(adapter, key)
        result.model_called = True

    tools_wire = test.toolset.for_provider(test.provider)
    modules = Modules()
    messages: list[dict] = []
    attempts: list[dict] = []
    max_rounds = test.limits["max_tool_rounds_per_turn"]
    max_calls = test.limits["max_calls_per_run"]
    batch_no = 0
    final_text = ""
    notes: list[str] = []
    if test.provider == "openai_responses":
        result.usage["reasoning_tokens"] = 0  # 0.3 SPEC §3: JSON usage gains reasoning_tokens, for this provider only

    def end(outcome: str, reason: str | None, detail: str = "") -> None:
        result.outcome, result.reason, result.detail = outcome, reason, detail

    try:
        for turn_no, user_text in enumerate(test.turns, start=1):
            messages.append(adapter.user_message(user_text))
            rounds = 0
            while True:
                try:
                    reply = backend.call(test.model, test.system, tools_wire, messages, test.params)
                except ScriptExhausted:
                    end("errored", "script_exhausted",
                        f"the script ran out in turn {turn_no}: the model was called {backend.calls} times and the "
                        f"script has {len(backend.steps)} steps.")
                    break
                except ProviderError as e:
                    end("errored", "provider_error", str(e))
                    break
                for k in result.usage:
                    result.usage[k] += reply.usage.get(k, 0)
                if reply.history is not None:
                    messages.extend(reply.history)
                else:
                    messages.append(reply.assistant_message)
                if reply.dropped:  # 0.3 SPEC §3, PRODUCT.md §3.5
                    reasons = ", ".join(dict.fromkeys(reply.dropped))
                    notes.append(f"note: OpenAI dropped part of the input in turn {turn_no} ({reasons}). The model may "
                                 "not have seen its earlier reasoning.")
                if reply.stop is not None:  # 0.3 SPEC §3: only a completed reply continues; its calls never run
                    batch_no += 1 if reply.calls else 0
                    for c in reply.calls:
                        a = _attempt(len(attempts) + 1, batch_no, c, dispatched=False)
                        a["not_completed"] = True
                        attempts.append(a)
                    end("errored", *reply.stop)
                    break
                if reply.truncated:
                    end("errored", "truncated", "the model's reply hit its length limit. Raise max_tokens in params.")
                    break
                if not reply.calls:
                    final_text = reply.text
                    break
                rounds += 1
                batch_no += 1
                if rounds > max_rounds:
                    for c in reply.calls:
                        attempts.append(_attempt(len(attempts) + 1, batch_no, c, dispatched=False))
                    end("turn_limit", "max_tool_rounds_per_turn",
                        f"the model asked for tools {rounds} times in turn {turn_no} (limit {max_rounds}). "
                        "Raise limits.max_tool_rounds_per_turn if that's expected.")
                    break
                tool_results: list[tuple[str, str, bool]] = []
                stopped = False
                for c in reply.calls:
                    n = len(attempts) + 1
                    if n > max_calls:
                        attempts.append(_attempt(n, batch_no, c, dispatched=False))
                        end("turn_limit", "max_calls_per_run",
                            f"the model made {n} tool calls in this run (limit {max_calls}).")
                        stopped = True
                        break
                    if c.name not in test.fakes:
                        attempts.append(_attempt(n, batch_no, c, dispatched=False, unknown=True))
                        end("unknown_tool", None,
                            f"The model called `{c.name}`, which isn't in `{test.toolset.path.name}`. Usually a prompt or "
                            "model bug, so this run fails. If your app really has this tool, add its schema and a fake.")
                        stopped = True
                        break
                    fake = test.fakes[c.name]
                    tooldef = test.toolset.get(c.name)
                    reason = c.parse_error
                    args = c.value if reason is None else None
                    bound = None
                    if reason is None:
                        missing = _missing_required(tooldef, args)
                        if missing:
                            reason = "missing required field(s): " + ", ".join(missing)
                    if reason is None:
                        try:
                            bound = bind(fake, args, world, modules)
                        except BindError as e:
                            reason = str(e)
                    if reason is not None:
                        msg = f"invalid arguments: {reason}"
                        a = _attempt(n, batch_no, c, dispatched=False, malformed=True)
                        a["args"] = args if isinstance(args, dict) else None
                        a["error"] = True
                        a["result"] = msg
                        attempts.append(a)
                        tool_results.append((c.id, dumps_result({"error": msg}), True))
                        continue
                    a = _attempt(n, batch_no, c, dispatched=True)
                    a["args"] = copy.deepcopy(args)
                    attempts.append(a)
                    try:
                        value = dispatch(fake, args, world, modules, bound)
                    except ToolError as e:
                        a["error"] = True
                        a["result"] = str(e)
                        tool_results.append((c.id, dumps_result({"error": str(e)}), True))
                        continue
                    a["result"] = value
                    tool_results.append((c.id, dumps_result(value), False))
                if stopped:
                    break
                messages.extend(adapter.tool_results(tool_results))
            if result.outcome != "completed":
                break
    except FakeCrash as e:
        end("errored", "fake_crashed", e.message + ("\n" + e.detail if e.detail else ""))
    except KeyboardInterrupt:
        raise
    except Exception as e:  # a bug in botcage itself
        import traceback

        end("errored", "harness_error",
            "this is a bug in botcage, not in your test. Please report it with the traceback below: "
            "https://github.com/woqsi/botcage/issues\n" + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
    finally:
        modules.close()

    if result.outcome == "completed" and isinstance(backend, ScriptedBackend) and backend.leftover > 0:
        end("errored", "script_mismatch",
            f"the run finished with {backend.leftover} script step(s) left (steps {backend.pos + 1}–{len(backend.steps)}). "
            "The script and the conversation don't line up.")

    if notes:  # 0.3 SPEC §3: e.g. reasoning input the provider withheld
        result.notes = notes
        result.detail = "\n".join(([result.detail] if result.detail else []) + notes)
    result.attempts = attempts
    result.messages = messages
    result.final_text = final_text
    result.world_end = world.snapshot()
    result.world_diff = world_diff(world_start, result.world_end, test.key_field)
    if result.outcome == "completed":
        result.checks = run_checks(test, attempts, world_start, result.world_end, final_text)
    return result


def _attempt(index: int, batch: int, c, dispatched: bool, unknown: bool = False, malformed: bool = False) -> dict:
    return {
        "index": index,
        "batch": batch,
        "name": c.name,
        "id": c.id,
        "args": c.value if isinstance(c.value, dict) and c.parse_error is None else None,
        "args_raw": c.args_raw,
        "malformed": malformed,
        "unknown": unknown,
        "dispatched": dispatched,
        "error": False,
        "result": None,
    }


def _verdict(test: Test, runs: list[RunResult]) -> str:
    c = sum(1 for r in runs if r.verdict == PASS)
    if c >= test.required_passes(len(runs)):
        return PASS
    if any(r.verdict == ERROR for r in runs):
        return ERROR
    return FAIL


class CostTracker:
    def __init__(self, cap: float | None):
        self.cap = cap
        self.spent = 0.0

    def blocked(self) -> bool:
        return self.cap is not None and self.spent >= self.cap


def run_test(test: Test, backend: str = "auto", repeat: int | None = None, cost: CostTracker | None = None,
             jobs: int = 1) -> TestResult:
    return run_tests([test], backend, repeat, cost, jobs)[0]


def _cap_detail(cost: CostTracker) -> str:
    return f"skipped: the estimated cost had reached ${cost.spent:.4f} (--max-cost-usd {cost.cap:g})."


def run_tests(tests: list[Test], backend: str = "auto", repeat: int | None = None, cost: CostTracker | None = None,
              jobs: int = 1, err=None, progress: bool = False) -> list[TestResult]:
    """Every run of every test, up to `jobs` at once, started by test then repeat (0.4 SPEC §3).

    Results go into fixed slots, so the outcome is the same for any `jobs` when no cost cap binds.
    """
    from botcage.parallel import DONE, RUN, WAIT, inflight_estimate, schedule

    cost = cost or CostTracker(None)
    sources = [model_source(t, backend) for t in tests]
    counts = [repeat if repeat is not None else t.repeat for t in tests]
    runs: list[list[RunResult | None]] = [[None] * n for n in counts]
    seconds = [0.0] * len(tests)
    slots = [(ti, i) for ti in range(len(tests)) for i in range(1, counts[ti] + 1)]
    finished_costs: dict[int, list[float]] = {}  # test -> costs of its finished live runs
    capped = False
    done = 0

    def live(slot) -> bool:
        return sources[slot[0]] == "live"

    def admit(slot, in_flight) -> str:
        nonlocal capped
        ti, i = slot
        if live(slot) and cost.cap is not None:
            if capped or cost.spent >= cost.cap:
                capped = True
                runs[ti][i - 1] = RunResult(index=i, outcome="cost_cap", reason="cost_cap", detail=_cap_detail(cost))
                return DONE
            flying = [s for s in in_flight if live(s)]
            if flying and cost.spent + inflight_estimate(flying, lambda s: s[0], finished_costs) >= cost.cap:
                return WAIT
        return RUN

    def start(slot) -> tuple[RunResult, float]:
        t0 = time.monotonic()
        r = run_once(tests[slot[0]], slot[1], sources[slot[0]])
        return r, time.monotonic() - t0

    def finish(slot, out) -> None:
        nonlocal done
        r, took = out
        ti, i = slot
        runs[ti][i - 1] = r
        seconds[ti] += took
        done += 1
        c = run_cost(tests[ti], r.usage)
        if c is not None:
            cost.spent += c
            if live(slot):
                finished_costs.setdefault(ti, []).append(c)

    def progress_line() -> str:
        line = f"progress: {done} of {len(slots)} runs finished"
        priced = any(sources[ti] == "live" and tests[ti].model in tests[ti].pricing for ti in range(len(tests)))
        if priced:
            from botcage.compare import money

            line += f" · {money(cost.spent)} spent"
        return line

    schedule(slots, jobs, admit, start, finish, progress_line if progress else None, err)
    out = []
    for ti, t in enumerate(tests):
        rs = [r for r in runs[ti] if r is not None]
        priced = t.model in t.pricing if t.model else False
        total = run_cost(t, {"input_tokens": sum(r.usage["input_tokens"] for r in rs),
                             "output_tokens": sum(r.usage["output_tokens"] for r in rs)}) if priced else None
        out.append(TestResult(test=t, model_source=sources[ti], runs=rs, verdict=_verdict(t, rs), cost_usd=total,
                              seconds=seconds[ti]))
    return out


def exit_code(results: list[TestResult]) -> int:
    if any(r.verdict == ERROR for r in results):
        return 2
    if any(r.verdict == FAIL for r in results):
        return 1
    return 0


__all__ = ["run_once", "run_test", "exit_code", "TestResult", "RunResult", "CostTracker", "show_json"]
