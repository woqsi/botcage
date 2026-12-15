# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Outputs (SPEC §10): the text report, --json, --junit and --transcripts."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET
from typing import Any

from botcage import __version__
from botcage.checks import diff_lines
from botcage.config import slug
from botcage.engine import ERROR, FAIL, PASS, TestResult
from botcage.providers import adapter_for

MODE_TEXT = "prompt, app code not run"
HEADER = f"botcage {__version__} · mode: {MODE_TEXT}"
NO_MODEL_LINE = "No model was called. These results check your tests, not your bot."


def _color(on: bool):
    def paint(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if on else text

    return paint


def use_color(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def model_line(r: TestResult) -> str:
    if r.model_source == "scripted":
        return "model: scripted (not called)"
    return f"model: live, {r.test.model}"


def _rel(p: pathlib.Path) -> str:
    try:
        return os.path.relpath(p)
    except ValueError:
        return str(p)


def pass_hat_line(r: TestResult) -> str | None:
    hk = r.pass_hat_k()
    if hk is None:
        return None
    parts = " · ".join(f"k={k} {v:.2f}" for k, v in hk.items())
    return f"pass^k (chance that k runs in a row all pass): {parts}"


def _run_block(run, paint) -> tuple[str, list[str]]:
    """The heading after `run <i>:` and the lines under it."""
    body: list[str] = []
    head = run.outcome + (f", {run.reason}" if run.reason and run.reason != run.outcome else "")
    if run.detail:
        first, *rest = run.detail.rstrip().splitlines()
        head += f"  {first}"
        body += rest
    for a in run.attempts:
        if a.get("not_completed"):  # 0.3: calls in a reply that wasn't completed
            body.append(f"#{a['index']} {a['name']}  not run: the reply wasn't completed")
        elif a.get("malformed") or a.get("unknown"):
            what = "unknown tool" if a.get("unknown") else f"malformed: {a.get('result')}"
            body.append(f"#{a['index']} {a['name']}  {what}  raw: {a.get('args_raw')}")
    if run.outcome != "completed":
        body.append(f"checks not run: {run.outcome}")
    for c in run.checks:
        if c.passed:
            continue
        first, *rest = c.lines
        body.append(f"{paint('FAIL', '31')} {first}")
        body += ["     " + x for x in rest]
    return head, body


def test_text(r: TestResult, color: bool = False, show_file: bool = True) -> list[str]:
    paint = _color(color)
    vcol = {PASS: "32", FAIL: "31", ERROR: "33"}[r.verdict]
    head = f"{paint(r.verdict, vcol + ';1')}  {r.test.name}"
    if show_file:
        head += f"   ({_rel(r.test.file)})"
    pad = "      "
    lines = [head, f"{pad}{model_line(r)}"]
    groups: list[tuple[list[int], str, list[str]]] = []
    for run in r.runs:
        h, body = _run_block(run, paint)
        for g in groups:
            if g[1] == h and g[2] == body:
                g[0].append(run.index)
                break
        else:
            groups.append(([run.index], h, body))
    for idxs, h, body in groups:
        label = f"run {idxs[0]}" if len(idxs) == 1 else "runs " + ", ".join(str(i) for i in idxs)
        lines.append(f"{pad}{label}: {h}")
        lines += [f"{pad}  {x}" for x in body]
    lines.append(f"{pad}{r.passed} of {len(r.runs)} runs passed")
    ph = pass_hat_line(r)
    if ph:
        lines.append(f"{pad}{ph}")
    u = r.usage
    tokens = f"{pad}tokens: {u['input_tokens']} in, {u['output_tokens']} out"
    if "reasoning_tokens" in u:  # openai_responses only (0.3 SPEC §3)
        tokens += f" ({u['reasoning_tokens']} reasoning)"
    tokens += f" · cost ${r.cost_usd:.4f}" if r.cost_usd is not None else " · add pricing to botcage.yaml to see cost"
    lines.append(tokens)
    return lines


def _quiet_problems(r: TestResult) -> str:
    names: list[str] = []
    for run in r.runs:
        if run.outcome != "completed":
            item = run.outcome
            if item not in names:
                names.append(item)
        for c in run.checks:
            if not c.passed and c.name not in names:
                names.append(c.name)
    return ", ".join(names)


def text_report(results: list[TestResult], quiet: bool = False, color: bool = False) -> str:
    out = [HEADER]
    if quiet:
        for r in results:
            line = f"{r.verdict}  {r.test.name}  ({r.model_source})  {r.passed} of {len(r.runs)} runs passed"
            problems = _quiet_problems(r)
            out.append(line + (f"  {problems}" if problems else ""))
        return "\n".join(out) + "\n"
    show_file = len({r.test.file for r in results}) > 1
    for r in results:
        out.append("")
        out.extend(test_text(r, color, show_file))
    out.append("")
    np = sum(1 for r in results if r.verdict == PASS)
    nf = sum(1 for r in results if r.verdict == FAIL)
    ne = sum(1 for r in results if r.verdict == ERROR)
    out.append(f"{_n(len(results), 'test')}: {np} passed, {nf} failed, {_n(ne, 'error')}")
    if not any(r.model_called for r in results):
        out.append(NO_MODEL_LINE)
    return "\n".join(out) + "\n"


# ---- JSON ------------------------------------------------------------------------------------


def _json_diff(d: dict) -> dict:
    out = {}
    for t, td in d.items():
        out[t] = {
            "added": td["added"],
            "removed": td["removed"],
            "changed": [{"key": c["key"], "path": c["path"], "from": c["from"], "to": c["to"]} for c in td["changed"]],
        }
    return out


def _json_attempt(a: dict) -> dict:
    keys = ("index", "batch", "name", "args", "args_raw", "malformed", "unknown", "dispatched", "error", "result")
    return {k: a.get(k) for k in keys}


def _json_usage(r: TestResult, run) -> dict:
    u = dict(run.usage)
    if r.test.provider == "openai_responses":  # 0.3 SPEC §3: runs that never ran (cost_cap) show 0 too
        u.setdefault("reasoning_tokens", 0)
    return u


def to_json(results: list[TestResult]) -> dict:
    tests = []
    for r in results:
        tests.append({
            "name": r.test.name,
            "file": _rel(r.test.file),
            "verdict": r.verdict,
            "model_source": r.model_source,
            "model": r.test.model,
            "runs": [
                {
                    "index": run.index,
                    "outcome": run.outcome,
                    "reason": run.reason,
                    "detail": run.detail or None,
                    "checks": [c.to_json() for c in run.checks],
                    "attempts": [_json_attempt(a) for a in run.attempts],
                    "world_diff": _json_diff(run.world_diff),
                    "usage": _json_usage(r, run),
                }
                for run in r.runs
            ],
            "pass_at_1": r.pass_at_1(),
            "pass_hat_k": r.pass_hat_k(),
            "pass_at_k": r.pass_at_k(),
            "cost_usd": r.cost_usd,
        })
    return {"schema": 1, "botcage_version": __version__, "mode": "prompt", "tests": tests}


def write_json(results: list[TestResult], path: str) -> None:
    _write(path, json.dumps(to_json(results), indent=2, ensure_ascii=False) + "\n")


# ---- JUnit -----------------------------------------------------------------------------------


def to_junit(results: list[TestResult]) -> str:
    suite = ET.Element("testsuite", {
        "name": "botcage",
        "tests": str(len(results)),
        "failures": str(sum(1 for r in results if r.verdict == FAIL)),
        "errors": str(sum(1 for r in results if r.verdict == ERROR)),
        "time": f"{sum(r.seconds for r in results):.3f}",
    })
    props = ET.SubElement(suite, "properties")
    ET.SubElement(props, "property", {"name": "botcage.mode", "value": MODE_TEXT})
    for r in results:
        case = ET.SubElement(suite, "testcase", {"classname": _rel(r.test.file), "name": r.test.name,
                                                 "time": f"{r.seconds:.3f}"})
        cprops = ET.SubElement(case, "properties")
        ET.SubElement(cprops, "property", {"name": "botcage.mode", "value": MODE_TEXT})
        ET.SubElement(cprops, "property", {"name": "botcage.model_source", "value": r.model_source})
        body = "\n".join(test_text(r, color=False))
        if r.verdict == FAIL:
            el = ET.SubElement(case, "failure", {"message": _first_problem(r), "type": "botcage.FAIL"})
            el.text = body
        elif r.verdict == ERROR:
            el = ET.SubElement(case, "error", {"message": _first_problem(r), "type": "botcage.ERROR"})
            el.text = body
    ET.indent(suite)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(suite, encoding="unicode") + "\n"


def _first_problem(r: TestResult) -> str:
    for run in r.runs:
        if run.outcome != "completed":
            return f"run {run.index}: {run.outcome}" + (f" ({run.reason})" if run.reason and run.reason != run.outcome else "")
        for c in run.checks:
            if not c.passed:
                return f"run {run.index}: {c.lines[0]}"
    return f"{r.passed} of {len(r.runs)} runs passed"


def write_junit(results: list[TestResult], path: str) -> None:
    _write(path, to_junit(results))


# ---- transcripts -----------------------------------------------------------------------------


def transcript(r: TestResult, run_index: int) -> dict:
    run = r.runs[run_index - 1]
    adapter = adapter_for(r.test.provider)
    out = {
        "provider": r.test.provider,
        "model_source": r.model_source,
        "model": r.test.model,
        "system": r.test.system,
        "tools": r.test.toolset.for_provider(r.test.provider),
        "messages": adapter.normalise(r.test.system, run.messages),
        "provider_messages": adapter.wire_messages(r.test.system, run.messages),
        "world_start": run.world_start,
        "world_end": run.world_end,
        "outcome": run.outcome,
        "reason": run.reason,
    }
    if r.test.provider == "openai_responses":  # 0.3 SPEC §3: what the provider reported about dropped input
        out["notes"] = list(run.notes)
    return out


def write_transcripts(results: list[TestResult], directory: str) -> None:
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for r in results:
        s = slug(r.test.name)
        for run in r.runs:
            (d / f"{s}.{run.index}.json").write_text(
                json.dumps(transcript(r, run.index), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write(path: str, text: str) -> None:
    p = pathlib.Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def print_safe(text: str, stream=None) -> None:
    stream = stream or sys.stdout
    try:
        stream.write(text)
    except UnicodeEncodeError:
        stream.write(text.encode(getattr(stream, "encoding", None) or "ascii", "replace").decode(
            getattr(stream, "encoding", None) or "ascii"))
    stream.flush()


__all__ = ["text_report", "to_json", "to_junit", "write_json", "write_junit", "write_transcripts", "transcript",
           "HEADER", "NO_MODEL_LINE", "diff_lines", "print_safe", "Any"]
