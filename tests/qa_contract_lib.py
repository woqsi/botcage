"""QA contract-test library for botcage 0.1.0 (SPEC v2). Test-only code.

QA owns this file. It drives the `botcage` CLI as a black box and compares
what it does against answer keys written from SPEC v2 alone.

Which CLI is tested:
- `BOTCAGE_CMD` (shell-split), if set, e.g. `BOTCAGE_CMD="/path/.venv/bin/botcage"`;
- else a `botcage` script next to the running Python;
- else `botcage` on PATH.
A missing CLI is an error, never a skip: a skipped gate test must not read as a pass.

Every run gets a scrubbed environment: no API keys, base URLs pointing at a
closed local port, and `BOTCAGE_BACKOFF_SCALE=0`. Nothing here can reach a
real model.

Mismatch kinds:
- FALSE_PASS: the key says FAIL/ERROR/exit != 0 (or a check fails), botcage says PASS.
- FALSE_FAIL: the key says PASS (or a check passes), botcage says otherwise.
- MISMATCH:   any other difference from the key (wrong outcome, reason,
              check name, exit code between non-zero values, message text...).
The release gate is 0 FALSE_PASS and 0 FALSE_FAIL; every MISMATCH is a contract miss too.
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
SUITES = ("corpus", "attack")
HEADER_RE = re.compile(r"^botcage \S+ · mode: prompt, app code not run$")
NO_MODEL_LINE = "No model was called. These results check your tests, not your bot."
BLACKHOLE_OPENAI = "http://127.0.0.1:9/v1"
BLACKHOLE_ANTHROPIC = "http://127.0.0.1:9"
FAKE_OPENAI_KEY = "sk-qa-SECRET-openai-7f3c9e"
FAKE_ANTHROPIC_KEY = "sk-ant-qa-SECRET-anthropic-41d2"
RUN_TIMEOUT_S = 180


# --------------------------------------------------------------------------- CLI

def botcage_cmd() -> list[str]:
    raw = os.environ.get("BOTCAGE_CMD")
    if raw:
        return shlex.split(raw)
    beside = Path(sys.executable).parent / "botcage"
    if beside.exists():
        return [str(beside)]
    found = shutil.which("botcage")
    if found:
        return [found]
    raise RuntimeError(
        "botcage CLI not found. Install the build under test into this venv, "
        "or set BOTCAGE_CMD. QA contract tests never skip."
    )


def botcage_python() -> str:
    """Python interpreter that has botcage installed (for the pytest plugin)."""
    return os.environ.get("BOTCAGE_PYTHON", sys.executable)


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OPENAI_", "ANTHROPIC_", "BOTCAGE_"))
    }
    env["OPENAI_BASE_URL"] = BLACKHOLE_OPENAI
    env["ANTHROPIC_BASE_URL"] = BLACKHOLE_ANTHROPIC
    env["BOTCAGE_BACKOFF_SCALE"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return env


@dataclass
class CliResult:
    argv: list[str]
    exit: int
    stdout: str
    stderr: str
    elapsed: float

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def run_cli(argv: list[str], cwd: Path, env: dict[str, str] | None = None,
            timeout: int = RUN_TIMEOUT_S, cmd: list[str] | None = None) -> CliResult:
    full = (cmd or botcage_cmd()) + list(argv)
    t0 = time.monotonic()
    p = subprocess.run(full, cwd=str(cwd), env=clean_env(env), capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return CliResult(list(argv), p.returncode, p.stdout, p.stderr, time.monotonic() - t0)


# --------------------------------------------------------------------------- cases

def iter_case_dirs() -> list[tuple[str, Path]]:
    out = []
    for suite in SUITES:
        root = TESTS_DIR / suite
        if not root.is_dir():
            continue
        for key_path in sorted(root.glob("*/key.json")):
            out.append((suite, key_path.parent))
    return out


def load_key(case_dir: Path) -> dict:
    return json.loads((case_dir / "key.json").read_text(encoding="utf-8"))


def stage_case(suite: str, case_dir: Path, tmp: Path) -> Path:
    """Copy the suite's _shared folder and the case into tmp; return the staged case dir."""
    dst_root = tmp / suite
    shared = TESTS_DIR / suite / "_shared"
    if shared.is_dir() and not (dst_root / "_shared").exists():
        shutil.copytree(shared, dst_root / "_shared")
    dst = dst_root / case_dir.name
    shutil.copytree(case_dir, dst, ignore=shutil.ignore_patterns("key.json", "__pycache__"))
    return dst


# --------------------------------------------------------------------------- stub server

class StubServer:
    """A local HTTP server that plays OpenAI Chat or Anthropic Messages.

    `responses` is a queue of dicts: {"status": int, "body": obj|str, "headers": {...}}.
    When the queue is empty it answers 500 "stub queue empty" (and the test will fail
    on the request count). Every request is recorded.
    """

    def __init__(self, responses: list[dict] | None = None):
        self.responses = list(responses or [])
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(n).decode("utf-8", "replace")
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = None
                with stub._lock:
                    stub.requests.append({"path": self.path,
                                          "headers": {k.lower(): v for k, v in self.headers.items()},
                                          "raw": raw, "body": body})
                    resp = stub.responses.pop(0) if stub.responses else {
                        "status": 500, "body": {"error": {"message": "stub queue empty"}}}
                if not isinstance(resp.get("status"), int):  # a bare body (oa_msg / an_msg / a Responses body): HTTP 200
                    resp = {"status": 200, "body": resp}
                payload = resp.get("body", {})
                data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(resp["status"])
                hdrs = {"content-type": "application/json", **resp.get("headers", {})}
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def openai_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def anthropic_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def oa_msg(content: str | None = None, tool_calls: list[dict] | None = None,
           finish: str | None = None, usage: dict | None = None) -> dict:
    """OpenAI Chat Completions response body. tool_calls: [{"id","name","arguments"(str)}]."""
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for c in tool_calls]
    return {"id": "chatcmpl-stub", "object": "chat.completion", "created": 0, "model": "gpt-stub",
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": finish or ("tool_calls" if tool_calls else "stop")}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def an_msg(content: list[dict], stop: str | None = None, usage: dict | None = None) -> dict:
    """Anthropic Messages response body."""
    has_tool = any(b.get("type") == "tool_use" for b in content)
    return {"id": "msg_stub", "type": "message", "role": "assistant", "model": "claude-stub",
            "content": content, "stop_reason": stop or ("tool_use" if has_tool else "end_turn"),
            "stop_sequence": None, "usage": usage or {"input_tokens": 10, "output_tokens": 5}}


# --------------------------------------------------------------------------- comparison

@dataclass
class Miss:
    kind: str  # FALSE_PASS | FALSE_FAIL | MISMATCH
    where: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.where}: {self.detail}"


@dataclass
class CaseOutcome:
    case_id: str
    misses: list[Miss] = field(default_factory=list)
    results: list[CliResult] = field(default_factory=list)

    def add(self, kind: str, where: str, detail: str) -> None:
        self.misses.append(Miss(kind, where, detail))


def _pass_kind(expected_pass: bool, actual_pass: bool) -> str:
    if not expected_pass and actual_pass:
        return "FALSE_PASS"
    if expected_pass and not actual_pass:
        return "FALSE_FAIL"
    return "MISMATCH"


def _num_eq(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_num_eq(a[k], b[k]) for k in a)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0, abs_tol=tol)
    return a == b


def _short(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more chars]"


def expand(value: Any, ctx: dict[str, str]) -> Any:
    if isinstance(value, str):
        for k, v in ctx.items():
            value = value.replace("{" + k + "}", v)
        return value
    if isinstance(value, list):
        return [expand(v, ctx) for v in value]
    if isinstance(value, dict):
        return {k: expand(v, ctx) for k, v in value.items()}
    return value


def run_case(suite: str, case_dir: Path, tmp: Path) -> CaseOutcome:
    key = load_key(case_dir)
    out = CaseOutcome(key["id"])
    work = stage_case(suite, case_dir, tmp)
    steps = key.get("steps") or [key]
    for si, step in enumerate(steps):
        where0 = f"step {si + 1}" if len(steps) > 1 else "run"
        outdir = tmp / f"out-{si}"
        outdir.mkdir(parents=True, exist_ok=True)
        ctx = {"json": str(outdir / "report.json"), "junit": str(outdir / "report.xml"),
               "transcripts": str(outdir / "transcripts"), "work": str(work),
               "marker": str(tmp / "marker.txt")}
        for rel, text in (step.get("write_files") or {}).items():
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        argv = expand(step.get("argv", ["check", "test.botcage.yaml"]), ctx)
        is_run = argv[0] == "check"  # SPEC §16: `check` runs the tests
        if step.get("outputs", is_run):
            argv = argv + ["--json", ctx["json"], "--junit", ctx["junit"]]
        elif argv[0] == "compare" and step.get("outputs", True):  # 0.2 §6: compare has --json, no JUnit
            argv = argv + ["--json", ctx["json"]]
        env = expand(step.get("env", {}), ctx)
        stub_spec = step.get("stub")
        if stub_spec:
            with StubServer(stub_spec.get("responses", [])) as stub:
                env.setdefault("OPENAI_BASE_URL", stub.openai_url)
                env.setdefault("ANTHROPIC_BASE_URL", stub.anthropic_url)
                res = run_cli(argv, work, env)
                n_req = len(stub.requests)
            if "requests" in stub_spec and n_req != stub_spec["requests"]:
                out.add("MISMATCH", where0, f"stub got {n_req} requests, key says {stub_spec['requests']}")
        else:
            res = run_cli(argv, work, env)
        out.results.append(res)
        compare_step(step, res, ctx, work, tmp, out, where0)
    return out


def compare_step(step: dict, res: CliResult, ctx: dict, work: Path, tmp: Path,
                 out: CaseOutcome, where0: str) -> None:
    exp_exit = step["exit"]
    if res.exit != exp_exit:
        out.add(_pass_kind(exp_exit == 0, res.exit == 0), where0,
                f"exit {res.exit}, key says {exp_exit}\n--- stdout ---\n{_short(res.stdout)}"
                f"\n--- stderr ---\n{_short(res.stderr)}")
    argv0 = step.get("argv", ["check"])[0]
    json_path, junit_path = Path(ctx["json"]), Path(ctx["junit"])

    if res.exit == 1 and argv0 == "compare":
        out.add("MISMATCH", where0, "compare exited 1; 0.2 §2 says it never does")
    if exp_exit == 3 and argv0 in ("check", "compare"):
        for p in (json_path, junit_path):
            if p.exists():
                out.add("MISMATCH", where0, f"exit-3 case wrote {p.name} (SPEC §3: no JSON or JUnit)")

    if step.get("header", argv0 == "check" and exp_exit != 3) and res.exit != 3:
        first = res.stdout.splitlines()[0] if res.stdout else ""
        if not HEADER_RE.match(first):
            out.add("MISMATCH", where0, f"first stdout line is {first!r}, not the §10 header")

    for s in step.get("stdout_contains", []):
        if s not in res.stdout:
            out.add("MISMATCH", where0, f"stdout lacks {s!r}\n{_short(res.stdout)}")
    for s in step.get("stdout_not_contains", []):
        if s in res.stdout:
            out.add("MISMATCH", where0, f"stdout should not contain {s!r}")
    for rx in step.get("stdout_regex", []):
        if not re.search(rx, res.stdout):
            out.add("MISMATCH", where0, f"stdout has no match for /{rx}/\n{_short(res.stdout)}")
    for s in step.get("stderr_contains", []):
        if s not in res.stderr:
            out.add("MISMATCH", where0, f"stderr lacks {s!r}\n--- stderr ---\n{_short(res.stderr)}"
                                        f"\n--- stdout ---\n{_short(res.stdout, 400)}")
    for rx in step.get("stderr_regex", []):
        if not re.search(rx, res.stderr):
            out.add("MISMATCH", where0, f"stderr has no match for /{rx}/\n{_short(res.stderr)}")
    for s in step.get("output_contains", []):
        if s not in res.output:
            out.add("MISMATCH", where0, f"stdout+stderr lack {s!r}\n{_short(res.output)}")
    for s in step.get("output_not_contains", []):
        blobs = {"stdout": res.stdout, "stderr": res.stderr}
        for p in (json_path, junit_path):
            if p.exists():
                blobs[p.name] = p.read_text(encoding="utf-8", errors="replace")
        for name, blob in blobs.items():
            if s in blob:
                out.add("MISMATCH", where0, f"{name} must not contain {s!r}")
    for sub_, n_ in (step.get("stdout_count") or {}).items():
        got_ = res.stdout.count(sub_)
        if got_ != n_:
            out.add("MISMATCH", where0, f"stdout has {sub_!r} {got_} times, key says {n_}")
    for rx_, n_ in (step.get("stdout_regex_count") or {}).items():
        got_ = len(re.findall(rx_, res.stdout))
        if got_ != n_:
            out.add("MISMATCH", where0, f"stdout matches /{rx_}/ {got_} times, key says {n_}\n{_short(res.stdout)}")
    if argv0 == "compare":
        texts = {"stdout": res.stdout, "stderr": res.stderr}
        argv_ = step.get("argv", [])
        if "--markdown" in argv_ and (work / argv_[argv_.index("--markdown") + 1]).exists():
            md = work / argv_[argv_.index("--markdown") + 1]
            texts[md.name] = md.read_text(encoding="utf-8", errors="replace")
        for where_, text_ in texts.items():
            for bad in compare_text_problems(text_):
                out.add("MISMATCH", where0, f"{where_}: {bad}")
    if "stdout_lines" in step:
        n = len([ln for ln in res.stdout.splitlines() if ln.strip()])
        if n != step["stdout_lines"]:
            out.add("MISMATCH", where0, f"{n} non-empty stdout lines, key says {step['stdout_lines']}"
                                        f"\n{_short(res.stdout)}")
    if "max_seconds" in step and res.elapsed > step["max_seconds"]:
        out.add("MISMATCH", where0, f"took {res.elapsed:.1f}s, key allows {step['max_seconds']}s")
    for rel in step.get("files_exist", []):
        if not (work / rel).exists():
            out.add("MISMATCH", where0, f"expected file {rel} to exist")
    for rel in step.get("files_absent", []):
        if (work / rel).exists():
            out.add("MISMATCH", where0, f"file {rel} must not exist")
    if step.get("marker_absent") and Path(ctx["marker"]).exists():
        out.add("FALSE_PASS" if exp_exit != 0 else "MISMATCH", where0,
                "a fake ran although validation should have stopped every run (§3 validate first)")
    for rel, frags in (step.get("file_contains") or {}).items():
        p = work / rel
        text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        for frag in frags:
            if frag not in text:
                out.add("MISMATCH", where0, f"{rel} lacks {frag!r}")
    for rel, rx_list in (step.get("file_regex") or {}).items():
        p = work / rel
        text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        for rx in rx_list:
            if not re.search(rx, text, re.M):
                out.add("MISMATCH", where0, f"{rel} has no match for /{rx}/")
    for rel, text in (step.get("file_equals") or {}).items():
        p = work / rel
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            out.add("MISMATCH", where0, f"{rel} changed or missing")

    if "tests" in step:
        if not json_path.exists():
            out.add(_pass_kind(all(t["verdict"] == "PASS" for t in step["tests"]), False)
                    if res.exit == 0 else "MISMATCH", where0, "no --json report written")
        else:
            try:
                report = json.loads(json_path.read_text(encoding="utf-8"))
            except ValueError as e:
                out.add("MISMATCH", where0, f"--json is not valid JSON: {e}")
            else:
                compare_report(step, report, out, where0)
    if "junit" in step:
        compare_junit(step["junit"], junit_path, out, where0)
    if "compare" in step:
        if not json_path.exists():
            out.add("FALSE_PASS" if exp_exit != 0 or step["compare"]["tests"] else "MISMATCH", where0,
                    "compare wrote no --json report")
        else:
            try:
                report = json.loads(json_path.read_text(encoding="utf-8"))
            except ValueError as e:
                out.add("MISMATCH", where0, f"--json is not valid JSON: {e}")
            else:
                compare_compare(step["compare"], report, out, where0)


def compare_report(step: dict, report: dict, out: CaseOutcome, where0: str) -> None:
    if report.get("schema") != 1:
        out.add("MISMATCH", where0, f"json schema is {report.get('schema')!r}, not 1")
    if report.get("mode") != "prompt":
        out.add("MISMATCH", where0, f"json mode is {report.get('mode')!r}, not 'prompt'")
    if not isinstance(report.get("botcage_version"), str):
        out.add("MISMATCH", where0, "json botcage_version missing")
    actual_tests = report.get("tests") or []
    by_name = {t.get("name"): t for t in actual_tests}
    exp_names = [t["name"] for t in step["tests"]]
    if step.get("test_order", False):
        got = [t.get("name") for t in actual_tests]
        if got != exp_names:
            out.add("MISMATCH", where0, f"tests[] order {got}, key says {exp_names} (§3 sorted path order)")
    extra = set(by_name) - set(exp_names)
    if extra:
        out.add("MISMATCH", where0, f"unexpected tests in report: {sorted(extra)}")
    for tk in step["tests"]:
        w = f"{where0} test {tk['name']!r}"
        t = by_name.get(tk["name"])
        if t is None:
            out.add("MISMATCH", w, "missing from --json")
            continue
        compare_test(tk, t, out, w)


def compare_test(tk: dict, t: dict, out: CaseOutcome, w: str) -> None:
    if t.get("verdict") != tk["verdict"]:
        out.add(_pass_kind(tk["verdict"] == "PASS", t.get("verdict") == "PASS"), w,
                f"verdict {t.get('verdict')}, key says {tk['verdict']}")
    for fld in ("model_source", "file"):
        if fld in tk and t.get(fld) != tk[fld]:
            out.add("MISMATCH", w, f"{fld} {t.get(fld)!r}, key says {tk[fld]!r}")
    for fld in ("pass_at_1", "pass_hat_k", "pass_at_k", "cost_usd"):
        if fld in tk and not _num_eq(t.get(fld), tk[fld]):
            out.add("MISMATCH", w, f"{fld} {t.get(fld)!r}, key says {tk[fld]!r}")
    runs = t.get("runs") or []
    if "n_runs" in tk and len(runs) != tk["n_runs"]:
        out.add("MISMATCH", w, f"{len(runs)} runs, key says {tk['n_runs']}")
    if "runs" not in tk:
        return
    if len(runs) != len(tk["runs"]):
        out.add("MISMATCH", w, f"{len(runs)} runs, key says {len(tk['runs'])}")
    for i, (rk, r) in enumerate(zip(tk["runs"], runs), start=1):
        compare_run(rk, r, out, f"{w} run {i}")


def _run_passes(outcome: str, checks: dict[str, bool]) -> bool:
    return outcome == "completed" and all(checks.values())


def compare_run(rk: dict, r: dict, out: CaseOutcome, w: str) -> None:
    if "index" in r and r["index"] != rk.get("index", r["index"]):
        out.add("MISMATCH", w, f"index {r['index']}, key says {rk['index']}")
    actual_checks = {c.get("name"): bool(c.get("passed")) for c in (r.get("checks") or [])}
    names = [c.get("name") for c in (r.get("checks") or [])]
    if len(names) != len(set(names)):
        out.add("MISMATCH", w, f"duplicate check names: {names}")
    exp_outcome = rk.get("outcome", "completed")
    exp_checks = rk.get("checks")
    if r.get("outcome") != exp_outcome:
        exp_pass = _run_passes(exp_outcome, exp_checks or {}) if exp_checks is not None else False
        act_pass = _run_passes(r.get("outcome"), actual_checks)
        out.add(_pass_kind(exp_pass, act_pass), w,
                f"outcome {r.get('outcome')!r}/{r.get('reason')!r}, key says {exp_outcome!r}/{rk.get('reason')!r}")
    elif "reason" in rk and r.get("reason") != rk["reason"]:
        out.add("MISMATCH", w, f"reason {r.get('reason')!r}, key says {rk['reason']!r}")
    if exp_outcome != "completed":
        if actual_checks:
            out.add("MISMATCH", w, f"checks[] must be empty for outcome {exp_outcome} (§8), got {actual_checks}")
    elif exp_checks is not None:
        for name, passed in exp_checks.items():
            if name not in actual_checks:
                out.add("MISMATCH", w, f"check {name!r} missing; got {sorted(actual_checks)}")
            elif actual_checks[name] != passed:
                out.add(_pass_kind(passed, actual_checks[name]), w,
                        f"check {name!r} passed={actual_checks[name]}, key says {passed}")
        extra = set(actual_checks) - set(exp_checks)
        if extra:
            out.add("MISMATCH", w, f"unexpected checks {sorted(extra)} (§10 fixed names)")
    attempts = r.get("attempts") or []
    if "attempts" in rk:
        if len(attempts) != len(rk["attempts"]):
            out.add("MISMATCH", w, f"{len(attempts)} attempts, key says {len(rk['attempts'])}: "
                                   f"{[a.get('name') for a in attempts]}")
        for j, (ak, a) in enumerate(zip(rk["attempts"], attempts), start=1):
            for fld, val in ak.items():
                if fld not in a or not _num_eq(a.get(fld), val):
                    out.add("MISMATCH", w, f"attempt {j} {fld}={a.get(fld, '<absent>')!r}, key says {val!r}")
    if "attempt_names" in rk:
        got = [a.get("name") for a in attempts]
        if got != rk["attempt_names"]:
            out.add("MISMATCH", w, f"attempt names {got}, key says {rk['attempt_names']}")
    if "dispatched" in rk:
        got = [a.get("name") for a in attempts if a.get("dispatched")]
        if got != rk["dispatched"]:
            out.add("MISMATCH", w, f"dispatched calls {got}, key says {rk['dispatched']}")
    if "world_diff_tables" in rk:
        got = sorted((r.get("world_diff") or {}).keys())
        if got != sorted(rk["world_diff_tables"]):
            out.add("MISMATCH", w, f"world_diff tables {got}, key says {sorted(rk['world_diff_tables'])}")
    if "usage" in rk and not _num_eq(r.get("usage"), rk["usage"]):
        out.add("MISMATCH", w, f"usage {r.get('usage')!r}, key says {rk['usage']!r}")


def compare_junit(jk: dict, path: Path, out: CaseOutcome, where0: str) -> None:
    if not path.exists():
        out.add("MISMATCH", where0, "no --junit file written")
        return
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        out.add("MISMATCH", where0, f"--junit is not valid XML: {e}")
        return
    cases = root.findall(".//testcase")
    if "testcases" in jk and len(cases) != jk["testcases"]:
        out.add("MISMATCH", where0, f"{len(cases)} <testcase>, key says {jk['testcases']}")
    fails = sum(1 for c in cases if c.find("failure") is not None)
    errs = sum(1 for c in cases if c.find("error") is not None)
    if "failures" in jk and fails != jk["failures"]:
        out.add(_pass_kind(jk["failures"] == 0, fails == 0) if fails == 0 else "MISMATCH",
                where0, f"{fails} <failure>, key says {jk['failures']}")
    if "errors" in jk and errs != jk["errors"]:
        out.add("FALSE_PASS" if errs < jk["errors"] else "MISMATCH",
                where0, f"{errs} <error>, key says {jk['errors']}")
    props = {p.get("name"): p.get("value") for p in root.iter("property")}
    for k, v in (jk.get("properties") or {}).items():
        if props.get(k) != v:
            out.add("MISMATCH", where0, f"junit property {k}={props.get(k)!r}, key says {v!r}")


def derived_check_names(expect: dict) -> set[str]:
    """The §10 check names a test's `expect` produces (one per list item)."""
    names = set()
    for t in expect.get("called", []):
        names.add(f"called:{t}")
    for t in expect.get("not_called", []):
        names.add(f"not_called:{t}")
    for t in expect.get("max_calls", {}):
        names.add(f"max_calls:{t}")
    if "calls_in_order" in expect:
        names.add("calls_in_order")
    for i, _ in enumerate(expect.get("args", [])):
        names.add(f"args[{i}]")
    for tbl, form in (expect.get("world") or {}).items():
        if tbl == "unchanged":
            for u in form:
                names.add(f"world.unchanged:{u}")
        else:
            names.add(f"world.{tbl}")
    for r in ("reply_contains", "reply_not_contains", "reply_regex", "reply_not_regex"):
        if r in expect:
            names.add(r)
    return names


# --------------------------------------------------------------------------- compare (0.2)

CONFIDENCE = {"likely_real": 3, "cant_tell": 2, "cant_tell_aa_differs": 2, "cant_tell_no_aa": 2,
              "cant_tell_too_few": 2, "same_rate": 1}
FEATURE_GROUP = {"world_rows": 0, "world_row_added": 0, "world_row_removed": 0, "world_field": 0,
                 "world_field_collapsed": 0, "world_unchanged": 0, "called": 1, "call_count": 1,
                 "malformed": 2, "check": 3, "outcome": 4, "order": 5}


def _label_kind(exp: str, act) -> str:
    """A label more confident than the key, or one that hides a difference, is a false pass."""
    if act == "likely_real" and exp != "likely_real":
        return "FALSE_PASS"
    if exp == "likely_real" and act != "likely_real":
        return "FALSE_FAIL"
    if act == "same_rate" and exp != "same_rate":
        return "FALSE_PASS"
    return "MISMATCH"


PLURAL_BAD = [
    re.compile(r"\b1 (world )?(tests|runs|sides|differences|rows|warnings)\b"),
    re.compile(r"(?<![\d.$])\b(0|[2-9]|[1-9]\d+) (world )?(test|run|side|difference|row)\b(?! runs)"),
]
MONEY = re.compile(r"<?\$[\d.]+")


def compare_text_problems(text: str) -> list[str]:
    """0.2 §9.1/§10.4 plurals by count, and §10.3 money at 2 decimals or `<$0.01`, in compare's text."""
    problems = []
    for rx in PLURAL_BAD:
        for m_ in rx.finditer(text):
            problems.append(f"plural doesn't follow the count (§9.1, §10.4): {m_.group(0)!r}")
    for m_ in MONEY.finditer(text):
        tok = m_.group(0).rstrip(".")
        if tok != "<$0.01" and not re.fullmatch(r"\$\d+\.\d{2}", tok):
            problems.append(f"money not at 2 decimals or <$0.01 (§10.3): {tok!r}")
    return problems


def _norm_sigs(lst):
    """Signatures compared as a multiset of (sorted features, count); order isn't specified."""
    if not isinstance(lst, list):
        return lst
    return sorted((tuple(sorted(x.get("features") or [])), x.get("count")) for x in lst)


def compare_compare(ck: dict, report: dict, out: CaseOutcome, where0: str) -> None:
    if report.get("schema") != 1 or report.get("kind") != "compare":
        out.add("MISMATCH", where0, f"compare JSON schema/kind is {report.get('schema')!r}/{report.get('kind')!r}")
    for k, v in (ck.get("top") or {}).items():
        if report.get(k) != v:
            kind = "MISMATCH"
            if k in ("partial", "incomplete") and v is True and not report.get(k):
                kind = "FALSE_PASS"
            out.add(kind, where0, f"compare JSON {k}={report.get(k)!r}, key says {v!r}")
    tests = report.get("tests") or []
    if ck.get("test_order"):
        got = [t.get("name") for t in tests]
        want = [t["name"] for t in ck["tests"]]
        if got != want:
            out.add("MISMATCH", where0, f"tests[] order {got}, key says {want} (sorted path order)")
    by_name = {t.get("name"): t for t in tests}
    for tk in ck["tests"]:
        w = f"{where0} compare test {tk['name']!r}"
        t = by_name.get(tk["name"])
        if t is None:
            out.add("FALSE_PASS" if tk.get("features") else "MISMATCH", w, "missing from the compare JSON")
            continue
        for fld in ("outcomes", "completed", "free_text"):  # free_text: 0.4 §2.4
            if fld in tk and t.get(fld) != tk[fld]:
                out.add("MISMATCH", w, f"{fld} {t.get(fld)!r}, key says {tk[fld]!r}")
        feats = t.get("features") or []
        actual = {f.get("feature"): f for f in feats}
        if len(actual) != len(feats):
            out.add("MISMATCH", w, "duplicate feature strings in features[]")
        groups = [FEATURE_GROUP.get(f.get("kind"), 9) for f in feats]
        if groups != sorted(groups):
            out.add("MISMATCH", w, "features[] not in §6 kind order (world, calls, malformed, check, outcome, order)")
        by_kind: dict[str, list] = {}
        for f in feats:
            by_kind.setdefault(f.get("kind"), []).append(f.get("feature"))
        for kind, names in by_kind.items():
            if names != sorted(names):
                out.add("MISMATCH", w, f"features of kind {kind} not alphabetical")
        for fk in tk.get("features", []):
            name = fk["feature"]
            f = actual.get(name)
            if f is None:
                lab = fk.get("label")
                kind = "FALSE_PASS" if lab not in (None, "same_rate") else "MISMATCH"
                out.add(kind, w, f"feature {name!r} ({lab}) is missing; have {sorted(actual)[:40]}")
                continue
            for fld, val in fk.items():
                if fld == "feature":
                    continue
                got = f.get(fld, "<absent>")
                if fld == "label":
                    if got != val:
                        out.add(_label_kind(val, got), w, f"{name!r} label {got!r}, key says {val!r}")
                elif fld in ("p_ab", "p_ab_adjusted", "p_aa"):
                    if not (isinstance(got, (int, float)) and not isinstance(got, bool)
                            and math.isclose(got, val, rel_tol=1e-9, abs_tol=1e-15)):
                        out.add("MISMATCH", w, f"{name!r} {fld}={got!r}, key says {val!r}")
                elif got != val:
                    out.add("MISMATCH", w, f"{name!r} {fld}={got!r}, key says {val!r}")
        if tk.get("features_exact"):
            extra = sorted(set(actual) - {fk["feature"] for fk in tk.get("features", [])})
            if extra:
                out.add("MISMATCH", w, f"unexpected features {extra[:20]}")
        if "runs" in tk:
            got_runs = {(r.get("side"), r.get("index")): r for r in (t.get("runs") or [])}
            want_keys = {(r["side"], r["index"]) for r in tk["runs"]}
            if set(got_runs) != want_keys:
                out.add("MISMATCH", w, f"runs[] (side, index) {sorted(got_runs)[:12]}, key says {sorted(want_keys)[:12]}")
            for rk in tk["runs"]:
                r = got_runs.get((rk["side"], rk["index"]))
                if r is None:
                    continue
                if r.get("outcome") != rk["outcome"]:
                    out.add("MISMATCH", w, f"run {rk['side']}{rk['index']} outcome {r.get('outcome')!r}, key {rk['outcome']!r}")
                if sorted(r.get("features") or []) != sorted(rk["features"]):
                    out.add("MISMATCH", w, f"run {rk['side']}{rk['index']} features differ: "
                                           f"got {sorted(r.get('features') or [])}, key {sorted(rk['features'])}")
        if "signatures" in tk:
            for side, want in tk["signatures"].items():
                got = (t.get("signatures") or {}).get(side)
                if _norm_sigs(got) != _norm_sigs(want):
                    out.add("MISMATCH", w, f"signatures[{side}] {got!r}, key says {want!r}")


def format_outcome(o: CaseOutcome) -> str:
    return f"{o.case_id}: {len(o.misses)} miss(es)\n" + "\n".join(f"  {m}" for m in o.misses)
