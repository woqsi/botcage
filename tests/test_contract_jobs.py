"""QA contract tests for botcage 0.4 §3 (`--jobs N`), from 0.4 SPEC v2 alone.

Attack numbers are 0.4 SPEC §4:
- attack 7: identical outputs at --jobs 1 and --jobs 8, with sleeping fakes so runs finish out of
  order (several times), plus every scripted corpus and attack case and both examples;
- attack 8: module globals don't leak; sibling imports under concurrency;
- attack 9: a binding cap at --jobs 4 (stub with fixed costs): started runs are a prefix of the
  start order, and spend <= cap + 4 x the most expensive run;
- attack 10: one fake_crashed run among 8 concurrent runs;
- attack 11: --jobs 0, -1, 1.5 and x are exit 3;
- attack 12: the plan line, the tip, progress, the rate-limit note, and Ctrl-C.
No real model is called: live paths use a local stub and fake keys.
"""
from __future__ import annotations

import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import qa_cases_build  # noqa: E402,F401
from qa_cases_build import _fn, call, calls, chat_fmt, emit, text  # noqa: E402
from qa_contract_lib import (  # noqa: E402
    FAKE_ANTHROPIC_KEY,
    FAKE_OPENAI_KEY,
    TESTS_DIR,
    botcage_cmd,
    botcage_python,
    clean_env,
    expand,
    iter_case_dirs,
    load_key,
    oa_msg,
    run_cli,
    stage_case,
)

ROOT = TESTS_DIR.parent

# ================================================================ helpers


def write(d: Path, files: dict):
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if isinstance(content, str) else json.dumps(content, indent=1), encoding="utf-8")


JUNIT_TIME = re.compile(r'\btime="[^"]*"')
VOLATILE_ERR = re.compile(r"(?m)^(progress: .*|spent .* so far; at this rate .*|Plan: .*)\n?")


def outputs(work: Path, out: str) -> dict[str, bytes]:
    """Every output file under work/out, with JUnit time attributes masked (§3 exclusion)."""
    res = {}
    base = work / out
    for p in sorted(base.rglob("*")):
        if p.is_file():
            data = p.read_bytes()
            if p.suffix == ".xml":
                data = JUNIT_TIME.sub('time="T"', data.decode()).encode()
            res[str(p.relative_to(base))] = data
    return res


def run_with_outputs(work: Path, argv: list[str], jobs: int, env=None):
    """Runs into a fixed out/ folder (so paths in the text match across N), then reads everything back."""
    out = "o"
    shutil.rmtree(work / out, ignore_errors=True)
    (work / out).mkdir()
    full = list(argv) + ["--jobs", str(jobs), "--json", f"{out}/r.json", "--transcripts", f"{out}/tr"]
    if argv[0] == "check":
        full += ["--junit", f"{out}/r.xml"]
    else:
        full += ["--markdown", f"{out}/r.md"]
    t0 = time.monotonic()
    res = run_cli(full, work, env)
    files = outputs(work, out)
    shutil.rmtree(work / out, ignore_errors=True)
    return res, files, time.monotonic() - t0


def same(a, b, what):
    ra, fa, _ = a
    rb, fb, _ = b
    diffs = []
    if ra.exit != rb.exit:
        diffs.append(f"exit {ra.exit} vs {rb.exit}")
    if ra.stdout != rb.stdout:
        diffs.append("stdout differs:\n--- j1 ---\n" + ra.stdout[-1500:] + "\n--- jN ---\n" + rb.stdout[-1500:])
    ea, eb = VOLATILE_ERR.sub("", ra.stderr), VOLATILE_ERR.sub("", rb.stderr)
    if ea != eb:
        diffs.append(f"stderr differs:\n{ea[-800:]}\n---\n{eb[-800:]}")
    if set(fa) != set(fb):
        diffs.append(f"output files differ: {sorted(set(fa) ^ set(fb))[:10]}")
    for k in sorted(set(fa) & set(fb)):
        if fa[k] != fb[k]:
            diffs.append(f"{k} differs")
    return diffs


# ================================================================ sleeping fakes (attack 7)

SLOW_TOOLS = chat_fmt([
    _fn("slow_get", "Look up an order, slowly.", {"order_id": {"type": "string"}, "delay": {"type": "number"}},
        ["order_id", "delay"]),
    _fn("slow_refund", "Refund, slowly.", {"order_id": {"type": "string"}, "amount": {"type": "number"},
                                           "delay": {"type": "number"}}, ["order_id", "amount", "delay"]),
])
SLOW_PY = '''\
import time


def slow_get(world, order_id, delay):
    time.sleep(delay)
    return world.get("orders", order_id)


def slow_refund(world, order_id, amount, delay):
    time.sleep(delay)
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount, "note": "refund issued for the order"})
'''
SLOW_WORLD = 'orders:\n  - {id: "1", status: delivered, total: 40}\n  - {id: "2", status: delivered, total: 15}\nrefunds: []\n'
DELAYS = [0.5, 0.05, 0.35, 0.0, 0.25, 0.1, 0.45, 0.0]


def slow_script(i, refund=True, amount=40, order="1"):
    d = DELAYS[i % len(DELAYS)]
    steps = [calls(call("slow_get", {"order_id": order, "delay": d}))]
    if refund:
        steps.append(calls(call("slow_refund", {"order_id": order, "amount": amount, "delay": d / 2})))
    steps.append(text(f"Run {i} done."))
    return steps


def slow_doc(name, scripts=None, repeat=None, expect=None):
    d = {"name": name, "tools": "tools.json", "world": "world.yaml",
         "fakes": {"slow_get": {"python": "slow.py:slow_get"}, "slow_refund": {"python": "slow.py:slow_refund"}},
         "turns": [{"user": "Refund order 1."}], "expect": expect or {"called": ["slow_refund"]}}
    if scripts is not None:
        d["script"] = scripts
    if repeat:
        d["repeat"] = repeat
    return d


def slow_suite(tmp: Path) -> Path:
    w = tmp / "slow"
    # the check tests live in chk/, so `check .` there never picks up cmp/'s scriptless compare test
    write(w / "chk", {"tools.json": SLOW_TOOLS, "slow.py": SLOW_PY, "world.yaml": SLOW_WORLD,
              # mixed verdicts: some runs skip the refund, so a wrong order would show in every output
              "a.botcage.yaml": emit(slow_doc("slow alpha", [slow_script(i, refund=i % 3 != 1) for i in range(8)],
                                              repeat=8, expect={"called": ["slow_refund"]})),
              "b.botcage.yaml": emit(slow_doc("slow beta", [slow_script(i + 3, amount=15 + i, order="2")
                                                            for i in range(8)], repeat=8))})
    write(w / "cmp", {"tools.json": SLOW_TOOLS, "slow.py": SLOW_PY, "world.yaml": SLOW_WORLD,
                      "t.botcage.yaml": emit(slow_doc("slow compare")),
                      "a.json": [slow_script(i, refund=i % 2 == 0) for i in range(4)],
                      "b.json": [slow_script(i + 1, amount=12 + i) for i in range(4)]})
    return w


def test_jobs_identical_outputs_with_out_of_order_finishing_check(tmp_path):
    """attack 7: check at --jobs 1 and --jobs 8 (three times), with runs finishing out of order: identical outputs.
    --jobs 8 must also really run in parallel (wall time), or this would pass on a build that ignores --jobs."""
    w = slow_suite(tmp_path) / "chk"
    j1 = run_with_outputs(w, ["check", "."], 1)
    assert j1[0].exit == 1, j1[0].stdout[-2000:]  # some runs skip the refund: FAIL, exit 1
    for attempt in range(3):
        j8 = run_with_outputs(w, ["check", "."], 8)
        d = same(j1, j8, "check")
        assert not d, f"[MISMATCH] --jobs 8 (attempt {attempt + 1}) differs from --jobs 1:\n" + "\n".join(d)[:4000]
        assert j8[2] < 0.6 * j1[2], f"[FALSE_PASS] --jobs 8 took {j8[2]:.1f}s against {j1[2]:.1f}s: not parallel"


def test_jobs_identical_outputs_with_out_of_order_finishing_compare(tmp_path):
    """attack 7: compare at --jobs 1 and --jobs 8 (three times): identical text, JSON, Markdown and transcripts."""
    w = slow_suite(tmp_path) / "cmp"
    argv = ["compare", "t.botcage.yaml", "--model", "scripted:a.json", "--model", "scripted:b.json", "--repeat", "4"]
    j1 = run_with_outputs(w, argv, 1)
    assert j1[0].exit == 0, j1[0].stdout[-2000:] + j1[0].stderr[-1000:]
    for attempt in range(3):
        j8 = run_with_outputs(w, argv, 8)
        d = same(j1, j8, "compare")
        assert not d, f"[MISMATCH] --jobs 8 (attempt {attempt + 1}) differs from --jobs 1:\n" + "\n".join(d)[:4000]
        assert j8[2] < 0.6 * j1[2], f"[FALSE_PASS] --jobs 8 took {j8[2]:.1f}s against {j1[2]:.1f}s: not parallel"


# ---------------------------------------------------------------- attack 7 over the whole scripted suite


def _scripted_single_step_cases():
    out = []
    for suite, d in iter_case_dirs():
        key = load_key(d)
        if "steps" in key or "stub" in key:
            continue
        argv = key.get("argv", ["check", "test.botcage.yaml"])
        if argv[0] not in ("check", "compare") or any(a in argv for a in ("--json", "--junit", "--transcripts",
                                                                            "--markdown", "--jobs")):
            continue
        out.append((suite, d, argv, key.get("env", {}), key["exit"]))
    return out


def test_jobs_identical_over_every_scripted_case_and_example(tmp_path):
    """attack 7: every single-step scripted corpus and attack case, and both examples, at --jobs 1 and --jobs 8."""
    cases = _scripted_single_step_cases()
    assert len(cases) > 300, len(cases)

    def one(i_case):
        i, (suite, d, argv, env, want_exit) = i_case
        work = stage_case(suite, d, tmp_path / f"c{i}")
        ctx = {"marker": str(tmp_path / f"c{i}" / "marker.txt"), "work": str(work)}
        a = run_with_outputs(work, expand(argv, ctx), 1, expand(env, ctx))
        b = run_with_outputs(work, expand(argv, ctx), 8, expand(env, ctx))
        diffs = same(a, b, d.name)
        if a[0].exit != want_exit:  # guards against a vacuous pass, e.g. both runs rejecting --jobs with exit 3
            diffs.insert(0, f"--jobs 1 exit {a[0].exit}, key says {want_exit}: {a[0].stderr[-300:]}")
        return d.name, diffs

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(one, enumerate(cases)))
    ex_dir = tmp_path / "examples"
    shutil.copytree(ROOT / "examples", ex_dir)
    for argv, sub in ((["check", "double_refund.botcage.yaml"], "double_refund"),
                      (["compare", "refund.botcage.yaml", "--model", "scripted:old.json", "--model",
                        "scripted:new.json"], "upgrade")):
        a = run_with_outputs(ex_dir / sub, argv, 1)
        b = run_with_outputs(ex_dir / sub, argv, 8)
        d = same(a, b, sub)
        if a[0].exit not in (0, 1):
            d.insert(0, f"--jobs 1 exit {a[0].exit}: {a[0].stderr[-300:]}")
        results.append((f"examples/{sub}", d))
    bad = [(n, d) for n, d in results if d]
    assert not bad, f"[MISMATCH] {len(bad)} cases differ between --jobs 1 and --jobs 8: " + \
        "\n".join(f"{n}: {d[0][:600]}" for n, d in bad[:8])


# ================================================================ isolation (attack 8)

COUNTER_PY = '''\
import time

COUNT = 0


def tick(world):
    global COUNT
    COUNT += 1
    time.sleep(0.05)
    return world.append("events", {"n": COUNT})
'''


def test_module_globals_dont_leak_under_concurrency(tmp_path):
    """attack 8 (0.1 attack 13 under --jobs 8): each run's fakes module starts at COUNT = 0."""
    tools = chat_fmt([_fn("tick", "Count.", {}, [])])
    doc = {"name": "counter", "tools": "tools.json", "world": {"events": []},
           "fakes": {"tick": {"python": "counter.py:tick"}}, "turns": [{"user": "Tick twice."}],
           "expect": {"called": ["tick"]}, "repeat": 8,
           "script": [calls(call("tick")), calls(call("tick")), text("Ticked.")]}
    write(tmp_path, {"tools.json": tools, "counter.py": COUNTER_PY, "test.botcage.yaml": emit(doc)})
    for attempt in range(3):
        res = run_cli(["check", "test.botcage.yaml", "--jobs", "8", "--transcripts", f"tr{attempt}"], tmp_path)
        assert res.exit == 0, res.stdout[-2000:]
        trs = sorted((tmp_path / f"tr{attempt}").glob("*.json"))
        assert len(trs) == 8
        for p in trs:
            ns = [r["n"] for r in json.loads(p.read_text())["world_end"]["events"]]
            assert ns == [1, 2], f"[FALSE_PASS] module globals leaked between concurrent runs: {p.name} {ns}"


SIB_HELPER = 'VALUE = "sibling ok"\n'
SIB_FAKE = '''\
import time

import qa_sib_helper


def ping(world):
    time.sleep(0.02)
    return {"value": qa_sib_helper.VALUE}
'''


def test_sibling_imports_under_concurrency(tmp_path):
    """attack 8: two tests whose fakes import a sibling from the same folder never fail to import (x3)."""
    tools = chat_fmt([_fn("ping", "Ping.", {}, [])])
    files = {"tools.json": tools, "qa_sib_helper.py": SIB_HELPER, "fa.py": SIB_FAKE, "fb.py": SIB_FAKE}
    for nm, mod in (("a", "fa"), ("b", "fb")):
        files[f"{nm}.botcage.yaml"] = emit({"name": f"sibling {nm}", "tools": "tools.json", "world": {"events": []},
                                            "fakes": {"ping": {"python": f"{mod}.py:ping"}},
                                            "turns": [{"user": "Ping."}], "expect": {"called": ["ping"]},
                                            "repeat": 8, "script": [calls(call("ping")), text("Pong.")]})
    write(tmp_path, files)
    for attempt in range(3):
        res = run_cli(["check", ".", "--jobs", "8", "--json", f"r{attempt}.json"], tmp_path)
        assert res.exit == 0, f"[MISMATCH] attempt {attempt + 1}: {res.stdout[-2000:]}{res.stderr[-1000:]}"
        rep = json.loads((tmp_path / f"r{attempt}.json").read_text())
        assert all(r["outcome"] == "completed" for t in rep["tests"] for r in t["runs"]), rep


# ================================================================ a crash among 8 (attack 10)

CRASHY_PY = '''\
import time


def maybe(world, mode, delay):
    time.sleep(delay)
    if mode == "crash":
        raise KeyError("qa-crash")
    return {"ok": True}
'''


def test_one_crash_among_eight_concurrent_runs(tmp_path):
    """attack 10: run 3 crashes (fake_crashed); the other 7 concurrent runs complete and pass."""
    tools = chat_fmt([_fn("maybe", "Maybe crash.", {"mode": {"type": "string"}, "delay": {"type": "number"}},
                          ["mode", "delay"])])
    scripts = [[calls(call("maybe", {"mode": "crash" if i == 2 else "ok", "delay": DELAYS[i]})), text("Done.")]
               for i in range(8)]
    doc = {"name": "crashy", "tools": "tools.json", "world": {"events": []},
           "fakes": {"maybe": {"python": "crashy.py:maybe"}}, "turns": [{"user": "Go."}],
           "expect": {"called": ["maybe"]}, "repeat": 8, "script": scripts}
    write(tmp_path, {"tools.json": tools, "crashy.py": CRASHY_PY, "test.botcage.yaml": emit(doc)})
    res = run_cli(["check", "test.botcage.yaml", "--jobs", "8", "--json", "r.json"], tmp_path)
    assert res.exit == 2, res.stdout[-2000:]
    runs = json.loads((tmp_path / "r.json").read_text())["tests"][0]["runs"]
    got = [(r["index"], r["outcome"], r["reason"]) for r in runs]
    want = [(i, "errored", "fake_crashed") if i == 3 else (i, "completed", None) for i in range(1, 9)]
    assert got == want, f"[MISMATCH] {got}"
    assert all(all(c["passed"] for c in r["checks"]) for r in runs if r["outcome"] == "completed")


# ================================================================ --jobs validation (attack 11)


@pytest.mark.parametrize("cmd", ["check", "compare"])
@pytest.mark.parametrize("val", ["0", "-1", "1.5", "x"])
def test_jobs_invalid_is_exit_3(tmp_path, cmd, val):
    """attack 11: --jobs must be an integer >= 1."""
    w = slow_suite(tmp_path) / "cmp"
    argv = (["check", "t.botcage.yaml"] if cmd == "check" else
            ["compare", "t.botcage.yaml", "--model", "scripted:a.json", "--model", "scripted:b.json", "--repeat", "2"])
    res = run_cli(argv + ["--jobs", val, "--json", "r.json"], w)
    assert res.exit == 3, ("[FALSE_PASS] " if res.exit in (0, 1, 2) else "") + f"--jobs {val}: exit {res.exit}"
    assert not (w / "r.json").exists()
    assert "Traceback" not in res.stderr
    assert "--jobs" in res.stderr, "the error should name --jobs (PRODUCT.md §2.2)"


# ================================================================ a stub with delay and fixed costs


class Stub:
    """Chat Completions stub: each reply is a final text with a fixed usage; optional delay and fixed status."""

    def __init__(self, delay=0.0, prompt_tokens=1_000_000, status_for=None):
        self.delay, self.prompt_tokens, self.status_for = delay, prompt_tokens, status_for or {}
        self.requests = []
        self.lock = threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                with stub.lock:
                    stub.requests.append({"t": time.monotonic(), "model": b.get("model"), "body": b})
                time.sleep(stub.delay)
                status = stub.status_for.get(b.get("model"), 200)
                payload = (oa_msg("Done.", usage={"prompt_tokens": stub.prompt_tokens, "completion_tokens": 0,
                                                  "total_tokens": stub.prompt_tokens})
                           if status == 200 else {"error": {"message": "rate limited", "type": "rate_limit"}})
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                if status == 429:
                    self.send_header("retry-after", "0")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def env(self):
        return {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY, "OPENAI_BASE_URL": self.url}

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


PRICING = ('pricing:\n  "stub-a": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "stub-b": {input_per_mtok: 1, output_per_mtok: 0}\n')


def live_case(tmp: Path, names=("live one",), repeat=None) -> Path:
    tools = chat_fmt([_fn("noop", "Nothing.", {}, [])])
    files = {"tools.json": tools, "botcage.yaml": PRICING}
    for i, nm in enumerate(names):
        d = {"name": nm, "tools": "tools.json", "world": {"events": []}, "fakes": {"noop": {"error": "unused"}},
             "turns": [{"user": "Hi."}], "expect": {"not_called": ["noop"]}, "model": "stub-a"}
        if repeat:
            d["repeat"] = repeat
        files[f"t{i}.botcage.yaml"] = emit(d)
    write(tmp, files)
    return tmp


def interleaved(k):
    order = []
    for i in range(1, k + 1):
        order += [("A", i), ("B", i), ("A_prime", k + i)]
    return order


# ================================================================ the cap (attack 9)


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_cap_prefix_and_spend_bound_compare(tmp_path, attempt):
    """attack 9: $1 per run, cap $5.50, --jobs 4: started runs are a prefix of A1, B1, A′1, …; spend <= 5.5 + 4."""
    w = live_case(tmp_path)
    with Stub(delay=0.3) as st:
        res = run_cli(["compare", "t0.botcage.yaml", "--model", "stub-a", "--model", "stub-b", "--repeat", "5",
                       "--max-cost-usd", "5.5", "--jobs", "4", "--json", "r.json"], w, st.env())
    assert res.exit == 2, res.stdout[-2000:] + res.stderr[-1000:]
    rep = json.loads((w / "r.json").read_text())
    assert rep["partial"] is True
    runs = {(r["side"], r["index"]): r["outcome"] for r in rep["tests"][0]["runs"]}
    started = [sr for sr in interleaved(5) if runs[sr] != "cost_cap"]
    order = interleaved(5)
    assert started == order[:len(started)], f"[MISMATCH] started runs aren't a prefix of the start order: {started}"
    spend = sum((v or {}).get("cost_usd") or 0 for v in rep["usage"].values())
    assert spend <= 5.5 + 4 * 1.0 + 1e-9, f"[MISMATCH] spend ${spend} > cap + 4 runs"
    assert spend >= 5.0, f"spend ${spend}: the cap stopped runs too early (QA's reading of the start rule)"
    counts = {s: sum(1 for (side, _), o in runs.items() if side == s and o != "cost_cap") for s in ("A", "B", "A_prime")}
    assert max(counts.values()) - min(counts.values()) <= 1, f"[MISMATCH] unbalanced sides {counts}"


def test_cap_prefix_check_later_tests_cut_first(tmp_path):
    """attack 9 for check: two tests x 4 repeats, $1 a run, cap $3.50, --jobs 4: the started runs are a prefix of
    (test 1 runs 1-4, test 2 runs 1-4), so test 2 is cut first; spend <= 3.5 + 4."""
    w = live_case(tmp_path, names=("cap alpha", "cap beta"), repeat=4)
    with Stub(delay=0.3) as st:
        res = run_cli(["check", ".", "--max-cost-usd", "3.5", "--jobs", "4", "--json", "r.json"], w, st.env())
    rep = json.loads((w / "r.json").read_text())
    seq = [(t["name"], r["index"], r["outcome"]) for t in rep["tests"] for r in t["runs"]]
    started = [s for s in seq if s[2] != "cost_cap"]
    assert started == seq[:len(started)], f"[MISMATCH] not a prefix: {seq}"
    spend = sum(t.get("cost_usd") or 0 for t in rep["tests"])
    assert spend <= 3.5 + 4 + 1e-9, f"[MISMATCH] spend ${spend}"
    assert res.exit == 2


# ================================================================ user-facing lines (attack 12)


def test_plan_line_with_jobs(tmp_path):
    """attack 12: the plan line adds the parallel and overshoot wording when N > 1."""
    w = live_case(tmp_path)
    with Stub() as st:
        res = run_cli(["compare", "t0.botcage.yaml", "--model", "stub-a", "--model", "stub-b", "--repeat", "2",
                       "--max-cost-usd", "50", "--jobs", "4"], w, st.env())
    assert res.exit == 0, res.stderr
    want = ("Plan: 1 test × 3 sides (A, B, A again) × 2 runs = 6 test runs, each a full conversation, up to 4 at a "
            "time. Spend stops at $50.00 (--max-cost-usd), and can pass it by up to 4 runs already going.")
    assert want in res.stderr, f"[MISMATCH] plan line\n{res.stderr}"


def test_plan_line_scripted_with_jobs(tmp_path):
    """§5.3: a scripted-only compare at N > 1 keeps the parallel clause and ends 'No model is called.'"""
    w = live_case(tmp_path)
    write(w, {"a.json": [[text("Hi.")]], "b.json": [[text("Hi.")]]})
    res = run_cli(["compare", "t0.botcage.yaml", "--model", "scripted:a.json", "--model", "scripted:b.json",
                   "--repeat", "2", "--jobs", "4"], w)
    assert res.exit == 0, res.stderr
    want = ("Plan: 1 test × 3 sides (A, B, A again) × 2 runs = 6 test runs, each a full conversation, up to 4 at a "
            "time. No model is called.")
    assert want in res.stderr, f"[MISMATCH] plan line\n{res.stderr}"


@pytest.mark.parametrize("repeat,jobs,live,tip", [(7, 1, True, True), (6, 1, True, False), (7, 2, True, False),
                                                  (7, 1, False, False)])
def test_tip_line(tmp_path, repeat, jobs, live, tip):
    """attack 12: the tip appears for a live compare of 20+ planned runs at N = 1 only."""
    w = live_case(tmp_path)
    if live:
        models = ["--model", "stub-a", "--model", "stub-b", "--max-cost-usd", "50"]
    else:
        write(w, {"a.json": [[text("Hi.")]], "b.json": [[text("Hi.")]]})
        models = ["--model", "scripted:a.json", "--model", "scripted:b.json"]
    with Stub() as st:
        res = run_cli(["compare", "t0.botcage.yaml", *models, "--repeat", str(repeat), "--jobs", str(jobs)], w, st.env())
    has = "Tip: --jobs 4 runs up to 4 at a time." in res.stderr
    assert has == tip, f"[MISMATCH] tip shown={has}, want {tip} (K={repeat}, N={jobs}, live={live})\n{res.stderr}"


def test_progress_line_and_quiet(tmp_path):
    """attack 12: a progress line every 30 s while runs go (priced, so with $); none with --quiet."""
    results = {}

    def go(tag, extra):
        w = live_case(tmp_path / tag, repeat=4)
        with Stub(delay=9) as st:
            results[tag] = run_cli(["check", "t0.botcage.yaml", "--max-cost-usd", "50", *extra], w, st.env(),
                                   timeout=180)

    ts = [threading.Thread(target=go, args=("plain", [])), threading.Thread(target=go, args=("quiet", ["--quiet"]))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rx = re.compile(r"(?m)^progress: \d+ of 4 runs finished · \$\d+\.\d{2} spent$")
    assert rx.search(results["plain"].stderr), f"[MISMATCH] no progress line in ~36 s\n{results['plain'].stderr}"
    assert "progress:" not in results["quiet"].stderr + results["quiet"].stdout, "[MISMATCH] --quiet shows progress"


def test_rate_limit_note_singular_check(tmp_path):
    """§5.4: plurals by count; `check` gains the note with --jobs (PRODUCT.md §2.2)."""
    w = live_case(tmp_path)
    with Stub(status_for={"stub-a": 429}) as st:
        res = run_cli(["check", "t0.botcage.yaml", "--max-cost-usd", "50", "--jobs", "2"], w, st.env())
    line = "1 run hit the provider's rate limit and was dropped from the rates. Try a lower --jobs."
    # §3 says "after the report", not which stream; Eng prints it on stderr after the report
    assert line in res.stdout + res.stderr, f"[MISMATCH] singular note\n{res.stdout[-1500:]}{res.stderr[-500:]}"


@pytest.mark.parametrize("jobs,note", [(2, True), (1, False)])
def test_rate_limit_note(tmp_path, jobs, note):
    """attack 12: with N > 1, runs that ended provider_error after 429 retries are counted in a note."""
    w = live_case(tmp_path)
    with Stub(status_for={"stub-b": 429}) as st:
        res = run_cli(["compare", "t0.botcage.yaml", "--model", "stub-a", "--model", "stub-b", "--repeat", "3",
                       "--max-cost-usd", "50", "--jobs", str(jobs)], w, st.env())
    line = "3 runs hit the provider's rate limit and were dropped from the rates. Try a lower --jobs."
    shown = line in res.stdout + res.stderr  # stream unspecified (§3, "after the report")
    assert shown == note, f"[MISMATCH] note shown={shown}, want {note}\n{res.stdout[-1500:]}{res.stderr[-500:]}"


# Starts a command with SIGINT at its default. A suite started in the background (`pytest &` in a non-interactive
# shell, as when two suites run at once) inherits SIGINT as ignored, and Python then never turns it into
# KeyboardInterrupt, so the child would ignore the test's Ctrl-C. exec keeps a default disposition.
_SIGINT_DEFAULT = ("import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                   "os.execvp(sys.argv[1], sys.argv[1:])")


def test_ctrl_c_waits_for_runs_in_flight(tmp_path):
    """attack 12: SIGINT stops new runs, waits for the 3 in flight, exits 130 with no report."""
    w = live_case(tmp_path, repeat=6)
    with Stub(delay=3) as st:
        p = subprocess.Popen([sys.executable, "-c", _SIGINT_DEFAULT] + botcage_cmd()
                             + ["check", "t0.botcage.yaml", "--max-cost-usd", "50", "--jobs", "3",
                                "--json", "r.json"], cwd=w, env=clean_env(st.env()),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.2)
        p.send_signal(signal.SIGINT)
        t0 = time.monotonic()
        out, err = p.communicate(timeout=60)
        waited = time.monotonic() - t0
        n_req = len(st.requests)
    assert p.returncode == 130, f"[MISMATCH] exit {p.returncode}\n{out[-1000:]}{err[-1000:]}"
    assert not (w / "r.json").exists() and "runs passed" not in out, "[MISMATCH] a report was written after Ctrl-C"
    assert n_req == 3, f"[MISMATCH] {n_req} requests: runs started after Ctrl-C, or in-flight runs were dropped"
    wait_line = "Stopping: no new runs will start. Waiting for 3 runs already going (at most 2 minutes)…"
    assert err.count("Stopping:") == 1 and wait_line in err, f"[MISMATCH] §5.5 waiting line\n{err[-1000:]}"
    assert waited >= 1.0, f"[MISMATCH] exited after {waited:.1f}s, without waiting for runs in flight"


# ================================================================ pytest plugin


def test_pytest_plugin_jobs_option(tmp_path):
    """§3: --botcage-jobs N runs one test's repeats in parallel."""
    w = slow_suite(tmp_path) / "chk"
    p = subprocess.run([botcage_python(), "-m", "pytest", "-q", "-p", "no:cacheprovider", "--botcage", "b.botcage.yaml",
                        "--botcage-jobs", "8"], cwd=w, env=clean_env(), capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    assert "unrecognized arguments" not in out, "--botcage-jobs isn't registered"
    assert p.returncode == 0 and "1 passed" in out, out[-2000:]
