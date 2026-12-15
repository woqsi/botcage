# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""--jobs (0.4 SPEC §3): determinism, isolation, the cap with runs in flight, and the new lines.
Scripted model and a local stub server only."""

from __future__ import annotations

import json
import random
import re
import time

import pytest
from conftest import Project, cli

import botcage.compare as cm
import botcage.engine as eng
from botcage import parallel

REFUND = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "123", "amount": 40}}]}
PING = {"tool_calls": [{"name": "ping", "args": {}}]}


@pytest.fixture
def jitter(monkeypatch):
    """Runs sleep a random time, so they finish out of order."""
    orig = eng.run_once

    def slow(*a, **k):
        time.sleep(random.uniform(0, 0.02))
        r = orig(*a, **k)
        time.sleep(random.uniform(0, 0.02))
        return r

    monkeypatch.setattr(eng, "run_once", slow)
    monkeypatch.setattr(cm, "run_once", slow)


def outputs(tmp_path, tag, *args):
    d = tmp_path / tag
    d.mkdir()
    code, text, err = cli(*args, "--json", str(d / "o.json"), "--transcripts", str(d / "tr"))
    files = {p.name: p.read_text() for p in sorted((d / "tr").glob("*.json"))}
    return code, text, (d / "o.json").read_text(), files


@pytest.mark.parametrize("jobs", ["2", "8"])
def test_check_identical_for_any_jobs(proj, tmp_path, jitter, jobs):
    scripts = [[REFUND, {"text": "Refunded."}], [PING, {"text": "ok"}], [{"text": "no"}]]
    paths = [str(proj.test_file(script=scripts, repeat=6)) for _ in range(3)]
    a = outputs(tmp_path, "j1", "check", *paths, "--junit", str(tmp_path / "j1.xml"))
    b = outputs(tmp_path, "jn", "check", *paths, "--jobs", jobs, "--junit", str(tmp_path / "jn.xml"))
    assert a == b
    t = lambda p: re.sub(r'time="[0-9.]+"', "", p.read_text())  # noqa: E731
    assert t(tmp_path / "j1.xml") == t(tmp_path / "jn.xml")


def test_compare_identical_for_any_jobs(proj, tmp_path, jitter):
    path = proj.test_file(expect={"not_called": ["close_account"]})
    a = proj.write("a.json", json.dumps([[REFUND, {"text": "x"}], [PING, {"text": "y"}]]))
    b = proj.write("b.json", json.dumps([[PING, {"text": "y"}], [{"text": "z"}], [REFUND, {"text": "x"}]]))
    common = ("compare", str(path), "--model", f"scripted:{a}", "--model", f"scripted:{b}", "--repeat", "10")
    md1, md8 = tmp_path / "1.md", tmp_path / "8.md"
    r1 = outputs(tmp_path, "c1", *common, "--markdown", str(md1))
    r8 = outputs(tmp_path, "c8", *common, "--jobs", "8", "--markdown", str(md8))
    assert r1 == r8 and md1.read_text() == md8.read_text()


def test_module_globals_isolated_under_concurrency(proj, jitter):
    """0.1 attack 13 under --jobs: each run's ping counter starts at 1."""
    r = eng.run_test(proj.load(script=[PING, PING, {"text": "ok"}], repeat=8,
                               expect={"world": {"pings": [{"n": 1}, {"n": 2}]}}), "scripted", jobs=8)
    assert r.verdict == "PASS" and r.passed == 8


def test_sibling_imports_never_fail(tmp_path):
    p = Project(tmp_path)
    p.write("helpers.py", "def amount():\n    return 40\n")
    p.write("fakes.py", "import helpers\n\ndef issue_refund(world, order_id, amount):\n"
                        "    return world.append('refunds', {'order_id': order_id, 'amount': helpers.amount()})\n\n"
                        "def ping(world):\n    return {}\n")
    paths = [str(p.test_file(script=[REFUND, {"text": "x"}], repeat=10)) for _ in range(4)]
    code, text, _ = cli("check", *paths, "--jobs", "8")
    assert code == 0, text
    assert text.count("10 of 10 runs passed") == 4


def test_one_crash_does_not_touch_the_others(tmp_path):
    p = Project(tmp_path)
    p.write("fakes.py", p.root.joinpath("fakes.py").read_text().replace(
        "def ping(world):\n", "def ping(world):\n    raise RuntimeError('boom')\n"))
    scripts = [[REFUND, {"text": "x"}]] * 3 + [[PING, {"text": "x"}]] + [[REFUND, {"text": "x"}]] * 4
    r = eng.run_test(p.load(script=scripts, repeat=8), "scripted", jobs=8)
    assert [x.reason for x in r.runs] == [None, None, None, "fake_crashed", None, None, None, None]


@pytest.mark.parametrize("value, shown", [("0", "0"), ("-1", "-1"), ("1.5", "1.5"), ("x", '"x"')])
@pytest.mark.parametrize("command", ["check", "compare"])
def test_bad_jobs_is_exit_3(proj, command, value, shown):
    path = proj.test_file(script=[{"text": "x"}])
    extra = ["--model", "scripted:a", "--model", "scripted:b"] if command == "compare" else []
    code, _, err = cli(command, str(path), *extra, "--jobs", value)
    assert code == 3 and err == f"botcage: --jobs must be a whole number, 1 or more; got {shown}.\n"


# ---- live, on the stub ------------------------------------------------------------------------------------------


def reply(tokens=1):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 0}}


@pytest.fixture
def live(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    p = Project(tmp_path)
    p.write("botcage.yaml", "pricing:\n  m1: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "  m2: {input_per_mtok: 1000000, output_per_mtok: 0}\n")
    return p


def test_plan_line_and_tip(live, stub, tmp_path):
    path = live.test_file(expect={"not_called": ["close_account"]})
    for _ in range(60):
        stub.queue(200, reply(), delay=0.01)
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "10",
                       "--max-cost-usd", "1000", "--jobs", "4")
    assert code == 0
    assert ("Plan: 1 test × 3 sides (A, B, A again) × 10 runs = 30 test runs, each a full conversation, up to 4 at a "
            "time. Spend stops at $1000.00 (--max-cost-usd), and can pass it by up to 4 runs already going.") in err
    assert "Tip:" not in err
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "10",
                       "--max-cost-usd", "1000")
    assert "Tip: --jobs 4 runs up to 4 at a time.\n" in err
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "3", "--no-aa",
                       "--max-cost-usd", "1000")
    assert "Tip:" not in err  # 6 runs


def test_scripted_plan_line(proj):
    path = proj.test_file(expect={"not_called": ["close_account"]})
    a = proj.write("a.json", json.dumps([{"text": "x"}]))
    code, _, err = cli("compare", str(path), "--model", f"scripted:{a}", "--model", f"scripted:{a}", "--repeat", "2",
                       "--jobs", "3")
    assert "each a full conversation, up to 3 at a time. No model is called." in err


def test_binding_cap_prefix_and_bound(live, stub, tmp_path):
    """Attack 9: fixed $1 runs, cap $5, --jobs 4: started runs are a prefix; spend <= cap + 4 runs."""
    for _ in range(40):
        stub.queue(200, reply(1), delay=0.05)
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.json"
    code, _, _ = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "10",
                     "--max-cost-usd", "5", "--jobs", "4", "--json", str(out))
    data = json.loads(out.read_text())
    assert code == 2 and data["partial_reason"] == "cost_cap"
    spent = sum(u["cost_usd"] or 0 for u in data["usage"].values() if u)
    assert spent <= 5 + 4 * 1
    # the started (non cost_cap) runs, in start order A1, B1, A'1, A2, ..., form a prefix
    runs = {(r["side"], r["index"]): r["outcome"] for r in data["tests"][0]["runs"]}
    order = [(s, (10 + i) if s == "A_prime" else i) for i in range(1, 11) for s in ("A", "B", "A_prime")]
    started = [runs[x] != "cost_cap" for x in order]
    assert started == sorted(started, reverse=True)
    n = {s: sum(1 for (side, _), o in runs.items() if side == s and o != "cost_cap") for s in ("A", "B", "A_prime")}
    assert max(n.values()) - min(n.values()) <= 1


def test_check_cap_cuts_later_tests_first(live, stub):
    for _ in range(40):
        stub.queue(200, reply(1), delay=0.02)
    paths = [str(live.test_file(model="m1", repeat=5, expect={"not_called": ["close_account"]})) for _ in range(3)]
    code, text, _ = cli("check", *paths, "--max-cost-usd", "6", "--jobs", "4")
    blocks = text.split("\n\n")
    capped = [b.count("cost_cap") > 0 for b in blocks if "runs passed" in b]
    assert capped == sorted(capped)  # once a test is cut, every later one is


def test_progress_line(live, stub, monkeypatch):
    monkeypatch.setenv("BOTCAGE_PROGRESS_SECONDS", "0.05")
    for _ in range(6):
        stub.queue(200, reply(1), delay=0.15)
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--no-aa",
                       "--max-cost-usd", "100", "--jobs", "2")
    assert re.search(r"progress: \d of 4 runs finished · \$\d+\.\d\d spent", err), err
    for _ in range(6):
        stub.queue(200, reply(1), delay=0.15)
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--no-aa",
                       "--max-cost-usd", "100", "--jobs", "2", "--quiet")
    assert "progress:" not in err


def test_check_progress_unpriced(proj, monkeypatch, jitter):
    monkeypatch.setenv("BOTCAGE_PROGRESS_SECONDS", "0.01")
    orig = eng.run_once

    def slower(*a, **k):
        time.sleep(0.05)
        return orig(*a, **k)

    monkeypatch.setattr(eng, "run_once", slower)
    path = proj.test_file(script=[{"text": "x"}], repeat=4)
    code, _, err = cli("check", str(path), "--jobs", "2")
    assert re.search(r"^progress: \d of 4 runs finished$", err, re.M), err


def test_rate_limit_note(live, stub):
    for _ in range(10):
        stub.queue(429, {"error": {"message": "slow down"}})
    path = live.test_file(model="m1", repeat=2, expect={"not_called": ["close_account"]})
    code, _, err = cli("check", str(path), "--jobs", "2")
    assert code == 2
    assert "2 runs hit the provider's rate limit and were dropped from the rates. Try a lower --jobs.\n" in err


def test_rate_limit_note_singular_and_not_at_jobs_1(live, stub):
    for _ in range(5):
        stub.queue(429, {"error": {"message": "slow down"}})
    path = live.test_file(model="m1", repeat=1, expect={"not_called": ["close_account"]})
    code, _, err = cli("check", str(path), "--jobs", "2")
    assert "1 run hit the provider's rate limit and was dropped from the rates. Try a lower --jobs.\n" in err
    for _ in range(5):
        stub.queue(429, {"error": {"message": "slow down"}})
    code, _, err = cli("check", str(path))
    assert code == 2 and "rate limit" not in err


def test_ctrl_c_waits_then_exits_130(proj, monkeypatch, tmp_path):
    calls = {"n": 0}
    orig = parallel.cf.wait

    def interrupt_once(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt
        return orig(*a, **k)

    monkeypatch.setattr(parallel.cf, "wait", interrupt_once)
    path = proj.test_file(script=[{"text": "x"}], repeat=6)
    out = tmp_path / "o.json"
    code, text, err = cli("check", str(path), "--jobs", "2", "--json", str(out))
    assert code == 130 and text == "" and not out.exists()
    assert re.search(r"Stopping: no new runs will start\. Waiting for [12] runs? already going \(at most 2 minutes\)…",
                     err)


def test_pytest_jobs(pytester):
    pytester.makefile(".json", tools=json.dumps([{"type": "function", "function": {
        "name": "ping", "parameters": {"type": "object", "properties": {}}}}]))
    pytester.makepyfile(fakes="N = 0\n\ndef ping(world):\n    global N\n    N += 1\n"
                              "    return world.append('pings', {'n': N})\n")
    bots = pytester.mkdir("bots")
    (bots / "a.botcage.yaml").write_text(json.dumps({
        "name": "a", "tools": "../tools.json", "world": {"pings": []},
        "fakes": {"ping": {"python": "../fakes.py:ping"}}, "turns": [{"user": "hi"}],
        "expect": {"world": {"pings": [{"n": 1}]}}, "repeat": 6,
        "script": [{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}]}))
    res = pytester.runpytest("--botcage", "bots", "--botcage-jobs", "4")
    res.assert_outcomes(passed=1)
    res = pytester.runpytest("--botcage", "bots", "--botcage-jobs", "0")
    assert res.ret != 0
    res.stderr.fnmatch_lines(["*--botcage-jobs must be a whole number, 1 or more; got 0.*"])
