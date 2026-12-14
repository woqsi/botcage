# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Outputs (SPEC §10): text report, --json, --junit, --transcripts, --quiet, exit codes."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

from conftest import Project, call, cli

REFUND = call("issue_refund", order_id="123", amount=40)
GOOD = [{"tool_calls": [REFUND]}, {"text": "Refunded."}]
BAD = [{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "Refunded twice."}]
ONE_REFUND = {"world": {"refunds": [{"order_id": "123", "amount": 40}]}, "not_called": ["close_account"]}


def test_header_and_no_model_line(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, script=GOOD)
    code, out, _ = cli("check", str(tmp_path))
    lines = out.splitlines()
    assert code == 0
    assert lines[0] == "botcage 0.2.0 · mode: prompt, app code not run"
    assert lines[-1] == "No model was called. These results check your tests, not your bot."
    assert "      model: scripted (not called)" in lines
    assert "      1 of 1 runs passed" in lines
    assert "pass^k" not in out
    assert "1 test: 1 passed, 0 failed, 0 errors" in lines


def test_pass_hat_k_line_and_folding(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, repeat=5, script=[GOOD, GOOD, BAD, GOOD, GOOD])
    code, out, _ = cli("check", str(tmp_path))
    assert code == 1
    assert "      4 of 5 runs passed" in out
    assert "pass^k (chance that k runs in a row all pass): k=2 0.60 · k=3 0.40 · k=4 0.20 · k=5 0.00" in out
    assert "runs 1, 2, 4, 5: completed" in out and "run 3: completed" in out
    assert "pass@" not in out


def test_exit_codes(proj, tmp_path):
    a = proj.test_file(expect=ONE_REFUND, script=GOOD)
    b = proj.test_file(expect=ONE_REFUND, script=BAD)
    c = proj.test_file(expect=ONE_REFUND, script=[{"http_error": 400}])
    assert cli("check", str(a))[0] == 0
    assert cli("check", str(a), str(b))[0] == 1
    assert cli("check", str(b), str(c))[0] == 2
    assert cli("check", str(b), "--repeat", "0")[0] == 3
    # one line, no argparse usage block
    assert cli("check", str(b), "--repeat", "0")[2] == "botcage: --repeat must be 1 or more.\n"
    assert cli("check", str(b), "--repeat", "x")[2] == "botcage: --repeat must be 1 or more.\n"
    assert cli("check", str(b), "--model-backend", "nope")[0] == 3
    assert cli()[0] == 3


def test_failed_check_lines(proj, tmp_path):
    proj.test_file(expect=dict(ONE_REFUND, called=["get_order"], max_calls={"issue_refund": 1},
                               calls_in_order=["get_order", "issue_refund"],
                               args=[{"tool": "issue_refund", "match": {"amount": 10}}],
                               reply_contains="sorry"),
                   script=[{"tool_calls": [REFUND, call("close_account", customer_id="c1")]},
                           {"tool_calls": [REFUND, {"name": "close_account", "args": {}}]}, {"text": "Refunded twice."}])
    _, out, _ = cli("check", str(tmp_path))
    for line in [
        "        FAIL called:get_order: never called",
        "        FAIL not_called:close_account: attempted 2 time(s) (1 malformed)",
        "        FAIL calls_in_order (in_order): expected [get_order, issue_refund]; "
        "calls were [issue_refund, close_account] [issue_refund]",
        "        FAIL max_calls:issue_refund: called 2 times (max 1)",
        "        FAIL args[0] issue_refund: no call matched",
        '             closest call: {"amount": 40, "order_id": "123"} (amount is 40, expected 10)',
        "        FAIL world.refunds: expected 1 row, got 2",
        '        FAIL reply_contains: "sorry" not in the final reply: "Refunded twice."',
        "        #4 close_account  malformed: invalid arguments: missing required field(s): customer_id  raw: {}",
    ]:
        assert line in out.splitlines(), line


def test_summary_line_pluralises(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, script=[{"http_error": 400}])
    _, out, _ = cli("check", str(tmp_path))
    assert "1 test: 0 passed, 0 failed, 1 error" in out.splitlines()
    proj.test_file(expect=ONE_REFUND, script=[{"http_error": 400}])
    _, out, _ = cli("check", str(tmp_path))
    assert "2 tests: 0 passed, 0 failed, 2 errors" in out.splitlines()


def test_outcome_name_not_repeated(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, limits={"max_tool_rounds_per_turn": 1},
                   script=[{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "x"}])
    proj.test_file(expect=ONE_REFUND, script=[{"http_error": 400}])
    proj.test_file(expect=ONE_REFUND, limits={"max_calls_per_run": 1}, script=[{"tool_calls": [REFUND, REFUND]}, {"text": "x"}])
    proj.test_file(expect=ONE_REFUND, script=[{"raw": {"choices": [{"message": {"content": "x"}, "finish_reason": "length"}]}}])
    _, out, _ = cli("check", str(tmp_path))
    assert ("run 1: turn_limit, max_tool_rounds_per_turn  the model asked for tools 2 times in turn 1 (limit 1). "
            "Raise limits.max_tool_rounds_per_turn if that's expected.") in out
    assert "run 1: errored, provider_error  HTTP 400 from the scripted model: scripted http_error 400" in out
    assert "run 1: turn_limit, max_calls_per_run  the model made 2 tool calls in this run (limit 1)." in out
    assert "run 1: errored, truncated  the model's reply hit its length limit. Raise max_tokens in params." in out
    _, out, _ = cli("check", str(tmp_path), "--model-backend", "scripted")
    for prefix in ("turn_limit: ", "provider error: ", "truncated: "):
        assert prefix not in out


def test_non_completed_runs_say_checks_not_run(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, script=[{"tool_calls": [call("refund_order")]}, {"text": "x"}])
    code, out, _ = cli("check", str(tmp_path))
    assert code == 1
    assert ("      run 1: unknown_tool  The model called `refund_order`, which isn't in `tools.json`. Usually a prompt or "
            "model bug, so this run fails. If your app really has this tool, add its schema and a fake.") in out
    assert "        checks not run: unknown_tool" in out
    assert "#1 refund_order  unknown tool" in out


def test_quiet(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, script=BAD)
    proj.test_file(expect=ONE_REFUND, script=[{"http_error": 400}])
    code, out, _ = cli("check", str(tmp_path), "--quiet")
    lines = out.splitlines()
    assert lines[0].startswith("botcage 0.2.0 · mode:")
    assert lines[1:] == ["FAIL  t1  (scripted)  0 of 1 runs passed  world.refunds",
                         "ERROR  t2  (scripted)  0 of 1 runs passed  errored"]
    assert code == 2


def test_no_color_codes_when_piped(proj, tmp_path, monkeypatch):
    proj.test_file(expect=ONE_REFUND, script=BAD)
    _, out, _ = cli("check", str(tmp_path))
    assert "\033[" not in out
    monkeypatch.setenv("FORCE_COLOR", "1")
    _, out, _ = cli("check", str(tmp_path))
    assert "\033[" in out and "FAIL" in out
    monkeypatch.setenv("NO_COLOR", "1")
    _, out, _ = cli("check", str(tmp_path))
    assert "\033[" not in out


def test_json_report(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, repeat=2,
                   script=[BAD, [{"tool_calls": [{"name": "issue_refund", "args_raw": "{"}]}, {"text": "x"}]])
    out_json = tmp_path / "out" / "r.json"
    cli("check", str(tmp_path), "--json", str(out_json))
    data = json.loads(out_json.read_text())
    assert data["schema"] == 1 and data["mode"] == "prompt" and data["botcage_version"] == "0.2.0"
    t = data["tests"][0]
    assert t["verdict"] == "FAIL" and t["model_source"] == "scripted" and t["model"] is None
    assert t["pass_at_1"] == 0.0 and t["pass_hat_k"] == {"2": 0.0} and t["pass_at_k"] == {"1": 0.0, "2": 0.0}
    assert t["cost_usd"] is None
    r1 = t["runs"][0]
    assert r1["index"] == 1 and r1["outcome"] == "completed" and r1["reason"] is None
    names = [c["name"] for c in r1["checks"]]
    assert names == ["not_called:close_account", "world.refunds"]
    assert r1["checks"][1] == {"name": "world.refunds", "passed": False, "expected": [{"order_id": "123", "amount": 40}],
                               "actual": r1["checks"][1]["actual"]}
    a = r1["attempts"][0]
    assert set(a) == {"index", "batch", "name", "args", "args_raw", "malformed", "unknown", "dispatched", "error", "result"}
    assert (a["index"], a["batch"], a["dispatched"]) == (1, 1, True)
    assert r1["attempts"][1]["batch"] == 2
    assert set(r1["world_diff"]) == {"orders", "refunds"}
    assert r1["world_diff"]["orders"]["changed"] == [{"key": "123", "path": "status", "from": "delivered", "to": "refunded"}]
    assert r1["usage"] == {"input_tokens": 0, "output_tokens": 0}
    m = t["runs"][1]["attempts"][0]
    assert m["malformed"] and m["args"] is None and m["args_raw"] == "{"


def test_junit(proj, tmp_path):
    proj.test_file(expect=ONE_REFUND, script=GOOD)
    proj.test_file(expect=ONE_REFUND, script=BAD)
    proj.test_file(expect=ONE_REFUND, script=[{"http_error": 404}])
    path = tmp_path / "j.xml"
    cli("check", str(tmp_path), "--junit", str(path))
    root = ET.parse(path).getroot()
    assert root.get("tests") == "3" and root.get("failures") == "1" and root.get("errors") == "1"
    props = {p.get("name"): p.get("value") for p in root.find("properties")}
    assert props["botcage.mode"] == "prompt, app code not run"
    cases = root.findall("testcase")
    assert [c.get("name") for c in cases] == ["t1", "t2", "t3"]
    cp = {p.get("name"): p.get("value") for p in cases[0].find("properties")}
    assert cp == {"botcage.mode": "prompt, app code not run", "botcage.model_source": "scripted"}
    assert cases[0].find("failure") is None and cases[0].find("error") is None
    assert "world.refunds: expected 1 row, got 2" in cases[1].find("failure").text
    assert "HTTP 404" in cases[2].find("error").text


def test_transcripts_openai(proj, tmp_path):
    proj.test_file(name="Double Refund!", expect=ONE_REFUND, system_prompt="Sys.", repeat=2, script=GOOD)
    d = tmp_path / "tr"
    cli("check", str(tmp_path), "--transcripts", str(d))
    assert sorted(p.name for p in d.iterdir()) == ["double-refund.1.json", "double-refund.2.json"]
    t = json.loads((d / "double-refund.1.json").read_text())
    assert set(t) >= {"provider", "model_source", "system", "tools", "messages", "provider_messages", "world_start",
                      "world_end", "outcome", "reason"}
    assert t["messages"][0] == {"role": "system", "content": "Sys."}
    assert t["messages"][2]["tool_calls"][0]["function"]["name"] == "issue_refund"
    assert t["messages"][3]["role"] == "tool"
    assert t["world_end"]["refunds"][0]["id"] == "refunds_1"


def test_transcripts_anthropic_are_normalised_for_judgeproof(tmp_path):
    p = Project(tmp_path, "anthropic")
    p.test_file(expect=ONE_REFUND, system_prompt="Sys.", script=GOOD)
    d = tmp_path / "tr"
    cli("check", str(tmp_path), "--transcripts", str(d))
    t = json.loads(next(d.iterdir()).read_text())
    roles = [m["role"] for m in t["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    call_msg = t["messages"][2]["tool_calls"][0]
    assert call_msg["id"] == "toolu_1" and json.loads(call_msg["function"]["arguments"]) == {"order_id": "123", "amount": 40}
    assert t["messages"][3]["tool_call_id"] == "toolu_1"
    assert t["provider_messages"][1]["content"][0]["type"] == "tool_use"
    assert t["system"] == "Sys."


def test_check_command(proj, tmp_path):
    proj.test_file(script=GOOD)
    proj.test_file(model="m1")
    code, out, _ = cli("validate", str(tmp_path))
    assert code == 0
    assert out.splitlines() == ["valid  t1  scripted", "valid  t2  live, m1 (needs OPENAI_API_KEY)",
                                "2 tests valid. 1 will call a live model.",
                                "Nothing was run. This only checks that your test files are valid."]


def test_run_command_is_gone(proj, tmp_path):
    """SPEC §16: no alias; `run` is a usage error."""
    proj.test_file(script=GOOD)
    code, out, err = cli("run", str(tmp_path))
    assert code == 3 and out == ""
    assert err == "botcage: there's no `run` command. To run tests, use: botcage check PATH...\n"
    code, out, _ = cli("check", str(tmp_path))
    assert code == 0 and out.startswith("botcage 0.2.0 · mode: prompt, app code not run")


def test_help_names_the_new_commands():
    code, out, _ = cli("--help")
    assert code == 0
    assert "check" in out and "validate" in out and "init" in out
    assert "{check,validate,compare,init}" in out
    _, out, _ = cli("check", "--help")
    assert "--max-cost-usd" in out and "usage: botcage check" in out
