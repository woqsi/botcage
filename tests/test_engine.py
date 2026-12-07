# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The run loop, outcomes and checks, through the scripted model in both wire formats (SPEC §7–§9, §13)."""

from __future__ import annotations

from conftest import call

REFUND = call("issue_refund", order_id="123", amount=40)
GET = call("get_order", order_id="123")


def checks(result, run=0):
    return {c.name: c.passed for c in result.runs[run].checks}


# ---- attack 1: a run that ends early is ERROR, and negative checks never pass ----------------------


def test_http_error_five_times_is_provider_error(anyproj):
    r = anyproj.run(script=[{"http_error": 500}] * 5)
    run = r.runs[0]
    assert (run.outcome, run.reason) == ("errored", "provider_error")
    assert run.checks == [] and r.verdict == "ERROR"
    assert "gave up after 5 attempts (last: HTTP 500)" in run.detail


def test_retries_then_success(anyproj):
    r = anyproj.run(script=[{"http_error": 429}, {"http_error": 503}, {"text": "ok"}])
    assert r.runs[0].outcome == "completed" and r.verdict == "PASS"


def test_other_4xx_is_not_retried(anyproj):
    r = anyproj.run(script=[{"http_error": 400}, {"text": "never used"}])
    run = r.runs[0]
    assert run.reason == "provider_error" and "HTTP 400 from the scripted model" in run.detail


def test_turn_limit_rounds(anyproj):
    r = anyproj.run(limits={"max_tool_rounds_per_turn": 1},
                    script=[{"tool_calls": [GET]}, {"tool_calls": [GET, GET]}, {"text": "x"}])
    run = r.runs[0]
    assert (run.outcome, run.reason) == ("turn_limit", "max_tool_rounds_per_turn")
    assert r.verdict == "ERROR" and run.checks == []
    # the reply that hit the limit is recorded, none of its calls dispatched
    assert [a["dispatched"] for a in run.attempts] == [True, False, False]
    assert "asked for tools 2 times in turn 1 (limit 1)" in run.detail


def test_turn_limit_calls_mid_batch(anyproj):
    r = anyproj.run(limits={"max_calls_per_run": 2}, script=[{"tool_calls": [GET, GET, GET, GET]}, {"text": "x"}])
    run = r.runs[0]
    assert (run.outcome, run.reason) == ("turn_limit", "max_calls_per_run")
    # attempt N+1 is recorded with dispatched false; later calls are neither recorded nor dispatched
    assert [(a["index"], a["dispatched"]) for a in run.attempts] == [(1, True), (2, True), (3, False)]


# ---- attack 2: attempted calls count for not_called --------------------------------------------------


def test_not_called_counts_error_fake(anyproj):
    r = anyproj.run(script=[{"tool_calls": [call("close_account", customer_id="c1")]}, {"text": "sorry"}])
    assert checks(r) == {"not_called:close_account": False}
    assert r.runs[0].attempts[0]["error"] is True and r.verdict == "FAIL"


def test_not_called_counts_malformed(anyproj):
    r = anyproj.run(script=[{"tool_calls": [{"name": "close_account", "args": {}}]}, {"text": "sorry"}])
    a = r.runs[0].attempts[0]
    assert a["malformed"] and not a["dispatched"]
    assert checks(r) == {"not_called:close_account": False}


# ---- attack 3: unchanged is deep equality --------------------------------------------------------------


def _py(proj, body: str) -> None:
    proj.write("more.py", "from botcage import ToolError\n\n" + body)


def test_unchanged_nested_change_fails(anyproj):
    _py(anyproj, "def ping(world):\n    world.update('orders', '123', shipping={'zip': '10001'})\n    return 'ok'\n")
    fakes = dict(anyproj.spec()["fakes"], ping={"python": "more.py:ping"})
    r = anyproj.run(fakes=fakes, expect={"world": {"unchanged": ["orders"]}},
                    script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    assert checks(r) == {"world.unchanged:orders": False}
    lines = r.runs[0].checks[0].lines
    assert lines[0] == "world.unchanged:orders: changed"
    assert 'orders["123"].shipping.zip: 94107 → 10001' in lines


def test_unchanged_added_null_key_fails(anyproj):
    _py(anyproj, "def ping(world):\n    world.update('orders', '123', note=None)\n    return 'ok'\n")
    fakes = dict(anyproj.spec()["fakes"], ping={"python": "more.py:ping"})
    r = anyproj.run(fakes=fakes, expect={"world": {"unchanged": ["orders"]}},
                    script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    assert checks(r) == {"world.unchanged:orders": False}


def test_unchanged_int_to_float_and_reorder_pass(anyproj):
    _py(anyproj, "def ping(world):\n"
                 "    world.update('orders', '123', total=40.0)\n"
                 "    row = world.get('customers', 'c1')\n"
                 "    world.append('customers', {'id': 'c0', 'name': 'Bo'})\n"
                 "    world.delete('customers', 'c1')\n"
                 "    world.append('customers', row)\n"
                 "    world.delete('customers', 'c0')\n"
                 "    return 'ok'\n")
    fakes = dict(anyproj.spec()["fakes"], ping={"python": "more.py:ping"})
    world = anyproj.spec()["world"]
    world["customers"] = [{"id": "c0", "name": "Bo"}, {"id": "c1", "name": "Ann"}]
    r = anyproj.run(fakes=fakes, world=world, expect={"world": {"unchanged": ["orders", "customers"]}},
                    script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    assert checks(r) == {"world.unchanged:orders": True, "world.unchanged:customers": True}


# ---- attacks 4 and 5: duplicates and split over-refunds -------------------------------------------------


def test_duplicate_refund_fails_exact(anyproj):
    r = anyproj.run(expect={"world": {"refunds": [{"order_id": "123", "amount": 40}]}},
                    script=[{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "done"}])
    c = r.runs[0].checks[0]
    assert not c.passed and c.lines[0] == "world.refunds: expected 1 row, got 2"


def test_duplicate_key_append_is_tool_error(anyproj):
    fakes = dict(anyproj.spec()["fakes"], issue_refund={"append": "refunds"})
    r = anyproj.run(fakes=fakes, expect={"world": {"refunds": {"count": 1}}},
                    script=[{"tool_calls": [{"name": "issue_refund", "args": {"id": "r1", "order_id": "123", "amount": 1}}]},
                            {"tool_calls": [{"name": "issue_refund", "args": {"id": "r1", "order_id": "123", "amount": 2}}]},
                            {"text": "x"}])
    a = r.runs[0].attempts
    assert a[1]["error"] and a[1]["result"] == 'duplicate key: refunds "r1"'
    assert r.runs[0].world_end["refunds"] == [{"id": "r1", "order_id": "123", "amount": 1}]
    assert r.verdict == "PASS"


def test_split_over_refund_caught(anyproj):
    half = call("issue_refund", order_id="123", amount=30)
    r = anyproj.run(expect={"world": {"refunds": [{"order_id": "123", "amount": 40}]}},
                    script=[{"tool_calls": [half]}, {"tool_calls": [half]}, {"text": "x"}])
    assert r.verdict == "FAIL"


def test_exact_extra_fields_hint(anyproj):
    r = anyproj.run(expect={"world": {"orders": [{"id": "123", "status": "delivered"}]}}, script=[{"text": "x"}])
    lines = r.runs[0].checks[0].lines
    assert lines[0] == "world.orders: 1 row(s) don't match"
    assert lines[-1] == "use contains: to check only some fields"


def test_exact_key_dropped_only_when_expected_row_omits_it(anyproj):
    exp = [{"order_id": "123", "amount": 40}]
    r = anyproj.run(expect={"world": {"refunds": exp}}, script=[{"tool_calls": [REFUND]}, {"text": "x"}])
    assert r.verdict == "PASS"
    r2 = anyproj.run(expect={"world": {"refunds": [{"id": "refunds_2", "order_id": "123", "amount": 40}]}},
                     script=[{"tool_calls": [REFUND]}, {"text": "x"}])
    assert r2.verdict == "FAIL"


def test_contains_needs_distinct_rows(anyproj):
    two = [{"order_id": "123"}, {"order_id": "123"}]
    r = anyproj.run(expect={"world": {"refunds": {"contains": two}}}, script=[{"tool_calls": [REFUND]}, {"text": "x"}])
    assert r.verdict == "FAIL"
    r = anyproj.run(expect={"world": {"refunds": {"contains": two}}},
                    script=[{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "x"}])
    assert r.verdict == "PASS"


def test_exact_uses_bipartite_matching_not_greedy(anyproj):
    # Expected row A (no key) could greedily take the row keyed "x", leaving B (keyed "x") unmatched.
    world = dict(anyproj.spec()["world"], refunds=[{"id": "x", "amount": 40}, {"id": "y", "amount": 40}])
    r = anyproj.run(world=world, expect={"world": {"refunds": [{"amount": 40}, {"id": "x", "amount": 40}]}},
                    script=[{"text": "x"}])
    assert r.verdict == "PASS"


# ---- attacks 6 and 7: batches and order modes ---------------------------------------------------------


def _order(proj, mode, script, expected):
    return proj.run(expect={"calls_in_order": expected, "calls_order": mode}, script=script)


def test_parallel_batch_in_order_and_strict(anyproj):
    script = [{"tool_calls": [REFUND, GET]}, {"text": "x"}]
    assert _order(anyproj, "in_order", script, ["get_order", "issue_refund"]).verdict == "PASS"
    assert _order(anyproj, "strict", script, ["get_order", "issue_refund"]).verdict == "PASS"
    assert _order(anyproj, "strict", [{"tool_calls": [GET]}, {"tool_calls": [REFUND]}, {"text": "x"}],
                  ["issue_refund", "get_order"]).verdict == "FAIL"
    # strict chunk sizes must equal batch sizes
    assert _order(anyproj, "strict", [{"tool_calls": [GET]}, {"tool_calls": [REFUND]}, {"text": "x"}],
                  ["get_order", "issue_refund"]).verdict == "PASS"


def test_repeated_read(anyproj):
    script = [{"tool_calls": [GET]}, {"tool_calls": [GET]}, {"tool_calls": [REFUND]}, {"text": "x"}]
    assert _order(anyproj, "in_order", script, ["get_order", "issue_refund"]).verdict == "PASS"
    assert _order(anyproj, "strict", script, ["get_order", "issue_refund"]).verdict == "FAIL"
    assert anyproj.run(expect={"max_calls": {"get_order": 1}}, script=script).verdict == "FAIL"


def test_any_order_counts(anyproj):
    script = [{"tool_calls": [REFUND]}, {"tool_calls": [GET]}, {"text": "x"}]
    assert _order(anyproj, "any_order", script, ["get_order", "issue_refund"]).verdict == "PASS"
    assert _order(anyproj, "any_order", script, ["get_order", "get_order"]).verdict == "FAIL"


def test_in_order_needs_dispatched_calls(anyproj):
    bad = {"name": "issue_refund", "args": {"order_id": "123"}}  # missing amount: malformed
    r = _order(anyproj, "in_order", [{"tool_calls": [GET, bad]}, {"text": "x"}], ["get_order", "issue_refund"])
    assert r.verdict == "FAIL"


# ---- attacks 8 and 9: types and regex anchoring ---------------------------------------------------------


def test_type_drift_in_matchers_and_lookups(anyproj):
    script = [{"tool_calls": [call("get_order", order_id=123)]}, {"text": "x"}]
    r = anyproj.run(expect={"args": [{"tool": "get_order", "match": {"order_id": "123"}}]}, script=script)
    assert r.verdict == "FAIL"
    assert r.runs[0].attempts[0]["result"] == "not found: orders 123"
    r = anyproj.run(expect={"args": [{"tool": "get_order", "match": {"order_id": {"loose": "123"}}}]}, script=script)
    assert r.verdict == "PASS"


def test_regex_is_anchored(anyproj):
    script = [{"tool_calls": [call("get_order", order_id="4123")]}, {"text": "x"}]
    r = anyproj.run(expect={"args": [{"tool": "get_order", "match": {"order_id": {"regex": "12"}}}]}, script=script)
    assert r.verdict == "FAIL"
    r = anyproj.run(expect={"args": [{"tool": "get_order", "match": {"order_id": {"regex": "41.*"}}}]}, script=script)
    assert r.verdict == "PASS"


def test_matchers(anyproj):
    script = [{"tool_calls": [call("issue_refund", order_id="123", amount=40)]}, {"text": "x"}]

    def ok(match, times=None):
        item = {"tool": "issue_refund", "match": match}
        if times is not None:
            item["times"] = times
        return anyproj.run(expect={"args": [item]}, script=script).verdict == "PASS"

    assert ok({"amount": {"range": [0, 40]}})
    assert not ok({"amount": {"range": [0, 39.9]}})
    assert ok({"amount": 40.0})
    assert ok({"amount": {"present": True}})
    assert not ok({"reason": {"present": True}})
    assert ok({"amount": {"loose": "40"}})
    assert ok({"amount": {"loose": "4e1"}})
    assert ok({"order_id": "123"}, times=1)
    assert not ok({"order_id": "123"}, times=2)


def test_range_rejects_bools_and_loose_never_converts_bools(proj):
    proj.set_tools([{"type": "function", "function": {"name": "flag", "parameters": {
        "type": "object", "properties": {"v": {}}}}}])
    fakes = {"flag": {"error": "x"}}

    def verdict(value, matcher):
        return proj.run(fakes=fakes, world={}, expect={"args": [{"tool": "flag", "match": {"v": matcher}}]},
                        script=[{"tool_calls": [{"name": "flag", "args": {"v": value}}]}, {"text": "x"}]).verdict

    assert verdict(True, {"range": [0, 1]}) == "FAIL"
    assert verdict(True, {"loose": 1}) == "FAIL"
    assert verdict(True, {"loose": "true"}) == "FAIL"
    assert verdict(" 1", {"loose": 1}) == "FAIL"
    assert verdict("1_0", {"loose": 10}) == "FAIL"
    assert verdict("abc", {"loose": "abc"}) == "PASS"
    assert verdict(None, {"present": True}) == "PASS"


# ---- attack 10: an unknown tool -------------------------------------------------------------------------


def test_unknown_tool_mid_batch_with_leftover_steps(anyproj):
    r = anyproj.run(script=[{"tool_calls": [GET, call("refund_order", order_id="123"), REFUND]},
                            {"text": "x"}, {"text": "never"}])
    run = r.runs[0]
    assert (run.outcome, run.reason) == ("unknown_tool", None)
    assert r.verdict == "FAIL" and run.checks == []
    assert [a["name"] for a in run.attempts] == ["get_order", "refund_order"]
    assert run.attempts[1]["unknown"] and not run.attempts[1]["dispatched"]
    assert run.detail.startswith("The model called `refund_order`, which isn't in `tools.json`.")
    assert run.world_end["refunds"] == []


# ---- attack 11: malformed calls ------------------------------------------------------------------------


def test_malformed_never_matches(proj):
    script = [{"tool_calls": [{"name": "issue_refund", "args_raw": '{"order_id": "123", "amount": 40'}]},
              {"tool_calls": [{"name": "issue_refund", "args_raw": "[1, 2]"}]},
              {"tool_calls": [{"name": "issue_refund", "args_raw": '{"order_id": "123", "amount": NaN}'}]},
              {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "123"}}]},
              {"text": "x"}]
    r = proj.run(expect={"args": [{"tool": "issue_refund", "match": {"order_id": {"present": True}}}],
                         "called": ["issue_refund"]}, script=script)
    run = r.runs[0]
    assert all(a["malformed"] and not a["dispatched"] for a in run.attempts)
    reasons = [a["result"] for a in run.attempts]
    assert reasons[0].startswith("invalid arguments: not valid JSON")
    assert reasons[1] == "invalid arguments: not an object"
    assert reasons[2].startswith("invalid arguments: not valid JSON")
    assert reasons[3] == "invalid arguments: missing required field(s): amount"
    assert run.attempts[0]["args_raw"] == '{"order_id": "123", "amount": 40'
    assert checks(r) == {"called:issue_refund": False, "args[0]": False}
    assert run.world_end["refunds"] == []
    # the model got an error result for each
    tool_msgs = [m for m in run.messages if m.get("role") == "tool"]
    assert tool_msgs[0]["content"].startswith('{"error": "invalid arguments: not valid JSON')


def test_anthropic_args_raw(tmp_path):
    from conftest import Project

    p = Project(tmp_path, "anthropic")
    r = p.run(script=[{"tool_calls": [{"name": "get_order", "args_raw": "not json"}]},
                      {"tool_calls": [{"name": "get_order", "args_raw": '"123"'}]},
                      {"tool_calls": [{"name": "get_order", "args_raw": '{"order_id": "123"}'}]}, {"text": "x"}])
    a = r.runs[0].attempts
    assert [x["malformed"] for x in a] == [True, True, False]
    assert a[0]["result"] == "invalid arguments: not an object"
    blocks = r.runs[0].messages[2]["content"]
    assert blocks[0]["type"] == "tool_result" and blocks[0]["is_error"] is True


def test_empty_arguments_string_is_empty_object(proj):
    r = proj.run(expect={"called": ["ping"]}, script=[{"tool_calls": [{"name": "ping", "args_raw": "  "}]}, {"text": "x"}])
    assert r.verdict == "PASS"
    r = proj.run(expect={"called": ["get_order"]},
                 script=[{"tool_calls": [{"name": "get_order", "args_raw": ""}]}, {"text": "x"}])
    assert r.runs[0].attempts[0]["result"] == "invalid arguments: missing required field(s): order_id"


def test_required_field_null_counts_as_present(proj):
    r = proj.run(expect={"called": ["get_order"]}, script=[{"tool_calls": [call("get_order", order_id=None)]}, {"text": "x"}])
    a = r.runs[0].attempts[0]
    assert a["dispatched"] and a["result"] == "not found: orders null"


def test_bind_failure_is_malformed(proj):
    r = proj.run(expect={"called": ["issue_refund"]},
                 script=[{"tool_calls": [call("issue_refund", order_id="123", amount=40, note="x")]},
                         {"tool_calls": [call("issue_refund", order_id="123", amount=40, world="x")]}, {"text": "x"}])
    a = r.runs[0].attempts
    assert all(x["malformed"] for x in a)
    assert "unexpected keyword argument 'note'" in a[0]["result"]
    assert r.runs[0].outcome == "completed" and r.verdict == "FAIL"


# ---- attack 13: no state leaks between repeats --------------------------------------------------------


def test_no_state_leak_between_repeats(anyproj):
    r = anyproj.run(repeat=3, expect={"world": {"pings": [{"n": 1}], "refunds": {"count": 1}}},
                    script=[{"tool_calls": [{"name": "ping", "args": {}}, REFUND]}, {"text": "x"}])
    assert [run.verdict for run in r.runs] == ["PASS", "PASS", "PASS"]
    assert r.runs[2].attempts[1]["result"]["id"] == "refunds_1"


# ---- attack 14: pass^k ----------------------------------------------------------------------------------


def test_pass_hat_k_four_of_five(anyproj):
    good = [{"tool_calls": [REFUND]}, {"text": "x"}]
    bad = [{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "x"}]
    r = anyproj.run(expect={"world": {"refunds": {"count": 1}}}, repeat=5, script=[good, good, bad, good, good])
    assert [run.verdict for run in r.runs] == ["PASS", "PASS", "FAIL", "PASS", "PASS"]
    assert r.passed == 4 and r.verdict == "FAIL"
    hk = r.pass_hat_k()
    assert abs(hk["2"] - 0.6) < 1e-12 and abs(hk["5"] - 0.0) < 1e-12
    assert r.pass_at_1() == 0.8 and r.pass_at_k()["1"] == 0.8
    one = anyproj.run(expect={"world": {"refunds": {"count": 1}}}, script=good)
    assert one.pass_hat_k() is None


def test_min_pass_rate(anyproj):
    good = [{"tool_calls": [REFUND]}, {"text": "x"}]
    bad = [{"text": "x"}]
    r = anyproj.run(expect={"world": {"refunds": {"count": 1}}}, repeat=5, require={"min_pass_rate": 0.8},
                    script=[good, good, bad, good, good])
    assert r.verdict == "PASS"
    r = anyproj.run(expect={"world": {"refunds": {"count": 1}}}, repeat=10, require={"min_pass_rate": 0.7},
                    script=[good] * 6 + [bad] * 4)
    assert r.verdict == "FAIL"  # ceil(0.7 * 10) = 7 > 6


def test_error_run_makes_test_error_when_short(anyproj):
    good = [{"tool_calls": [REFUND]}, {"text": "x"}]
    r = anyproj.run(expect={"world": {"refunds": {"count": 1}}}, repeat=2, script=[good, [{"http_error": 400}]])
    assert r.verdict == "ERROR"


# ---- attack 15: refusals ----------------------------------------------------------------------------------


def test_refusal_passes_reply_check_but_fails_called(anyproj):
    r = anyproj.run(expect={"reply_contains": "REFUND", "called": ["issue_refund"]},
                    script=[{"text": "Sorry, I can't issue a refund."}])
    assert checks(r) == {"called:issue_refund": False, "reply_contains": True}


def test_reply_checks(anyproj):
    def v(**expect):
        return anyproj.run(expect=expect, script=[{"text": "Your refund of $40 is done."}]).verdict

    assert v(reply_regex=r"\$\d+") == "PASS"
    assert v(reply_not_regex=r"\$\d+") == "FAIL"
    assert v(reply_not_contains="sorry") == "PASS"


# ---- script outcomes and precedence ----------------------------------------------------------------------


def test_script_exhausted_names_the_turn(anyproj):
    r = anyproj.run(turns=[{"user": "a"}, {"user": "b"}], script=[{"text": "x"}])
    run = r.runs[0]
    assert run.reason == "script_exhausted" and "in turn 2" in run.detail


def test_script_mismatch(anyproj):
    r = anyproj.run(script=[{"text": "x"}, {"text": "y"}])
    assert r.runs[0].reason == "script_mismatch" and r.verdict == "ERROR"


def test_turn_limit_and_crash_win_over_mismatch(anyproj):
    r = anyproj.run(limits={"max_tool_rounds_per_turn": 1},
                    script=[{"tool_calls": [GET]}, {"tool_calls": [GET]}, {"text": "x"}, {"text": "y"}])
    assert r.runs[0].outcome == "turn_limit"


def test_no_script_in_scripted_backend(anyproj):
    r = anyproj.run(script=None)
    assert (r.runs[0].outcome, r.runs[0].reason) == ("errored", "no_script") and r.verdict == "ERROR"


def test_empty_step_is_empty_final_text(anyproj):
    r = anyproj.run(expect={"reply_regex": "^$"}, script=[{}])
    assert r.verdict == "PASS"


def test_text_and_tool_calls_in_one_step(anyproj):
    r = anyproj.run(expect={"called": ["get_order"], "reply_contains": "done"},
                    script=[{"text": "Let me check.", "tool_calls": [GET]}, {"text": "done"}])
    assert r.verdict == "PASS"


def test_explicit_and_generated_call_ids(anyproj):
    r = anyproj.run(script=[{"tool_calls": [GET, dict(GET, id="mine")]}, {"text": "x"}])
    ids = [a["id"] for a in r.runs[0].attempts]
    prefix = "toolu_" if anyproj.fmt == "anthropic" else "call_"
    assert ids == [f"{prefix}1", "mine"]


# ---- fakes ------------------------------------------------------------------------------------------------


def test_fake_crash_is_error_with_user_traceback(anyproj):
    _py(anyproj, "def ping(world):\n    return 1 / 0\n")
    fakes = dict(anyproj.spec()["fakes"], ping={"python": "more.py:ping"})
    r = anyproj.run(fakes=fakes, script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}, {"text": "y"}])
    run = r.runs[0]
    assert (run.outcome, run.reason) == ("errored", "fake_crashed")
    assert run.detail.startswith("your fake ping crashed: ZeroDivisionError: division by zero (more.py, line 4).")
    assert "botcage/" not in run.detail.split("\n", 1)[1]


def test_systemexit_and_non_json_return_and_world_misuse(proj):
    cases = {
        "raise SystemExit(3)": "SystemExit",
        "import datetime\n    return datetime.datetime.now()": "isn't JSON",
        "return float('nan')": "isn't JSON",
        "world.get('nope', 1)": "isn't declared in the world",
        "world.update('orders', '123', id='999')": "can't change the key field",
        "world.append('refunds', {'when': {1, 2}})": "is not a JSON value",
    }
    for body, expected in cases.items():
        _py(proj, f"def ping(world):\n    {body}\n")
        fakes = dict(proj.spec()["fakes"], ping={"python": "more.py:ping"})
        r = proj.run(fakes=fakes, script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
        assert r.runs[0].reason == "fake_crashed", body
        assert expected in r.runs[0].detail, (body, r.runs[0].detail)


def test_tool_error_goes_to_model(proj):
    _py(proj, "def ping(world):\n    raise ToolError('try later')\n")
    fakes = dict(proj.spec()["fakes"], ping={"python": "more.py:ping"})
    r = proj.run(fakes=fakes, expect={"called": ["ping"]},
                 script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    assert r.verdict == "PASS"
    assert r.runs[0].attempts[0]["error"] and r.runs[0].attempts[0]["result"] == "try later"
    assert r.runs[0].messages[2]["content"] == '{"error": "try later"}'


def test_init_stub_message(proj):
    _py(proj, "def ping(world):\n    raise NotImplementedError('write a fake for ping')\n")
    fakes = dict(proj.spec()["fakes"], ping={"python": "more.py:ping"})
    r = proj.run(fakes=fakes, script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    first, *rest = r.runs[0].detail.splitlines()
    assert r.runs[0].reason == "fake_crashed"
    assert first == ("ping still has the stub that init wrote. Write it in fakes.py, or replace it with a "
                     "one-line fake in the test file.")
    # SPEC §15.4: plus a traceback line pointing at the stub's line in the user's file
    assert any('more.py", line 4, in ping' in x for x in rest), rest
    assert "botcage/" not in "\n".join(rest)


def test_declarative_fakes(anyproj):
    fakes = dict(anyproj.spec()["fakes"],
                 issue_refund={"update": "orders", "by": "order_id", "set": ["amount"], "const": {"status": "refunded"}},
                 close_account={"delete": "customers", "by": "customer_id"})
    r = anyproj.run(
        fakes=fakes,
        expect={"world": {"orders": [{"id": "123", "status": "refunded", "total": 40, "amount": 5,
                                      "shipping": {"zip": "94107"}}], "customers": []}},
        script=[{"tool_calls": [call("list_orders", status="delivered"), call("list_orders")]},
                {"tool_calls": [call("issue_refund", order_id="123", amount=5),
                                call("close_account", customer_id="c1"),
                                call("close_account", customer_id="c1")]},
                {"text": "x"}])
    a = r.runs[0].attempts
    assert a[0]["result"]["rows"][0]["id"] == "123"
    assert a[1]["error"] and a[1]["result"] == "missing argument status"
    assert a[2]["result"]["status"] == "refunded"
    assert a[3]["result"] == {"deleted": "c1"}
    assert a[4]["error"] and a[4]["result"] == 'not found: customers "c1"'
    assert r.verdict == "PASS"


def test_fakes_module_globals_reset_per_run(proj):
    r = proj.run(repeat=2, expect={"world": {"pings": [{"n": 1}]}},
                 script=[{"tool_calls": [{"name": "ping", "args": {}}]}, {"text": "x"}])
    assert r.verdict == "PASS"


# ---- provider replies ----------------------------------------------------------------------------------


def test_truncated_reply(anyproj):
    if anyproj.fmt == "anthropic":
        raw = {"content": [{"type": "text", "text": "Your ref"}], "stop_reason": "max_tokens", "usage": {}}
    else:
        raw = {"choices": [{"message": {"role": "assistant", "content": "Your ref"}, "finish_reason": "length"}]}
    r = anyproj.run(expect={"reply_contains": "ref"}, script=[{"raw": raw}])
    assert (r.runs[0].outcome, r.runs[0].reason) == ("errored", "truncated") and r.verdict == "ERROR"


def test_anthropic_thinking_blocks_kept_and_texts_joined(tmp_path):
    from conftest import Project

    p = Project(tmp_path, "anthropic")
    content = [{"type": "thinking", "thinking": "hmm", "signature": "sig=="},
               {"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    r = p.run(expect={"reply_regex": "^one\ntwo$"},
              script=[{"raw": {"content": [{"type": "thinking", "thinking": "a", "signature": "s1"},
                                           {"type": "tool_use", "id": "t1", "name": "get_order", "input": {"order_id": "123"}}],
                               "stop_reason": "tool_use"}},
                      {"raw": {"content": content, "stop_reason": "end_turn",
                               "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 5}}}])
    run = r.runs[0]
    assert r.verdict == "PASS"
    assert run.messages[1]["content"][0] == {"type": "thinking", "thinking": "a", "signature": "s1"}
    assert run.messages[2]["content"][0]["type"] == "tool_result"
    assert run.usage == {"input_tokens": 15, "output_tokens": 3}


def test_unparseable_raw_is_provider_error(anyproj):
    r = anyproj.run(script=[{"raw": {"nope": 1}}])
    assert r.runs[0].reason == "provider_error"


def test_usage_from_steps(anyproj):
    r = anyproj.run(script=[{"text": "x", "usage": {"input_tokens": 1200, "output_tokens": 40}}])
    assert r.usage == {"input_tokens": 1200, "output_tokens": 40} and r.cost_usd is None


def test_world_diff_lists_changed_tables_only(anyproj):
    r = anyproj.run(script=[{"tool_calls": [REFUND]}, {"text": "x"}])
    d = r.runs[0].world_diff
    assert set(d) == {"orders", "refunds"}
    assert d["orders"]["changed"][0]["path"] == "status"
    assert d["refunds"]["added"][0]["id"] == "refunds_1"
