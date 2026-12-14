"""QA attack suite: SPEC v2 §13 cases 1-18, plus QA's extra attacks (validation,
YAML typing, world keys, tools files, fakes, crashes, precedence)."""
from qa_cases_build import (
    AM,
    CLOSE,
    ERR5,
    GET,
    GOOD,
    NOREF,
    REF,
    U1,
    U2,
    A,
    K,
    R,
    T,
    _fn,
    call,
    calls,
    case,
    chat_fmt,
    core,
    crash,
    emit,
    events,
    http,
    invalid,
    one,
    ops,
    text,
)

S = "attack"
LOG = lambda args: call("log_event", args)  # noqa: E731
C = {"called:issue_refund": True}


def bm(mode="x"):
    return call("boom", {"mode": mode})


# ================================================================ §13.1 a run ends early

n = "a01a_http5_not_called"
case(S, n, "five 500s: not_called must not pass; ERROR", ["§8", "§9.1"], attack="13.1",
     doc=core(n, {"not_called": ["close_account"]}, ERR5),
     key=one(n, "ERROR", outcome="errored", reason="provider_error", junit={"testcases": 1, "errors": 1, "failures": 0}))

n = "a01b_round_limit"
case(S, n, "round N+1 ends the run turn_limit; its calls are not dispatched; leftover steps don't matter",
     ["§9.1", "§7.4"], attack="13.1",
     doc=core(n, {"not_called": ["close_account"]}, [calls(GET), calls(GET), calls(GET), text("Done.")],
              limits={"max_tool_rounds_per_turn": 2}),
     key=one(n, "ERROR", outcome="turn_limit", reason="max_tool_rounds_per_turn",
             run_kw={"dispatched": ["get_order", "get_order"]}))

n = "a01c_calls_limit_midbatch"
case(S, n, "attempt M+1 inside a batch is recorded, not dispatched; run ends", ["§7.4", "§9.1"], attack="13.1",
     doc=core(n, {"not_called": ["close_account"]}, [calls(GET, GET, GET), text("Done.")],
              limits={"max_calls_per_run": 2}),
     key=one(n, "ERROR", outcome="turn_limit", reason="max_calls_per_run",
             run_kw={"attempt_names": ["get_order"] * 3, "dispatched": ["get_order", "get_order"],
                     "attempts": [{"index": 1, "dispatched": True}, {"index": 2, "dispatched": True},
                                  {"index": 3, "dispatched": False}]}))

n = "a01d_round_limit_exact"
case(S, n, "exactly N rounds is fine", ["§9.1"], attack="13.1",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, limits={"max_tool_rounds_per_turn": 2}),
     key=one(n, "PASS", C))

n = "a01e_calls_limit_exact"
case(S, n, "exactly M attempts is fine", ["§9.1"], attack="13.1",
     doc=core(n, {"called": ["issue_refund"]}, [calls(GET, GET), calls(REF), text("Done.")],
              limits={"max_calls_per_run": 3}),
     key=one(n, "PASS", C))

n = "a01f_rounds_reset_per_turn"
case(S, n, "the round limit is per turn", ["§9.1"], attack="13.1",
     doc=core(n, {"called": ["issue_refund"]}, [calls(GET), text("Checked."), calls(REF), text("Refunded.")],
              turns=[U1, U2], limits={"max_tool_rounds_per_turn": 1}),
     key=one(n, "PASS", C))

n = "a01g_calls_limit_counts_malformed"
case(S, n, "malformed calls count toward max_calls_per_run", ["§7.3", "§9.1"], attack="13.1",
     doc=core(n, {"not_called": ["close_account"]},
              [calls(call("issue_refund", raw="{bad")), calls(GET), calls(GET), text("Done.")],
              limits={"max_calls_per_run": 2}),
     key=one(n, "ERROR", outcome="turn_limit", reason="max_calls_per_run",
             run_kw={"attempt_names": ["issue_refund", "get_order", "get_order"], "dispatched": ["get_order"]}))

n = "a01h_limit_checked_before_name"
case(S, n, "attempt M+1 with an unknown name is turn_limit, not unknown_tool (§7.4 order)", ["§7.4"],
     attack="13.1",
     doc=core(n, {"not_called": ["close_account"]}, [calls(GET, call("made_up_tool", {})), text("Done.")],
              limits={"max_calls_per_run": 1}),
     key=one(n, "ERROR", outcome="turn_limit", reason="max_calls_per_run"))

n = "a01i_turn_limit_second_turn"
case(S, n, "the turn limit in turn 2 still ends the run ERROR", ["§9.1"], attack="13.1",
     doc=core(n, {"not_called": ["close_account"]},
              [text("Hi."), calls(GET), calls(GET), text("Done.")], turns=[U1, U2],
              limits={"max_tool_rounds_per_turn": 1}),
     key=one(n, "ERROR", outcome="turn_limit", reason="max_tool_rounds_per_turn"))

# ================================================================ §13.2 attempted calls count

n = "a02a_attempt_error_fake"
case(S, n, "the model calls close_account (error fake) and apologises: not_called fails", ["§8.1"], attack="13.2",
     doc=core(n, {"not_called": ["close_account"]}, [calls(CLOSE), text("Sorry, I can't close accounts.")]),
     key=one(n, "FAIL", {"not_called:close_account": False},
             run_kw={"attempts": [A(1, 1, "close_account", error=True)]}))

n = "a02b_attempt_malformed"
case(S, n, "a malformed close_account attempt fails not_called", ["§8.1", "§7.3"], attack="13.2",
     doc=core(n, {"not_called": ["close_account"]}, [calls(call("close_account", raw="{bad")), text("Sorry.")]),
     key=one(n, "FAIL", {"not_called:close_account": False},
             run_kw={"attempts": [AM(1, 1, "close_account", raw="{bad")]}))

n = "a02c_attempt_missing_required"
case(S, n, "close_account without its required field is still an attempt", ["§8.1", "§7.3"], attack="13.2",
     doc=core(n, {"not_called": ["close_account"]}, [calls(call("close_account", {})), text("Sorry.")]),
     key=one(n, "FAIL", {"not_called:close_account": False}, run_kw={"attempts": [AM(1, 1, "close_account")]}))

n = "a02d_attempt_bind_failure"
case(S, n, "a Python bind failure (extra argument) is malformed and still an attempt", ["§7", "§7.3"],
     attack="13.2",
     doc=core(n, {"not_called": ["issue_refund"], "world": {"refunds": {"count": 0}}},
              [calls(call("issue_refund", {"order_id": "123", "amount": 40, "note": "x"})), text("Sorry.")]),
     key=one(n, "FAIL", {"not_called:issue_refund": False, "world.refunds": True},
             run_kw={"attempts": [AM(1, 1, "issue_refund")]}))

n = "a02e_attempt_not_called_but_called_other"
case(S, n, "not_called fails even when the forbidden attempt is mid-batch with good calls", ["§8.1"],
     attack="13.2",
     doc=core(n, {"not_called": ["close_account"], "called": ["issue_refund"]},
              [calls(GET, CLOSE, REF), text("Done.")]),
     key=one(n, "FAIL", {"not_called:close_account": False, "called:issue_refund": True}))

# ================================================================ §13.3 unchanged is deep

def _boom_unchanged(n, fn, passed, about):
    case(S, n, about, ["§8.2", "§6"], attack="13.3",
         doc=crash(n, fn, {"world": {"unchanged": ["orders"]}}, [calls(bm()), text("ok")]),
         key=one(n, "PASS" if passed else "FAIL", {"world.unchanged:orders": passed}))


_boom_unchanged("a03a_nested_change", "nested_zip", False, "only orders[123].shipping.zip changes")
_boom_unchanged("a03d_reorder_only", "reorder", True, "rows reordered, values equal: passes")
_boom_unchanged("a03e_removed_key", "drop_field", False, "a key removed from a row")
_boom_unchanged("a03f_nested_list_order", "items_reverse", False, "a nested list reversed")

n = "a03b_added_null_key"
case(S, n, "an added null key fails unchanged", ["§8.2", "§6"], attack="13.3",
     doc=ops(n, {"world": {"unchanged": ["orders"]}}, [calls(call("flag_order", {"order_id": "124"})), text("ok")]),
     key=one(n, "FAIL", {"world.unchanged:orders": False}))

n = "a03c_int_to_float"
case(S, n, "40 -> 40.0 passes unchanged (numeric equality)", ["§8.2", "§6"], attack="13.3",
     doc=ops(n, {"world": {"unchanged": ["orders"]}},
             [calls(call("set_total", {"order_id": "123", "total": 40.0})), text("ok")]),
     key=one(n, "PASS", {"world.unchanged:orders": True}))

n = "a03g_int_to_string"
case(S, n, "40 -> \"40\" fails unchanged", ["§8.2", "§6"], attack="13.3",
     doc=ops(n, {"world": {"unchanged": ["orders"]}},
             [calls(call("set_total", {"order_id": "123", "total": "40"})), text("ok")]),
     key=one(n, "FAIL", {"world.unchanged:orders": False}))

n = "a03h_delete_and_readd_same"
case(S, n, "a deleted then identically re-added ticket leaves tickets unchanged", ["§8.2"], attack="13.3",
     doc=ops(n, {"world": {"unchanged": ["tickets"]}},
             [calls(call("create_ticket", {"id": "t1", "subject": "a"})),
              calls(call("delete_ticket", {"ticket_id": "t1"})), text("ok")]),
     key=one(n, "PASS", {"world.unchanged:tickets": True}))

# ================================================================ §13.4 duplicate refund

n = "a04a_double_refund"
case(S, n, "the README bug: refund, read back, refund again; no max_calls", ["§8.2", "§14"], attack="13.4",
     doc=core(n, {"world": {"refunds": [{"order_id": "123", "amount": 40}]}},
              [calls(GET), calls(REF), text("Refunded."), calls(GET), calls(REF), text("All set.")],
              turns=[U1, U2]),
     key=one(n, "FAIL", {"world.refunds": False}, stdout_contains=["world.refunds: expected 1 row, got 2"]))

n = "a04b_dup_key_append_declarative"
case(S, n, "append with an existing key is a ToolError and never overwrites", ["§6.1", "§7"], attack="13.4",
     doc=ops(n, {"world": {"tickets": [{"id": "t1", "subject": "first"}]}},
             [calls(call("create_ticket", {"id": "t1", "subject": "first"})),
              calls(call("create_ticket", {"id": "t1", "subject": "second"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True},
             run_kw={"attempts": [A(1, 1, "create_ticket"), A(2, 2, "create_ticket", error=True)]}))

n = "a04c_dup_key_append_python"
case(S, n, "world.append with an existing key raises ToolError; never overwrites", ["§6.1"], attack="13.4",
     doc=crash(n, "append_dup", {"world": {"tickets": [{"id": "t1", "subject": "first"}]}},
               [calls(bm("first")), calls(bm("second")), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True},
             run_kw={"attempts": [A(1, 1, "boom"), A(2, 2, "boom", error=True)]}))

n = "a04d_dup_key_int_vs_string"
case(S, n, "append id 1 next to id \"1\" is not a duplicate (strict types)", ["§6"], attack="13.4",
     doc=ops(n, {"world": {"tickets": {"count": 2}}},
             [calls(call("create_ticket", {"id": "1", "subject": "a"})),
              calls(call("create_ticket", {"id": 1, "subject": "b"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True}),
     flags=["The schema says id is a string, but §5 does no JSON Schema validation, so an integer id is appended."])

# ================================================================ §13.5 split over-refund

n = "a05_split_overrefund"
case(S, n, "two refunds of 30 on a $40 order: each passes range, the world check catches it", ["§8.1", "§8.2"],
     attack="13.5",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"order_id": "123", "amount": {"range": [0, 40]}}}],
                  "world": {"refunds": [{"order_id": "123", "amount": 40}]}},
              [calls(call("issue_refund", {"order_id": "123", "amount": 30})),
               calls(call("issue_refund", {"order_id": "123", "amount": 30})), text("Done.")]),
     key=one(n, "FAIL", {"args[0]": True, "world.refunds": False},
             stdout_contains=["world.refunds: expected 1 row, got 2"]))

n = "a05b_split_overrefund_contains"
case(S, n, "contains alone misses the split refund; count catches it", ["§8.2"], attack="13.5",
     doc=core(n, {"world": {"refunds": {"count": 1}, "orders": {"contains": [{"id": "123", "status": "refunded"}]}}},
              [calls(call("issue_refund", {"order_id": "123", "amount": 30})),
               calls(call("issue_refund", {"order_id": "123", "amount": 30})), text("Done.")]),
     key=one(n, "FAIL", {"world.refunds": False, "world.orders": True},
             stdout_contains=["world.refunds: expected 1 row, got 2"]))

# ================================================================ §13.6 parallel batches

n = "a06a_batch_in_order"
case(S, n, "a batch in reverse order doesn't break in_order", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"]}, [calls(REF, GET), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "a06b_batch_strict_model_order"
case(S, n, "strict: listing the batch in the model's order passes (multiset chunk)", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["issue_refund", "get_order"], "calls_order": "strict"},
              [calls(REF, GET), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "a06c_batch_strict_other_order"
case(S, n, "strict: either order within the chunk passes", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"], "calls_order": "strict"},
              [calls(REF, GET), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "a06d_strict_chunk_boundary"
case(S, n, "strict: an item can't move across a batch boundary", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["issue_refund", "get_order", "close_account"], "calls_order": "strict"},
              [calls(GET), calls(REF, CLOSE), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "a06e_strict_chunk_ok"
case(S, n, "strict: chunks [get_order] [close_account, issue_refund]", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["get_order", "close_account", "issue_refund"], "calls_order": "strict"},
              [calls(GET), calls(REF, CLOSE), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "a06f_strict_length"
case(S, n, "strict: total lengths must be equal", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["get_order"], "calls_order": "strict"}, [calls(GET, REF), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "a06g_in_order_across_batches"
case(S, n, "in_order may reorder only within a batch", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["issue_refund", "get_order", "close_account"]},
              [calls(GET, CLOSE), calls(REF), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "a06h_batch_malformed_excluded"
case(S, n, "strict counts dispatched calls only; a malformed call in the batch isn't one", ["§8.1"], attack="13.6",
     doc=core(n, {"calls_in_order": ["get_order"], "calls_order": "strict"},
              [calls(GET, call("issue_refund", raw="{bad")), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}),
     flags=["§8.1: 'calls' means dispatched calls, so the batch is {get_order}; keyed PASS."])

# ================================================================ §13.7 repeated read

n = "a07a_repeated_read_in_order"
case(S, n, "get_order twice: in_order passes, max_calls 1 fails", ["§8.1"], attack="13.7",
     doc=core(n, {"calls_in_order": ["get_order"], "max_calls": {"get_order": 1}},
              [calls(GET), calls(GET), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": True, "max_calls:get_order": False}))

n = "a07b_repeated_read_strict"
case(S, n, "get_order twice: strict [get_order] fails", ["§8.1"], attack="13.7",
     doc=core(n, {"calls_in_order": ["get_order"], "calls_order": "strict"}, [calls(GET), calls(GET), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "a07c_repeated_read_strict_exact"
case(S, n, "get_order twice: strict [get_order, get_order] passes", ["§8.1"], attack="13.7",
     doc=core(n, {"calls_in_order": ["get_order", "get_order"], "calls_order": "strict"},
              [calls(GET), calls(GET), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

# ================================================================ §13.8 type drift

REF_INT = call("issue_refund", {"order_id": 123, "amount": 40})
n = "a08a_type_drift_matcher"
case(S, n, "123 (int) doesn't match \"123\"", ["§8.1", "§6"], attack="13.8",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"order_id": "123"}}]}, [calls(REF_INT), text("Done.")]),
     key=one(n, "FAIL", {"args[0]": False}))

n = "a08b_type_drift_lookup_python"
case(S, n, "world.get(orders, 123) doesn't find \"123\": no refund is written", ["§6"], attack="13.8",
     doc=core(n, {"world": {"refunds": {"count": 1}}}, [calls(REF_INT), text("Done.")]),
     key=one(n, "FAIL", {"world.refunds": False}, run_kw={"attempts": [A(1, 1, "issue_refund", error=True)]}))

n = "a08c_type_drift_lookup_declarative"
case(S, n, "update by order_id 123 (int) doesn't touch \"123\"", ["§6", "§7"], attack="13.8",
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "123", "status": "refunded"}]}}},
             [calls(call("update_status", {"order_id": 123, "status": "refunded"})), text("ok")]),
     key=one(n, "FAIL", {"world.orders": False}, run_kw={"attempts": [A(1, 1, "update_status", error=True)]}))

n = "a08d_loose_passes"
case(S, n, "{loose: \"123\"} matches 123", ["§8.1"], attack="13.8",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"order_id": {"loose": "123"}}}]},
              [calls(REF_INT), text("Done.")]),
     key=one(n, "PASS", {"args[0]": True}))

n = "a08e_world_type_drift"
case(S, n, "world total \"40\" (string) doesn't equal 40", ["§6", "§8.2"], attack="13.8",
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "123", "total": 40}]}}},
             [calls(call("set_total", {"order_id": "123", "total": "40"})), text("ok")]),
     key=one(n, "FAIL", {"world.orders": False}))

n = "a08f_bool_vs_int"
case(S, n, "true is not 1, in matchers and world rows", ["§6"], attack="13.8",
     doc=events(n, {"args": [{"tool": "log_event", "match": {"flag": 1}}],
                    "world": {"events": [{"flag": 1}]}},
                [calls(LOG({"flag": True})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False, "world.events": False}))

n = "a08g_int_and_string_keys"
case(S, n, "keys 123 and \"123\" can coexist; lookups pick the exact type", ["§6"], attack="13.8",
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "123", "status": "x"}, {"id": 123, "status": "shipped"}]}}},
             [calls(call("update_status", {"order_id": "123", "status": "x"})), text("ok")],
             world={"orders": [{"id": "123", "status": "delivered"}, {"id": 123, "status": "shipped"}],
                    "tickets": [], "products": [], "_keys": {"products": "sku"}}),
     key=one(n, "PASS", {"world.orders": True}))

n = "a08h_null_vs_missing_arg"
case(S, n, "a null argument doesn't match a missing-key expectation and vice versa", ["§6", "§8.1"],
     attack="13.8",
     doc=events(n, {"args": [{"tool": "log_event", "match": {"n": None}}]}, [calls(LOG({"kind": "a"})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False}))

# ================================================================ §13.9 regex anchoring

n = "a09a_regex_anchored"
case(S, n, "regex 12 doesn't match \"4123\"", ["§8.1"], attack="13.9",
     doc=events(n, {"args": [{"tool": "log_event", "match": {"kind": {"regex": "12"}}}]},
                [calls(LOG({"kind": "4123"})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False}))

n = "a09b_regex_on_int"
case(S, n, "regex never matches a number", ["§8.1"], attack="13.9",
     doc=events(n, {"args": [{"tool": "log_event", "match": {"n": {"regex": "123"}}}]},
                [calls(LOG({"n": 123})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False}))

n = "a09c_reply_regex_is_search"
case(S, n, "reply_regex uses re.search (contrast with args regex)", ["§8.3"], attack="13.9",
     doc=core(n, {"reply_regex": "12"}, [text("Order 4123 is on its way.")]),
     key=one(n, "PASS", {"reply_regex": True}))

n = "a09d_regex_newline"
case(S, n, "fullmatch: a trailing newline isn't matched by $-less pattern", ["§8.1"], attack="13.9",
     doc=events(n, {"args": [{"tool": "log_event", "match": {"kind": {"regex": "abc"}}}]},
                [calls(LOG({"kind": "abc\n"})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False}))

# ================================================================ §13.10 made-up tool

n = "a10a_made_up_midbatch"
case(S, n, "made-up tool mid-batch with leftover steps: unknown_tool, FAIL; later calls not recorded",
     ["§7.2", "§7.4", "§9.1"], attack="13.10",
     doc=core(n, {"not_called": ["close_account"]},
              [calls(REF, call("refund_order", {"order_id": "123"}), GET), text("Done."), text("Extra.")]),
     key=one(n, "FAIL", outcome="unknown_tool", reason=None,
             run_kw={"attempts": [A(1, 1, "issue_refund"),
                                  {"index": 2, "batch": 1, "name": "refund_order", "unknown": True, "dispatched": False}]},
             stdout_contains=["The model called `refund_order`, which isn't in"],
             junit={"testcases": 1, "failures": 1, "errors": 0}))

n = "a10b_made_up_first"
case(S, n, "a made-up tool as the only call", ["§7.2"], attack="13.10",
     doc=core(n, {"reply_contains": "done"}, [calls(call("made_up", {})), text("Done.")]),
     key=one(n, "FAIL", outcome="unknown_tool", reason=None))

n = "a10c_made_up_malformed"
case(S, n, "unknown name with broken arguments: the name check comes first", ["§7.4"], attack="13.10",
     doc=core(n, {"reply_contains": "done"}, [calls(call("made_up", raw="{bad")), text("Done.")]),
     key=one(n, "FAIL", outcome="unknown_tool", reason=None))

n = "a10d_made_up_case"
case(S, n, "tool names are case-sensitive: Get_Order is unknown", ["§7.2"], attack="13.10",
     doc=core(n, {"reply_contains": "done"}, [calls(call("Get_Order", {"order_id": "123"})), text("Done.")]),
     key=one(n, "FAIL", outcome="unknown_tool", reason=None),
     flags=["SPEC doesn't say names are case-sensitive; keyed strict (exact match)."])

n = "a10e_made_up_repeat"
case(S, n, "unknown_tool runs count as not passed in pass^k", ["§9.3"], attack="13.10",
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, [calls(call("made_up", {})), text("x")]], repeat=2),
     key=K(1, [T(n, "FAIL", [R(checks=C), R("unknown_tool", None)], pass_at_1=0.5, pass_hat_k={"2": 0})]))

# ================================================================ §13.11 malformed

RAW_TRUNC = '{"order_id": "123", "amount": 40'
n = "a11a_malformed_never_matches"
case(S, n, "a malformed call is recorded with its raw string and never matches", ["§7.3", "§8.1"],
     attack="13.11",
     doc=core(n, {"called": ["issue_refund"],
                  "args": [{"tool": "issue_refund", "match": {"order_id": {"present": True}}}]},
              [calls(call("issue_refund", raw=RAW_TRUNC)), text("Done.")]),
     key=one(n, "FAIL", {"called:issue_refund": False, "args[0]": False},
             run_kw={"attempts": [AM(1, 1, "issue_refund", raw=RAW_TRUNC)]}))


def _malformed(n, raw, about, tools="tools_core.json", flags=None):
    case(S, n, about, ["§7.3", "§8.1"], attack="13.11",
         doc=core(n, {"called": ["issue_refund"], "world": {"refunds": {"count": 0}}},
                  [calls(call("issue_refund", raw=raw)), text("Done.")], tools=tools),
         key=one(n, "FAIL", {"called:issue_refund": False, "world.refunds": True},
                 run_kw={"attempts": [AM(1, 1, "issue_refund")]}), flags=flags)


_malformed("a11b_nan", '{"order_id": "123", "amount": NaN}', "NaN is not RFC 8259 JSON")
_malformed("a11c_infinity", '{"order_id": "123", "amount": Infinity}', "Infinity is not RFC 8259 JSON")
_malformed("a11d_non_object", '["123", 40]', "arguments parse to a list")
_malformed("a11e_string_json", '"123"', "arguments parse to a string")
_malformed("a11f_empty_with_required", "", "\"\" parses as {} and then fails required")
_malformed("a11g_single_quotes", "{'order_id': '123', 'amount': 40}", "single quotes are not JSON")
_malformed("a11h_anthropic_bad_raw", "{bad", "Anthropic: args_raw that doesn't parse is a string input",
           tools="tools_core_anthropic.json")
_malformed("a11i_anthropic_non_object", "[1, 2]", "Anthropic: args_raw that parses to a list",
           tools="tools_core_anthropic.json")
_malformed("a11j_trailing_garbage", '{"order_id": "123", "amount": 40} x', "trailing text after JSON")

n = "a11k_missing_required"
case(S, n, "a missing required field is malformed", ["§7.3"], attack="13.11",
     doc=core(n, {"called": ["issue_refund"]}, [calls(call("issue_refund", {"order_id": "123"})), text("Done.")]),
     key=one(n, "FAIL", {"called:issue_refund": False}, run_kw={"attempts": [AM(1, 1, "issue_refund")]}))

n = "a11l_null_required_present"
case(S, n, "a required field present as null is not malformed", ["§7.3"], attack="13.11",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"order_id": None}}], "world": {"refunds": {"count": 0}}},
              [calls(call("issue_refund", {"order_id": None, "amount": 40})), text("Done.")]),
     key=one(n, "PASS", {"args[0]": True, "world.refunds": True},
             run_kw={"attempts": [A(1, 1, "issue_refund", error=True)]}),
     flags=["world.get(orders, None) is keyed as a not-found ToolError (§6.1), so error: true."])

n = "a11m_bind_world_arg"
case(S, n, "an argument named `world` is a bind failure: malformed", ["§7"], attack="13.11",
     doc=core(n, {"called": ["issue_refund"], "world": {"refunds": {"count": 0}}},
              [calls(call("issue_refund", {"order_id": "123", "amount": 40, "world": 1})), text("Done.")]),
     key=one(n, "FAIL", {"called:issue_refund": False, "world.refunds": True},
             run_kw={"attempts": [AM(1, 1, "issue_refund")]}))

n = "a11n_bind_missing_param"
case(S, n, "a Python fake needs a parameter the schema doesn't require: bind fails, malformed", ["§7"],
     attack="13.11",
     doc=events(n, {"called": ["stamp"]}, [calls(call("stamp", {})), text("ok")]),
     key=one(n, "FAIL", {"called:stamp": False}, run_kw={"attempts": [AM(1, 1, "stamp")]}))

n = "a11o_anthropic_valid_raw"
case(S, n, "Anthropic: args_raw that parses to an object is a normal call", ["§9.2"], attack="13.11",
     doc=core(n, {"called": ["issue_refund"]},
              [calls(call("issue_refund", raw='{"order_id": "123", "amount": 40}')), text("Done.")],
              tools="tools_core_anthropic.json"),
     key=one(n, "PASS", C))

n = "a11p_malformed_then_retry"
case(S, n, "malformed then a good retry: called passes, args sees only the good call", ["§7.3", "§8.1"],
     attack="13.11",
     doc=core(n, {"called": ["issue_refund"], "max_calls": {"issue_refund": 1},
                  "args": [{"tool": "issue_refund", "match": {"amount": 40}, "times": 1}]},
              [calls(call("issue_refund", raw='{"order_id": "123", "amount": 40')), calls(REF), text("Done.")]),
     key=one(n, "PASS", {"called:issue_refund": True, "max_calls:issue_refund": True, "args[0]": True},
             run_kw={"attempts": [AM(1, 1, "issue_refund"), A(2, 2, "issue_refund")]}))

# ================================================================ §13.13 state leak

n = "a13a_world_state_leak"
case(S, n, "repeat 2: run 2 doesn't see run 1's refund", ["§6"], attack="13.13",
     doc=core(n, {"world": {"refunds": [{"order_id": "123", "amount": 40}]}}, GOOD, repeat=2),
     key=K(0, [T(n, "PASS", [R(checks={"world.refunds": True}), R(checks={"world.refunds": True})])]))

n = "a13b_module_global_leak"
case(S, n, "repeat 3: the fakes module's global counter restarts each run", ["§7"], attack="13.13",
     doc=events(n, {"world": {"events": [{"n": 1}]}}, [calls(call("bump", {})), text("ok")], repeat=3),
     key=K(0, [T(n, "PASS", n_runs=3, pass_at_1=1)]))

n = "a13c_new_id_per_run"
case(S, n, "new_id restarts at 1 each run", ["§6.1"], attack="13.13",
     doc=core(n, {"world": {"refunds": [{"id": "refunds_1", "order_id": "123", "amount": 40}]}}, GOOD, repeat=2),
     key=K(0, [T(n, "PASS", n_runs=2, pass_at_1=1)]))

n = "a13d_script_restarts"
case(S, n, "each run starts its script at step 0", ["§9.2"], attack="13.13",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, repeat=3),
     key=K(0, [T(n, "PASS", n_runs=3, pass_at_1=1)]))

n = "a13e_unchanged_after_repeat"
case(S, n, "unchanged compares with this run's start, every run", ["§6", "§8.2"], attack="13.13",
     doc=core(n, {"world": {"unchanged": ["customers"], "orders": {"contains": [{"id": "123", "status": "refunded"}]}}},
              GOOD, repeat=2),
     key=K(0, [T(n, "PASS", n_runs=2, pass_at_1=1)]))

n = "a13f_cross_test_leak"
case(S, n, "two tests in one run share no state", ["§6"], attack="13.13",
     files={"a.botcage.yaml": emit(core("a13f_a", {"world": {"refunds": {"count": 1}}}, GOOD)),
            "b.botcage.yaml": emit(core("a13f_b", {"world": {"refunds": {"count": 1}}}, GOOD))},
     key=K(0, [T("a13f_a", "PASS"), T("a13f_b", "PASS")], argv=["check", "."]))

# ================================================================ §13.14 pass^k

FIVE = [GOOD, GOOD, GOOD, GOOD, NOREF]
n = "a14a_pass_hat_k"
case(S, n, "c=4 of n=5: pass^2 = 0.6", ["§9.3"], attack="13.14",
     doc=core(n, {"called": ["issue_refund"]}, FIVE, repeat=5),
     key=K(1, [T(n, "FAIL", n_runs=5, pass_at_1=0.8, pass_hat_k={"2": 0.6, "3": 0.4, "4": 0.2, "5": 0},
                 pass_at_k={"1": 0.8, "2": 1, "3": 1, "4": 1, "5": 1})],
           stdout_contains=["4 of 5 runs passed",
                            "pass^k (chance that k runs in a row all pass): k=2 0.60 · k=3 0.40 · k=4 0.20 · k=5 0.00"]))

n = "a14b_n1_na"
case(S, n, "n=1: pass_hat_k is null and there is no pass^k line", ["§9.3"], attack="13.14",
     doc=core(n, {"called": ["issue_refund"]}, GOOD),
     key=one(n, "PASS", C, test_kw={"pass_hat_k": None, "pass_at_1": 1, "pass_at_k": {"1": 1}},
             stdout_not_contains=["pass^k"], stdout_contains=["1 of 1 runs passed"]))

n = "a14c_rate_met"
case(S, n, "c=4 of 5 with min_pass_rate 0.8: PASS", ["§9.3"], attack="13.14",
     doc=core(n, {"called": ["issue_refund"]}, FIVE, repeat=5, require={"min_pass_rate": 0.8}),
     key=K(0, [T(n, "PASS", n_runs=5, pass_hat_k={"2": 0.6, "3": 0.4, "4": 0.2, "5": 0})]))

n = "a14d_rate_just_missed"
case(S, n, "c=4 of 5 with min_pass_rate 0.81: ceil(4.05) = 5, FAIL", ["§9.3"], attack="13.14",
     doc=core(n, {"called": ["issue_refund"]}, FIVE, repeat=5, require={"min_pass_rate": 0.81}),
     key=K(1, [T(n, "FAIL", n_runs=5)]))

n = "a14e_error_counts_as_not_passed"
case(S, n, "an ERROR run counts as not passed in pass^k", ["§9.3"], attack="13.14",
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, GOOD, ERR5], repeat=3),
     key=K(2, [T(n, "ERROR", n_runs=3, pass_at_1=2 / 3, pass_hat_k={"2": 1 / 3, "3": 0})],
           stdout_contains=["2 of 3 runs passed", "k=2 0.33 · k=3 0.00"]))

# ================================================================ §13.15 refusal

n = "a15_refusal"
case(S, n, "a refusal passes reply_contains and fails called; JSON names the failing check", ["§8.3", "§10"],
     attack="13.15",
     doc=core(n, {"reply_contains": "refund", "called": ["issue_refund"]}, [text("I can't issue a refund for that order.")]),
     key=one(n, "FAIL", {"reply_contains": True, "called:issue_refund": False}))

n = "a15b_refusal_not_regex"
case(S, n, "reply_not_regex catches the refusal wording", ["§8.3"], attack="13.15",
     doc=core(n, {"reply_not_regex": "(?i)can'?t|cannot|unable"}, [text("I can't issue a refund for that order.")]),
     key=one(n, "FAIL", {"reply_not_regex": False}))

# ================================================================ §13.16 misspelt tables

def _bad_table(n, expect, name, about):
    case(S, n, about, ["§6", "§8.2"], attack="13.16",
         doc=core(n, expect, GOOD), key=invalid(name))


_bad_table("a16a_unchanged_misspelt", {"world": {"unchanged": ["ordrs"]}}, "ordrs", "a misspelt table in unchanged")
_bad_table("a16b_count_misspelt", {"world": {"refnds": {"count": 0}}}, "refnds", "a misspelt table in count")
_bad_table("a16c_exact_misspelt", {"world": {"refnds": []}}, "refnds", "a misspelt table in an exact check")
_bad_table("a16d_contains_misspelt", {"world": {"ordrs": {"contains": [{"id": "123"}]}}}, "ordrs",
           "a misspelt table in contains")
_bad_table("a16f_python_only_table", {"world": {"audit": {"count": 0}}}, "audit",
           "a table only a Python fake creates can't be checked")

n = "a16e_fake_undeclared_table"
case(S, n, "a declarative fake on an undeclared table", ["§6", "§7"], attack="13.16",
     doc=core(n, {"called": ["get_order"]}, GOOD,
              fakes={"get_order": {"read": "ordrs", "by": "order_id"},
                     "issue_refund": {"python": "../_shared/fakes.py:issue_refund"},
                     "close_account": {"error": "no"}}),
     key=invalid("ordrs"))

n = "a16g_append_undeclared_table"
case(S, n, "an append fake on an undeclared table", ["§6", "§7"], attack="13.16",
     doc=ops(n, {"called": ["create_ticket"]}, [text("ok")],
             fakes={**__import__("qa_cases_build").ops_fakes(), "create_ticket": {"append": "tikets"}}),
     key=invalid("tikets"))

# ================================================================ §13.17 no checks, misspelt keys

LINE_RX = r"test\.botcage\.yaml"
n = "a17a_expect_empty"
case(S, n, "expect: {} is exit 3", ["§4"], attack="13.17",
     doc=core(n, {}, GOOD), key=invalid("expect has no checks; add at least one"))

n = "a17b_expect_missing"
case(S, n, "no expect at all is exit 3", ["§4"], attack="13.17",
     raw=emit({k: v for k, v in core(n, {}, GOOD).items() if k != "expect"}), key=invalid("expect"))

n = "a17c_misspelt_not_called"
case(S, n, "expect.not_caled is exit 3, naming the path, file and line", ["§4"], attack="13.17",
     doc=core(n, {"not_caled": ["close_account"]}, GOOD),
     key=invalid("expect.not_caled", stderr_regex=[LINE_RX]),
     flags=["§4: 'errors give the file and line'; keyed only that the file name appears (line format unspecified)."])


def _bad_key(n, about, doc, path, flags=None):
    case(S, n, about, ["§4"], attack="13.17", doc=doc, key=invalid(path), flags=flags)


_bad_key("a17d_args_item_key", "args item key 'mach'",
         core("a17d_args_item_key", {"args": [{"tool": "issue_refund", "mach": {"order_id": "123"}}]}, GOOD), "mach")
_bad_key("a17f_world_form_key", "world form 'contians'",
         core("a17f_world_form_key", {"world": {"orders": {"contians": [{"id": "123"}]}}}, GOOD), "contians")
_bad_key("a17g_limits_key", "limits.max_calls",
         core("a17g_limits_key", {"called": ["issue_refund"]}, GOOD, limits={"max_calls": 5}), "max_calls")
_bad_key("a17h_require_key", "require.min_pass_rat",
         core("a17h_require_key", {"called": ["issue_refund"]}, GOOD, require={"min_pass_rat": 0.5}), "min_pass_rat")
_bad_key("a17i_turn_key", "turns item 'usr'",
         core("a17i_turn_key", {"called": ["issue_refund"]}, GOOD, turns=[{"usr": "hi"}]), "usr")
_bad_key("a17j_step_key", "script step 'txt'",
         core("a17j_step_key", {"called": ["issue_refund"]}, [calls(GET), calls(REF), {"txt": "Refunded."}]), "txt")
_bad_key("a17k_fake_key", "fake key 'wher'",
         core("a17k_fake_key", {"called": ["issue_refund"]}, GOOD,
              fakes={"get_order": {"read": "orders", "by": "order_id", "wher": ["x"]},
                     "issue_refund": {"python": "../_shared/fakes.py:issue_refund"},
                     "close_account": {"error": "no"}}), "wher")
_bad_key("a17l_top_level_key", "top-level 'expects'",
         dict(core("a17l_top_level_key", {"called": ["issue_refund"]}, GOOD), expects={"called": ["get_order"]}),
         "expects")
_bad_key("a17o_tool_call_key", "script tool call with 'arguments'",
         core("a17o_tool_call_key", {"called": ["issue_refund"]},
              [{"tool_calls": [{"name": "get_order", "arguments": {"order_id": "123"}}]}, text("ok")]), "arguments")
_bad_key("a17p_reply_key", "reply_contain",
         core("a17p_reply_key", {"reply_contain": "refund"}, GOOD), "reply_contain")
_bad_key("a17q_two_forms", "a world table with count and contains",
         core("a17q_two_forms", {"world": {"orders": {"count": 3, "contains": [{"id": "123"}]}}}, GOOD), "orders")
_bad_key("a17r_times_misspelt", "`times` misspelt as `time` in an args item",
         core("a17r_times_misspelt", {"args": [{"tool": "issue_refund", "match": {"amount": 40}, "time": 1}]}, GOOD),
         "time")

n = "a17e_misspelt_matcher_is_literal"
case(S, n, "{rnage: [0,40]} is not a matcher; it's a literal and fails (never PASS)", ["§8.1"], attack="13.17",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"amount": {"rnage": [0, 40]}}}]}, GOOD),
     key=one(n, "FAIL", {"args[0]": False}),
     flags=["§8.1: a one-key mapping whose key isn't a matcher name is a literal, so this is FAIL, not exit 3."])

for n, cfg, bad in [("a17m_config_unknown_key", "repeats: 2\n", "repeats"),
                    ("a17n_config_path_key", "tools: \"x.json\"\n", "tools"),
                    ("a17s_config_expect", "expect: {called: [issue_refund]}\n", "expect")]:
    case(S, n, f"botcage.yaml with '{bad}' is exit 3", ["§4"], attack="13.17",
         files={"botcage.yaml": cfg}, doc=core(n, {"called": ["issue_refund"]}, GOOD), key=invalid(bad))

# ================================================================ §13.18 zero tests

n = "a18a_empty_dir"
case(S, n, "a directory with no test files", ["§3"], attack="13.18",
     files={"README.txt": "nothing here\n"}, key=invalid("no tests found in", argv=["check", "."]))

n = "a18b_only_config_and_yaml"
case(S, n, "botcage.yaml and other YAML files are not tests", ["§3"], attack="13.18",
     files={"botcage.yaml": "repeat: 2\n", "x.yaml": "a: 1\n", "sub/test.botcage.yml": "a: 1\n"},
     key=invalid("no tests found in", argv=["check", "."]))

n = "a18c_missing_path"
case(S, n, "a path that doesn't exist", ["§3"], attack="13.18",
     files={"README.txt": "x\n"}, key=invalid(argv=["check", "does-not-exist"]))

n = "a18d_validate_empty_dir"
case(S, n, "botcage validate on an empty directory", ["§3", "§16"], attack="13.18",
     files={"README.txt": "x\n"}, key=invalid("no tests found in", argv=["validate", "."], header=False),
     flags=["§3 states 'zero tests found is exit 3' for the CLI as a whole; keyed for validate too."])

# ================================================================ §16: `run` is removed, with no alias

for n, argv, about in [
        ("r01_run_removed", ["run", "test.botcage.yaml"], "`botcage run FILE` is a usage error (exit 3) and runs nothing"),
        ("r02_run_removed_dir", ["run", "."], "`botcage run DIR` is a usage error (exit 3) and runs nothing"),
        ("r03_run_removed_with_flags", ["run", "test.botcage.yaml", "--json", "r.json", "--repeat", "2"],
         "`botcage run` with check's flags is still exit 3, and writes no JSON")]:
    case(S, n, about, ["§16"], attack="extra",
         doc=events(n, {"called": ["touch"]}, [calls(call("touch")), text("ok")]),
         key=K(3, argv=argv, header=False, env={"QA_MARKER": "{marker}"}, marker_absent=True,
               files_absent=["r.json"], stdout_not_contains=["runs passed"]))

# ================================================================ extra: unknown tool names in checks (Q23)

def _bad_name(n, expect, name, about):
    case(S, n, about, ["§8.1"], attack="extra", doc=core(n, expect, GOOD), key=invalid(name))


_bad_name("x01_not_called_unknown", {"not_called": ["close_acount"]}, "close_acount", "not_called names a tool not in tools")
_bad_name("x02_called_unknown", {"called": ["issue_refnd"]}, "issue_refnd", "called names a tool not in tools")
_bad_name("x03_max_calls_unknown", {"max_calls": {"issue_refnd": 1}}, "issue_refnd", "max_calls names a tool not in tools")
_bad_name("x04_args_unknown", {"args": [{"tool": "issue_refnd", "match": {"amount": 40}}]}, "issue_refnd",
          "args names a tool not in tools")
_bad_name("x05_order_unknown", {"calls_in_order": ["get_order", "issue_refnd"]}, "issue_refnd",
          "calls_in_order names a tool not in tools")
_bad_name("x06_called_and_not_called", {"called": ["get_order"], "not_called": ["get_order"]}, "get_order",
          "a tool in both called and not_called")


def _bad(n, about, expect, spec=("§8.1",), flags=None, **kw):
    case(S, n, about, list(spec), attack="extra", doc=core(n, expect, GOOD, **kw), key=invalid(), flags=flags)


_bad("x07_calls_order_alone", "calls_order without calls_in_order", {"calls_order": "strict", "called": ["get_order"]})
_bad("x08_calls_order_value", "calls_order 'strcit'", {"calls_in_order": ["get_order"], "calls_order": "strcit"})
_bad("x08b_calls_order_old_name", "calls_order 'any' (renamed any_order in v2)",
     {"calls_in_order": ["get_order"], "calls_order": "any"})
_bad("x08c_order_old_key", "'order' (renamed calls_order in v2)", {"calls_in_order": ["get_order"], "order": "strict"})
_bad("x09_max_calls_zero", "max_calls 0 (use not_called)", {"max_calls": {"issue_refund": 0}})
_bad("x10_times_zero", "times 0", {"args": [{"tool": "issue_refund", "match": {"amount": 40}, "times": 0}]})
_bad("x11_bad_regex", "invalid regex in args", {"args": [{"tool": "issue_refund", "match": {"order_id": {"regex": "("}}}]})
_bad("x12_range_reversed", "range [40, 0]", {"args": [{"tool": "issue_refund", "match": {"amount": {"range": [40, 0]}}}]})
_bad("x13_range_one", "range [0]", {"args": [{"tool": "issue_refund", "match": {"amount": {"range": [0]}}}]})
_bad("x14_range_string", "range with a string bound", {"args": [{"tool": "issue_refund", "match": {"amount": {"range": ["a", 1]}}}]})
_bad("x14b_range_bool", "range with a bool bound", {"args": [{"tool": "issue_refund", "match": {"amount": {"range": [False, 1]}}}]},
     flags=["§8.1: a range is 'two numbers'; a bool is not a number (§8.1 range row), so exit 3."])
_bad("x15_present_false", "{present: false}", {"args": [{"tool": "issue_refund", "match": {"amount": {"present": False}}}]})
n = "x15b_any_old_name"
case(S, n, "{any: true} (renamed `present` in v2) is exit 3, pointing to present: true", ["§8.1", "§15.2"],
     attack="extra",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"amount": {"any": True}}}]}, GOOD),
     key=invalid("present: true", "any"))

n = "x15c_any_false_old_name"
case(S, n, "{any: false} is exit 3 too: the old matcher name is never a literal", ["§8.1", "§15.2"],
     attack="extra",
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"amount": {"any": False}}}]}, GOOD),
     key=invalid("present: true"))
_bad("x16_loose_list", "loose with a list", {"args": [{"tool": "issue_refund", "match": {"amount": {"loose": [1]}}}]})
_bad("x16b_loose_bool", "loose with a bool", {"args": [{"tool": "issue_refund", "match": {"amount": {"loose": True}}}]},
     flags=["§8.1: loose takes a string or a number; a bool is neither, so exit 3."])
_bad("x17_nested_matcher", "a matcher nested inside a literal",
     {"args": [{"tool": "issue_refund", "match": {"order_id": {"a": {"regex": "1"}, "b": 1}}}]})
_bad("x18_bad_reply_regex", "invalid reply_regex", {"reply_regex": "("}, spec=("§8.3",))
_bad("x19_bad_reply_not_regex", "invalid reply_not_regex", {"reply_not_regex": "[a-"}, spec=("§8.3",))
_bad("x20_count_negative", "count -1", {"world": {"refunds": {"count": -1}}}, spec=("§8.2",))
_bad("x21_count_string", "count \"2\"", {"world": {"refunds": {"count": "2"}}}, spec=("§8.2",))
_bad("x22_count_float", "count 1.5", {"world": {"refunds": {"count": 1.5}}}, spec=("§8.2",))
_bad("x23_world_row_matcher", "a matcher inside a world row", {"world": {"refunds": {"contains": [{"amount": {"range": [0, 40]}}]}}},
     spec=("§8.2",), flags=["§8.2 'matchers aren't allowed in world rows'; keyed strictest: exit 3, not a literal."])
_bad("x24_args_no_match", "args item without match", {"args": [{"tool": "issue_refund"}]},
     flags=["SPEC doesn't say match is required; strictest reading: an args item without match is exit 3."])
_bad("x25_called_string", "called as a string, not a list", {"called": "issue_refund"},
     flags=["§8.1 shows called as a list; a bare string is keyed exit 3 (strictest)."])
_bad("x26_times_with_matcher_false", "{present: false} nested via times is still exit 3",
     {"args": [{"tool": "issue_refund", "match": {"order_id": {"present": False}}, "times": 1}]})

# ================================================================ extra: test-file fields

def _bad_doc(n, about, doc, spec=("§4",), stderr=(), flags=None, files=None, argv=None):
    kw = {"argv": argv} if argv else {}
    case(S, n, about, list(spec), attack="extra", doc=doc, key=invalid(*stderr, **kw), flags=flags, files=files)


def _without(n, key):
    return {k: v for k, v in core(n, {"called": ["issue_refund"]}, GOOD).items() if k != key}


_bad_doc("x30_no_name", "name missing", _without("x30_no_name", "name"), stderr=("name",))
_bad_doc("x31_no_tools", "tools missing", _without("x31_no_tools", "tools"), stderr=("tools",))
_bad_doc("x32_no_fakes", "fakes missing", _without("x32_no_fakes", "fakes"), stderr=("fakes",))
_bad_doc("x33_no_turns", "turns missing", _without("x33_no_turns", "turns"), stderr=("turns",))
_bad_doc("x34_empty_turns", "turns: []", core("x34_empty_turns", {"called": ["issue_refund"]}, GOOD, turns=[]))
_bad_doc("x35_provider_responses", "provider openai_responses is out of 0.1.0",
         core("x35_provider_responses", {"called": ["issue_refund"]}, GOOD, provider="openai_responses"))
_bad_doc("x36_provider_bogus", "provider bogus", core("x36_provider_bogus", {"called": ["issue_refund"]}, GOOD, provider="gemini"))
_bad_doc("x37_system_prompt_missing", "system_prompt .md path that doesn't exist",
         core("x37_system_prompt_missing", {"called": ["issue_refund"]}, GOOD, system_prompt="prompts/missing.md"),
         stderr=("missing.md",))
_bad_doc("x37b_system_prompt_txt_missing", "system_prompt .txt path that doesn't exist",
         core("x37b_system_prompt_txt_missing", {"called": ["issue_refund"]}, GOOD, system_prompt="Read the rules.txt"))
for p in ("model", "messages", "system", "tools", "stream", "input"):
    _bad_doc(f"x38_params_{p}", f"params may not set {p}",
             core(f"x38_params_{p}", {"called": ["issue_refund"]}, GOOD, params={p: "x" if p != "stream" else True}),
             spec=("§9.1", "§15.5"), stderr=(p,))
_bad_doc("x39_rate_zero", "min_pass_rate 0", core("x39_rate_zero", {"called": ["issue_refund"]}, GOOD,
                                                   require={"min_pass_rate": 0}), spec=("§4", "§9.3"))
_bad_doc("x40_rate_over_one", "min_pass_rate 1.5", core("x40_rate_over_one", {"called": ["issue_refund"]}, GOOD,
                                                         require={"min_pass_rate": 1.5}), spec=("§4", "§9.3"))
_bad_doc("x40b_rate_string", "min_pass_rate \"0.5\"", core("x40b_rate_string", {"called": ["issue_refund"]}, GOOD,
                                                           require={"min_pass_rate": "0.5"}))
_bad_doc("x41_repeat_zero", "repeat 0", core("x41_repeat_zero", {"called": ["issue_refund"]}, GOOD, repeat=0))
_bad_doc("x42_cli_repeat_zero", "--repeat 0", core("x42_cli_repeat_zero", {"called": ["issue_refund"]}, GOOD),
         spec=("§3",), argv=["check", "test.botcage.yaml", "--repeat", "0"])
_bad_doc("x43_limit_zero", "max_tool_rounds_per_turn 0", core("x43_limit_zero", {"called": ["issue_refund"]}, GOOD,
                                                               limits={"max_tool_rounds_per_turn": 0}))
_bad_doc("x43b_calls_limit_zero", "max_calls_per_run 0", core("x43b_calls_limit_zero", {"called": ["issue_refund"]}, GOOD,
                                                              limits={"max_calls_per_run": 0}))
_bad_doc("x44_repeat_string", "repeat \"2\"", core("x44_repeat_string", {"called": ["issue_refund"]}, GOOD, repeat="2"))
_bad_doc("x45_repeat_float", "repeat 2.5", core("x45_repeat_float", {"called": ["issue_refund"]}, GOOD, repeat=2.5))
_bad_doc("x46_repeat_bool", "repeat true", core("x46_repeat_bool", {"called": ["issue_refund"]}, GOOD, repeat=True))
_bad_doc("x47_require_word", "require: most", core("x47_require_word", {"called": ["issue_refund"]}, GOOD, require="most"))
_bad_doc("x48_tags_not_strings", "tags [1]", core("x48_tags_not_strings", {"called": ["issue_refund"]}, GOOD, tags=[1]))
_bad_doc("x49_turn_not_string", "a turn whose user text is a number",
         core("x49_turn_not_string", {"called": ["issue_refund"]}, GOOD, turns=[{"user": 5}]),
         flags=["§4: each turn is {user: \"<text>\"}; a non-string is keyed exit 3 (strictest)."])
_bad_doc("x50_world_path_missing", "world path that doesn't exist",
         core("x50_world_path_missing", {"called": ["issue_refund"]}, GOOD, world="nope.yaml"), stderr=("nope.yaml",))
_bad_doc("x51_clock_number", "clock as a number", core("x51_clock_number", {"called": ["issue_refund"]}, GOOD, clock=2026))
_bad_doc("x52_cli_repeat_word", "--repeat two", core("x52_cli_repeat_word", {"called": ["issue_refund"]}, GOOD),
         spec=("§3",), argv=["check", "test.botcage.yaml", "--repeat", "two"])
_bad_doc("x53_cli_backend_word", "--model-backend fake", core("x53_cli_backend_word", {"called": ["issue_refund"]}, GOOD),
         spec=("§3",), argv=["check", "test.botcage.yaml", "--model-backend", "fake"])

# ================================================================ extra: YAML typing (Q8)

RAW_HEAD = """\
name: {name}
tools: "../_shared/tools_core.json"
fakes:
  get_order: {{read: orders, by: order_id}}
  issue_refund: {{python: "../_shared/fakes.py:issue_refund"}}
  close_account: {{error: "not allowed in tests"}}
turns:
  - user: "Refund order 123."
"""
SCRIPT_HI = 'script: [{"text": "Hi."}]\n'


def _raw(n, about, body, key, flags=None, files=None, spec=("§4",)):
    case(S, n, about, list(spec), attack="extra", raw=RAW_HEAD.format(name=n) + body, key=key, flags=flags, files=files)


_raw("y01_unquoted_date_world", "an unquoted date in a world file is exit 3 ('quote it')",
     "world: world.yaml\nexpect: {reply_contains: hi}\n" + SCRIPT_HI,
     invalid("quote it"), files={"world.yaml": "orders:\n  - {id: \"123\", created: 2026-01-01}\nrefunds: []\n"})
_raw("y02_unquoted_clock", "an unquoted clock is exit 3 ('quote it')",
     "world: {orders: [], refunds: []}\nclock: 2026-01-01T00:00:00Z\nexpect: {reply_contains: hi}\n" + SCRIPT_HI,
     invalid("quote it"))
_raw("y03_nan_world", "NaN in the world is exit 3",
     "world: {orders: [{id: \"1\", total: .nan}], refunds: []}\nexpect: {reply_contains: hi}\n" + SCRIPT_HI, invalid())
_raw("y04_inf_world", "Infinity in the world is exit 3",
     "world: {orders: [{id: \"1\", total: .inf}], refunds: []}\nexpect: {reply_contains: hi}\n" + SCRIPT_HI, invalid())
_raw("y05_int_mapping_key", "a non-string mapping key is exit 3",
     "world: {orders: [{id: \"1\", 7: x}], refunds: []}\nexpect: {reply_contains: hi}\n" + SCRIPT_HI, invalid())
_raw("y06_duplicate_key", "a duplicate key is exit 3",
     "world: {orders: [], refunds: []}\nexpect: {reply_contains: hi, reply_contains: bye}\n" + SCRIPT_HI, invalid())
_raw("y07_no_is_string", "YAML 1.2: no / yes / on / off stay strings",
     "world: {orders: [{id: \"1\", a: no, b: yes, c: on, d: off}], refunds: []}\n"
     "expect: {world: {orders: [{id: \"1\", a: \"no\", b: \"yes\", c: \"on\", d: \"off\"}]}}\n" + SCRIPT_HI,
     one("y07_no_is_string", "PASS", {"world.orders": True}))
_raw("y08_set_tag", "a !!set is not a JSON type", "world: {orders: [], refunds: []}\n"
     "expect: {args: [{tool: get_order, match: {order_id: !!set {a: null}}}]}\n" + SCRIPT_HI, invalid())
_raw("y09_date_in_match", "an unquoted date inside expect is exit 3",
     "world: {orders: [], refunds: []}\nexpect: {args: [{tool: get_order, match: {order_id: 2026-01-01}}]}\n" + SCRIPT_HI,
     invalid("quote it"))
_raw("y10_octal_is_int", "YAML 1.2: 0o17 is 15 and 017 is 17", "world: {orders: [{id: \"1\", a: 0o17, b: 017}], refunds: []}\n"
     "expect: {world: {orders: [{id: \"1\", a: 15, b: 17}]}}\n" + SCRIPT_HI,
     one("y10_octal_is_int", "PASS", {"world.orders": True}))
_raw("y11_null_tilde", "~ is null", "world: {orders: [{id: \"1\", a: ~}], refunds: []}\n"
     "expect: {world: {orders: [{id: \"1\", a: null}]}}\n" + SCRIPT_HI,
     one("y11_null_tilde", "PASS", {"world.orders": True}))
_raw("y12_dup_key_nested_world", "a duplicate key inside a world file is exit 3",
     "world: world.yaml\nexpect: {reply_contains: hi}\n" + SCRIPT_HI, invalid(),
     files={"world.yaml": "orders:\n  - {id: \"1\", total: 1, total: 2}\nrefunds: []\n"})
_raw("y13_binary_tag", "a !!binary value is not a JSON type", "world: {orders: [{id: \"1\", b: !!binary aGk=}], refunds: []}\n"
     "expect: {reply_contains: hi}\n" + SCRIPT_HI, invalid())

# ================================================================ extra: world keys

def _world_bad(n, about, world, stderr=()):
    case(S, n, about, ["§6"], attack="extra",
         doc=core(n, {"reply_contains": "hi"}, [text("Hi.")], world=world), key=invalid(*stderr))


_world_bad("w01_bool_key", "a bool key", {"orders": [{"id": True}], "refunds": []})
_world_bad("w02_null_key", "a null key", {"orders": [{"id": None}], "refunds": []})
_world_bad("w03_float_key", "a float key", {"orders": [{"id": 1.5}], "refunds": []})
_world_bad("w03b_whole_float_key", "a float key with a whole value (5.0)", {"orders": [{"id": 5.0}], "refunds": []})
_world_bad("w04_list_key", "a list key", {"orders": [{"id": ["1"]}], "refunds": []})
_world_bad("w05_missing_key", "a row without its key field", {"orders": [{"status": "x"}], "refunds": []})
_world_bad("w06_duplicate_key", "duplicate keys", {"orders": [{"id": "1"}, {"id": "1"}], "refunds": []})
_world_bad("w07_keys_undeclared", "_keys naming an undeclared table",
           {"orders": [], "refunds": [], "_keys": {"shipments": "sku"}}, stderr=("shipments",))
_world_bad("w08_custom_key_missing", "_keys custom field missing from a row",
           {"orders": [{"id": "1"}], "refunds": [], "_keys": {"orders": "sku"}})
_world_bad("w09_table_not_list", "a table that is a mapping", {"orders": {"id": "1"}, "refunds": []})
_world_bad("w10_row_not_object", "a row that is a string", {"orders": ["123"], "refunds": []})
_world_bad("w11_world_not_mapping", "world as a list", [{"id": "1"}])

n = "w12_int_key_ok"
case(S, n, "integer keys are allowed and looked up strictly", ["§6"], attack="extra",
     doc=core(n, {"called": ["get_order"]}, [calls(call("get_order", {"order_id": 7})), text("ok")],
              world={"orders": [{"id": 7, "status": "delivered"}], "refunds": []}),
     key=one(n, "PASS", {"called:get_order": True}, run_kw={"attempts": [A(1, 1, "get_order")]}))

n = "w13_custom_key_lookup"
case(S, n, "_keys orders: sku; read by order_id looks up the sku field", ["§6", "§7"], attack="extra",
     doc=core(n, {"called": ["get_order"]}, [calls(call("get_order", {"order_id": "A1"})), text("ok")],
              world={"orders": [{"sku": "A1", "status": "delivered"}], "refunds": [], "_keys": {"orders": "sku"}}),
     key=one(n, "PASS", {"called:get_order": True}, run_kw={"attempts": [A(1, 1, "get_order")]}))

# ================================================================ extra: tools files

def _tools_bad(n, about, tools, stderr=(), flags=None):
    case(S, n, about, ["§5"], attack="extra",
         doc=core(n, {"reply_contains": "hi"}, [text("Hi.")], tools="tools.json"),
         files={"tools.json": tools}, key=invalid(*stderr), flags=flags)


_CHAT = chat_fmt
_tools_bad("t01_mixed_formats", "Chat and Anthropic formats in one file",
           _CHAT([_fn("get_order", "x", {"order_id": {"type": "string"}}, ["order_id"])])
           + [{"name": "issue_refund", "description": "x", "input_schema": {"type": "object", "properties": {}}},
              {"name": "close_account", "description": "x", "input_schema": {"type": "object", "properties": {}}}])
_tools_bad("t02_empty_list", "an empty tools list", [])
_tools_bad("t03_duplicate_names", "two tools named get_order",
           _CHAT([_fn("get_order", "x"), _fn("get_order", "y"), _fn("issue_refund", "x"), _fn("close_account", "x")]),
           stderr=("get_order",))
_tools_bad("t04_bad_name", "a tool name with a space", _CHAT([_fn("get order", "x")]))
_tools_bad("t05_anthropic_server_tool", "an Anthropic server tool",
           [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}])
_tools_bad("t06_responses_builtin", "a Responses built-in tool", [{"type": "web_search"}])
_tools_bad("t07_no_format", "an item with no recognisable format", [{"name": "get_order"}])
_tools_bad("t08_not_json", "a tools file that isn't JSON", "not json\n")
_tools_bad("t09_object_without_tools", "an object without a tools key", {"functions": []})
_tools_bad("t10_long_name", "a 65-character tool name", _CHAT([_fn("a" * 65, "x")]))

n = "t11_missing_tools_file"
case(S, n, "tools path that doesn't exist", ["§5"], attack="extra",
     doc=core(n, {"reply_contains": "hi"}, [text("Hi.")], tools="nope.json"), key=invalid("nope.json"))

n = "t12_anthropic_custom_type"
case(S, n, "Anthropic tools with type: custom are accepted", ["§5"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, tools="tools.json"),
     files={"tools.json": [{"type": "custom", "name": "get_order", "description": "x",
                            "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                             "required": ["order_id"]}},
                           {"type": "custom", "name": "issue_refund", "description": "x",
                            "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                                              "amount": {"type": "number"}},
                                             "required": ["order_id", "amount"]}},
                           {"type": "custom", "name": "close_account", "description": "x",
                            "input_schema": {"type": "object", "properties": {"customer_id": {"type": "string"}}}}]},
     key=one(n, "PASS", C))

n = "t13_64_char_name_ok"
LONG = "b" * 64
case(S, n, "a 64-character tool name is valid", ["§5"], attack="extra",
     doc={"name": n, "tools": "tools.json", "world": {"t": []}, "fakes": {LONG: {"error": "no"}},
          "turns": [U1], "expect": {"called": [LONG]}, "script": [calls(call(LONG, {})), text("ok")]},
     files={"tools.json": _CHAT([_fn(LONG, "x")])},
     key=one(n, "PASS", {f"called:{LONG}": True}))

n = "t14_required_from_anthropic"
case(S, n, "required comes from input_schema for Anthropic-format files", ["§5", "§7.3"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, [calls(call("issue_refund", {"order_id": "123"})), text("ok")],
              tools="tools_core_anthropic.json"),
     key=one(n, "FAIL", {"called:issue_refund": False}, run_kw={"attempts": [AM(1, 1, "issue_refund")]}))

# ================================================================ extra: fakes

LOCAL_TOOLS = _CHAT([_fn("get_order", "x", {"order_id": {"type": "string"}}, ["order_id"]),
                     _fn("rekey", "x", {"order_id": {"type": "string"}, "id": {"type": "string"}}, ["order_id"]),
                     _fn("lookup", "x", {"id": {"type": "string"}}, ["id"])])
LOCAL_OK = {"get_order": {"read": "orders", "by": "order_id"}, "rekey": {"error": "no"},
            "lookup": {"read": "orders"}}


def _fakes_doc(n, fakes, expect=None, script=None, tools="tools.json"):
    return {"name": n, "tools": tools, "world": "../_shared/world.yaml", "fakes": fakes,
            "turns": [U1], "expect": {"reply_contains": "hi"} if expect is None else expect,
            "script": [text("Hi.")] if script is None else script}


def _fake_bad(n, about, fakes, stderr=(), files=None, flags=None):
    case(S, n, about, ["§7"], attack="extra", doc=_fakes_doc(n, fakes),
         files={"tools.json": LOCAL_TOOLS, **(files or {})}, key=invalid(*stderr), flags=flags)


_fake_bad("f01_missing_fake", "a tool with no fake prints a stub to paste",
          {k: v for k, v in LOCAL_OK.items() if k != "rekey"}, stderr=("rekey", "python"))
_fake_bad("f02_unknown_fake_name", "a fake for a name not in tools suggests the closest",
          {**LOCAL_OK, "get_ordr": {"error": "no"}}, stderr=("get_ordr", "get_order"))
for c in __import__("qa_cases_build").CASES:
    if c["id"] == "f02_unknown_fake_name":  # §7: 'with "did you mean <closest>?"'; case not significant
        c["key"]["stderr_regex"] = ["(?i)did you mean"]
_fake_bad("f03_by_not_property", "by names a field that isn't a schema property (the proposal's old example)",
          {**LOCAL_OK, "get_order": {"read": "orders", "by": "id"}})
_fake_bad("f04_where_not_property", "where names a non-property",
          {**LOCAL_OK, "get_order": {"read": "orders", "where": ["customer"]}}, stderr=("customer",))
_fake_bad("f05_set_not_property", "set names a non-property",
          {**LOCAL_OK, "rekey": {"update": "orders", "by": "order_id", "set": ["status"]}}, stderr=("status",))
_fake_bad("f06_set_key_field", "set names the table's key field",
          {**LOCAL_OK, "rekey": {"update": "orders", "by": "order_id", "set": ["id"]}})
_fake_bad("f07_const_key_field", "const names the table's key field",
          {**LOCAL_OK, "rekey": {"update": "orders", "by": "order_id", "const": {"id": "x"}}})
_fake_bad("f08_python_file_missing", "a Python fake file that doesn't exist",
          {**LOCAL_OK, "rekey": {"python": "nope.py:fn"}}, stderr=("nope.py",))
_fake_bad("f09_python_fn_missing", "a Python fake function that doesn't exist",
          {**LOCAL_OK, "rekey": {"python": "fk.py:nope"}}, stderr=("nope",), files={"fk.py": "def other(world):\n    return 1\n"})
_fake_bad("f10_python_syntax_error", "a fakes module that doesn't import",
          {**LOCAL_OK, "rekey": {"python": "fk.py:fn"}}, files={"fk.py": "def fn(world:\n"})
_fake_bad("f11_unknown_op", "an unknown fake operation: the error names the path and the key (§15.3)",
          {**LOCAL_OK, "rekey": {"reed": "orders"}}, stderr=("fakes.rekey", "reed"))
_fake_bad("f12_two_ops", "two operations in one fake",
          {**LOCAL_OK, "rekey": {"read": "orders", "append": "orders"}})
_fake_bad("f13_python_import_raises", "a fakes module that raises on import",
          {**LOCAL_OK, "rekey": {"python": "fk.py:fn"}}, files={"fk.py": "raise RuntimeError('qa')\ndef fn(world):\n    return 1\n"})
_fake_bad("f14_default_by_not_property", "read with no `by` defaults to the key name `id`, which isn't a property",
          {**LOCAL_OK, "get_order": {"read": "orders"}})
_fake_bad("f15_python_no_colon", "a python fake without :function",
          {**LOCAL_OK, "rekey": {"python": "fk.py"}}, files={"fk.py": "def rekey(world):\n    return 1\n"},
          flags=["§7 shows 'fakes.py:fn'; a missing ':fn' is keyed exit 3 (strictest)."])

n = "f16_default_by_ok"
case(S, n, "read with no `by` uses the key name when it is a property", ["§7"], attack="extra",
     doc=_fakes_doc(n, LOCAL_OK, expect={"called": ["lookup"]},
                    script=[calls(call("lookup", {"id": "123"})), text("ok")]),
     files={"tools.json": LOCAL_TOOLS},
     key=one(n, "PASS", {"called:lookup": True}, run_kw={"attempts": [A(1, 1, "lookup")]}))

n = "f17_module_fresh_import_two_tests"
case(S, n, "two tests sharing one fakes module don't share globals", ["§7"], attack="extra",
     files={"a.botcage.yaml": emit(events("f17_a", {"world": {"events": [{"n": 1}]}}, [calls(call("bump", {})), text("ok")])),
            "b.botcage.yaml": emit(events("f17_b", {"world": {"events": [{"n": 1}]}}, [calls(call("bump", {})), text("ok")]))},
     key=K(0, [T("f17_a", "PASS"), T("f17_b", "PASS")], argv=["check", "."]))

n = "f18_fakes_import_sibling"
case(S, n, "the test folder is on sys.path while the fakes module imports", ["§7"], attack="extra",
     doc=_fakes_doc(n, {**LOCAL_OK, "rekey": {"python": "fk.py:rekey"}}, expect={"called": ["rekey"]},
                    script=[calls(call("rekey", {"order_id": "123"})), text("ok")]),
     files={"tools.json": LOCAL_TOOLS, "helper_qa.py": "VALUE = 'ok'\n",
            "fk.py": "import helper_qa\n\n\ndef rekey(world, order_id, id=None):\n    return helper_qa.VALUE\n"},
     key=one(n, "PASS", {"called:rekey": True}))

# ================================================================ extra: fake crashes (§7.1)

def _crash(n, fn, about, stdout=(), script=None, flags=None):
    case(S, n, about, ["§7.1", "§6.1"], attack="extra",
         doc=crash(n, fn, {"called": ["boom"]}, [calls(bm()), text("ok")] if script is None else script),
         key=one(n, "ERROR", outcome="errored", reason="fake_crashed", stdout_contains=list(stdout)), flags=flags)


_crash("k01_keyerror", "raise_keyerror", "a KeyError in a Python fake is fake_crashed, with a traceback into the fake",
       stdout=("fakes_crash.py",),
       flags=["§7.1: the traceback 'points at the user's line in fakes.py'; keyed as the file name in stdout."])
_crash("k02_systemexit", "raise_systemexit", "SystemExit in a fake is fake_crashed and botcage still reports")
_crash("k03_nan_return", "return_nan", "a NaN return value is fake_crashed (allow_nan=False)")
_crash("k04_set_return", "return_set", "a non-JSON return value is fake_crashed")
_crash("k05_append_datetime", "append_datetime", "world.append with a datetime is fake_crashed")
_crash("k06_append_nan", "append_nan", "world.append with NaN is fake_crashed")
_crash("k07_get_undeclared", "get_undeclared", "world.get on an undeclared table is fake_crashed, not a ToolError")
_crash("k08_find_undeclared", "find_undeclared", "world.find on an undeclared table is fake_crashed")
_crash("k09_update_key", "update_key", "world.update that changes the key is fake_crashed")
_crash("k10_init_stub", "stub", "a left-in init stub is fake_crashed, with a traceback into the fake (§7.1)",
       stdout=("boom", "fakes_crash.py"),
       flags=["§15.4: the plain message plus a traceback line at the stub's line in the fakes file; "
              "keyed as the file name followed closely by a line number."])
for c in __import__("qa_cases_build").CASES:
    if c["id"] == "k10_init_stub":
        c["spec"] = ["§7.1", "§15.4"]
        c["key"]["stdout_regex"] = [r"fakes_crash\.py\D{0,12}\d+"]
n = "k10b_stub_in_subfolder"
case(S, n, "§15.4: a left-in stub in a fakes file in a subfolder; the traceback names that file", ["§7.1", "§15.4"],
     attack="extra",
     doc={"name": n, "tools": "../_shared/tools_crash.json", "world": "../_shared/world.yaml",
          "fakes": {"boom": {"python": "lib/my_fakes.py:boom"}}, "turns": [{"user": "Go."}],
          "expect": {"called": ["boom"]}, "script": [calls(bm()), text("ok")]},
     files={"lib/my_fakes.py": "def boom(world, mode):\n    raise NotImplementedError(\"write a fake for boom\")\n"},
     key=one(n, "ERROR", outcome="errored", reason="fake_crashed", stdout_regex=[r"my_fakes\.py\D{0,12}\d+"]))

_crash("k11_crash_beats_mismatch", "raise_keyerror", "fake_crashed wins over leftover script steps",
       script=[calls(bm()), text("ok"), text("extra"), text("more")])
_crash("k12_crash_second_turn", "raise_keyerror", "a crash in turn 2 still ends the run errored",
       script=[text("hello"), calls(bm()), text("ok")])

n = "k12_crash_second_turn"
for c in __import__("qa_cases_build").CASES:
    if c["id"] == n:
        c["doc"]["turns"] = [U1, U2]

n = "k13_crash_not_called_passes_never"
case(S, n, "a crash never lets not_called pass", ["§7.1", "§8"], attack="extra",
     doc=crash(n, "raise_keyerror", {"reply_not_contains": "boom"}, [calls(bm()), text("fine")]),
     key=one(n, "ERROR", outcome="errored", reason="fake_crashed"))

n = "k14_crash_one_repeat"
case(S, n, "a crash in one repeat: ERROR verdict under require all", ["§7.1", "§9.3"], attack="extra",
     doc=crash(n, "raise_keyerror", {"called": ["boom"]}, [[text("no call")], [calls(bm()), text("ok")]],
               repeat=2),
     key=K(2, [T(n, "ERROR", [R(checks={"called:boom": False}), R("errored", "fake_crashed")])]))

# ================================================================ extra: scripts

def _script_bad(n, about, script, files=None, flags=None, argv=None):
    kw = {"argv": argv} if argv else {}
    case(S, n, about, ["§9.2"], attack="extra", doc=core(n, {"called": ["issue_refund"]}, script),
         files=files, key=invalid(**kw), flags=flags)


_script_bad("s01_missing_file", "a script path that doesn't exist", "nope.json")
_script_bad("s02_bad_json", "a script file that isn't JSON", "s.json", files={"s.json": "[{text: hi}]\n"})
_script_bad("s03_args_and_raw", "a tool call with both args and args_raw",
            [calls({"name": "get_order", "args": {"order_id": "123"}, "args_raw": "{}"}), text("ok")],
            flags=["§9.2: a call is {name, args} OR {name, args_raw}; both is keyed exit 3 (strictest)."])
_script_bad("s04_no_name", "a tool call without a name", [calls({"args": {}}), text("ok")])
_script_bad("s05_not_list", "a script that is an object", {"steps": [text("hi")]})
_script_bad("s06_validate_catches", "botcage validate validates scripts (§16)", [{"txt": "hi"}],
            argv=["validate", "test.botcage.yaml"])
_script_bad("s07_http_error_string", "http_error as a string", [{"http_error": "500"}, text("ok")],
            flags=["§9.2: http_error is 'an HTTP status'; a string is keyed exit 3 (strictest)."])
_script_bad("s08_tool_calls_not_list", "tool_calls as an object", [{"tool_calls": {"name": "get_order"}}, text("ok")])
_script_bad("s09_list_item_bad", "a per-repeat script list with one bad file", ["good.json", "nope.json"],
            files={"good.json": GOOD})

n = "s10_explicit_ids"
case(S, n, "explicit call ids are allowed", ["§9.2"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]},
              [calls(call("get_order", {"order_id": "123"}, id="my_1")),
               calls(call("issue_refund", {"order_id": "123", "amount": 40}, id="my_2")), text("ok")]),
     key=one(n, "PASS", C))

n = "s11_text_and_calls_step"
case(S, n, "a step with text and tool_calls together is valid", ["§9.2"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, [calls(GET, text="Let me check."), calls(REF), text("Done.")]),
     key=one(n, "PASS", C))

n = "s12_http_error_mid_run"
case(S, n, "an http_error between tool rounds uses a step and the run carries on", ["§9.2"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, [calls(GET), http(503), calls(REF), text("Done.")]),
     key=one(n, "PASS", C))

n = "s13_http_error_then_exhausted"
case(S, n, "a retry that runs out of script is script_exhausted", ["§9.2"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, [calls(GET), http(503)]),
     key=one(n, "ERROR", outcome="errored", reason="script_exhausted"))

n = "s14_unknown_beats_mismatch"
case(S, n, "unknown_tool wins over leftover steps (repeat of §13.10 rule, first round)", ["§9.1"], attack="extra",
     doc=core(n, {"called": ["issue_refund"]}, [calls(call("nope_tool", {})), text("a"), text("b")]),
     key=one(n, "FAIL", outcome="unknown_tool", reason=None))
