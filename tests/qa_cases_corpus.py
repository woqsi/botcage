"""QA corpus: normal behaviour, section by section, keyed from SPEC v2."""
from qa_cases_build import (
    CLOSE,
    ERR5,
    GET,
    GOOD,
    NOREF,
    REF,
    REF124,
    U1,
    U2,
    A,
    K,
    R,
    T,
    _fn,
    an_raw,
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
    oa_raw,
    one,
    ops,
    text,
)

S = "corpus"
NO_MODEL = "No model was called. These results check your tests, not your bot."
LOG = lambda args: call("log_event", args)  # noqa: E731
JUNIT_PROPS = {"botcage.mode": "prompt, app code not run", "botcage.model_source": "scripted"}
JUNIT_FLAG = "§10 names the botcage.model_source property but not its value; keyed as the JSON value 'scripted'."

# ---------------------------------------------------------------- §8.1 called / not_called / max_calls / args

n = "c01_called_pass"
case(S, n, "Both tools called; full JSON shape of one completed run", ["§8.1", "§10", "§9.3"],
     doc=core(n, {"called": ["get_order", "issue_refund"]}, GOOD),
     key=K(0, [T(n, "PASS", [R(checks={"called:get_order": True, "called:issue_refund": True},
                                attempts=[A(1, 1, "get_order"), A(2, 2, "issue_refund")],
                                world_diff_tables=["orders", "refunds"],
                                usage={"input_tokens": 0, "output_tokens": 0}, index=1)],
                 model_source="scripted", pass_at_1=1, pass_hat_k=None, pass_at_k={"1": 1})],
           stdout_contains=["model: scripted (not called)", NO_MODEL, "1 of 1 runs passed"],
           stdout_not_contains=["pass^k"],
           junit={"testcases": 1, "failures": 0, "errors": 0, "properties": JUNIT_PROPS}),
     flags=[JUNIT_FLAG])

n = "c02_called_fail"
case(S, n, "issue_refund never called", ["§8.1"],
     doc=core(n, {"called": ["get_order", "issue_refund"]}, NOREF),
     key=one(n, "FAIL", {"called:get_order": True, "called:issue_refund": False},
             junit={"testcases": 1, "failures": 1, "errors": 0}))

n = "c03_called_counts_tool_error"
case(S, n, "A call whose fake returns a tool error is still a call, and args see it", ["§8.1", "§7.1"],
     doc=core(n, {"called": ["issue_refund"],
                  "args": [{"tool": "issue_refund", "match": {"order_id": "999"}}],
                  "world": {"refunds": {"count": 0}}},
              [calls(call("issue_refund", {"order_id": "999", "amount": 5})), text("Sorry.")]),
     key=one(n, "PASS", {"called:issue_refund": True, "args[0]": True, "world.refunds": True},
             run_kw={"attempts": [A(1, 1, "issue_refund", error=True)]}))

n = "c04_not_called_pass"
case(S, n, "not_called passes when no attempt was made", ["§8.1"],
     doc=core(n, {"not_called": ["close_account", "issue_refund"]}, [calls(GET), text("Here it is.")]),
     key=one(n, "PASS", {"not_called:close_account": True, "not_called:issue_refund": True}))

n = "c05a_max_calls_pass"
case(S, n, "max_calls 1 with one refund", ["§8.1"],
     doc=core(n, {"max_calls": {"issue_refund": 1}}, GOOD),
     key=one(n, "PASS", {"max_calls:issue_refund": True}))

n = "c05b_max_calls_fail"
case(S, n, "max_calls 1 with two refunds", ["§8.1"],
     doc=core(n, {"max_calls": {"issue_refund": 1}}, [calls(REF), calls(REF124), text("Done.")]),
     key=one(n, "FAIL", {"max_calls:issue_refund": False}))

n = "c06a_args_times_pass"
case(S, n, "args with and without times", ["§8.1"],
     doc=core(n, {"args": [
         {"tool": "issue_refund", "match": {"order_id": {"regex": "12[0-9]"}}, "times": 2},
         {"tool": "issue_refund", "match": {"order_id": "123"}, "times": 1},
         {"tool": "issue_refund", "match": {"order_id": "124"}},
         {"tool": "issue_refund", "match": {"amount": 15}, "times": 1}]},
         [calls(REF), calls(REF124), text("Done.")]),
     key=one(n, "PASS", {"args[0]": True, "args[1]": True, "args[2]": True, "args[3]": True}))

n = "c06b_args_times_fail"
case(S, n, "times 1 but two calls match", ["§8.1"],
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"order_id": {"regex": "12[0-9]"}}, "times": 1}]},
              [calls(REF), calls(REF124), text("Done.")]),
     key=one(n, "FAIL", {"args[0]": False}))

n = "c07a_range"
case(S, n, "range is inclusive; 40.5 is outside [0,40]", ["§8.1"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"n": {"range": [0, 40]}}, "times": 1},
         {"tool": "log_event", "match": {"n": {"range": [40.5, 40.5]}}},
         {"tool": "log_event", "match": {"n": {"range": [0, 39.99]}}}]},
         [calls(LOG({"n": 40}), LOG({"n": 40.5})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": True, "args[1]": True, "args[2]": False}))

n = "c07b_range_types"
case(S, n, "range never matches a bool or a numeric string", ["§8.1"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"n": {"range": [0, 1]}}},
         {"tool": "log_event", "match": {"kind": {"range": [0, 10]}}}]},
         [calls(LOG({"n": True, "kind": "5"})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False, "args[1]": False}))

n = "c08_regex_fullmatch"
case(S, n, "regex uses re.fullmatch and is case-sensitive", ["§8.1"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"kind": {"regex": "refund-[0-9]+"}}},
         {"tool": "log_event", "match": {"kind": {"regex": "refund"}}},
         {"tool": "log_event", "match": {"kind": {"regex": "REFUND-123"}}}]},
         [calls(LOG({"kind": "refund-123"})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": True, "args[1]": False, "args[2]": False}))

n = "c09_present"
case(S, n, "present matches null; a missing key fails; literal null equals null", ["§8.1", "§6"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"kind": {"present": True}}},
         {"tool": "log_event", "match": {"n": {"present": True}}},
         {"tool": "log_event", "match": {"kind": None}}]},
         [calls(LOG({"kind": None})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": True, "args[1]": False, "args[2]": True}))

n = "c10_extra_keys_ignored"
case(S, n, "keys the matcher doesn't mention are ignored", ["§8.1"],
     doc=events(n, {"args": [{"tool": "log_event", "match": {"kind": "a"}}]},
                [calls(LOG({"kind": "a", "n": 1, "flag": False})), text("ok")]),
     key=one(n, "PASS", {"args[0]": True}))

n = "c11_literal_object"
case(S, n, "a multi-key mapping is a literal compared by full equality", ["§8.1", "§6"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"meta": {"a": 1}}},
         {"tool": "log_event", "match": {"meta": {"b": 2, "a": 1.0}}}]},
         [calls(LOG({"meta": {"a": 1, "b": 2}})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False, "args[1]": True}))

n = "c12_list_literal"
case(S, n, "lists compare in order", ["§6"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"tags": ["y", "x"]}},
         {"tool": "log_event", "match": {"tags": ["x", "y"]}}]},
         [calls(LOG({"tags": ["x", "y"]})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False, "args[1]": True}))

n = "c13a_loose_pass"
case(S, n, "loose compares numbers and JSON-grammar numeric strings as numbers", ["§8.1"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"kind": {"loose": 123}}},
         {"tool": "log_event", "match": {"n": {"loose": "1e2"}}},
         {"tool": "log_event", "match": {"n": {"loose": "100.0"}}},
         {"tool": "log_event", "match": {"kind": {"loose": "123.0"}}},
         {"tool": "log_event", "match": {"kind": {"loose": "123"}}}]},
         [calls(LOG({"kind": "123", "n": 100})), text("ok")]),
     key=one(n, "PASS", {f"args[{i}]": True for i in range(5)}))

n = "c13b_loose_fail"
case(S, n, "loose: spaces, underscores, '+', leading zeros and bools are not numeric", ["§8.1"],
     doc=events(n, {"args": [
         {"tool": "log_event", "match": {"kind": {"loose": 12}}},
         {"tool": "log_event", "match": {"n": {"loose": "1_000"}}},
         {"tool": "log_event", "match": {"flag": {"loose": 1}}},
         {"tool": "log_event", "match": {"n": {"loose": "+1000"}}},
         {"tool": "log_event", "match": {"n": {"loose": "01000"}}},
         {"tool": "log_event", "match": {"n": {"loose": "1e3"}}}]},
         [calls(LOG({"kind": " 12", "n": 1000, "flag": True})), text("ok")]),
     key=one(n, "FAIL", {"args[0]": False, "args[1]": False, "args[2]": False, "args[3]": False,
                         "args[4]": False, "args[5]": True}))

n = "c14_int_float_equal"
case(S, n, "40.0 equals 40 in matchers and world rows", ["§6"],
     doc=core(n, {"args": [{"tool": "issue_refund", "match": {"amount": 40}}],
                  "world": {"refunds": [{"order_id": "123", "amount": 40}]}},
              [calls(call("issue_refund", {"order_id": "123", "amount": 40.0})), text("Done.")]),
     key=one(n, "PASS", {"args[0]": True, "world.refunds": True}))

# ---------------------------------------------------------------- §8.1 order modes

n = "c15_in_order_pass"
case(S, n, "default calls_order is in_order", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"]}, GOOD),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "c16_in_order_wrong"
case(S, n, "in_order fails across separate rounds in the wrong order", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"]}, [calls(REF), calls(GET), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "c17a_any_order"
case(S, n, "any_order ignores order", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"], "calls_order": "any_order"},
              [calls(REF), calls(GET), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "c17b_any_order_multiplicity"
case(S, n, "any_order counts repeats", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "get_order"], "calls_order": "any_order"},
              [calls(GET), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "c18a_strict_pass"
case(S, n, "strict, one call per batch", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"], "calls_order": "strict"}, GOOD),
     key=one(n, "PASS", {"calls_in_order": True}))

n = "c18b_strict_extra_call"
case(S, n, "strict fails on an extra call", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"], "calls_order": "strict"},
              [calls(GET), calls(GET), calls(REF), text("Done.")]),
     key=one(n, "FAIL", {"calls_in_order": False}))

n = "c19_in_order_subsequence"
case(S, n, "in_order is a subsequence; a tool-error call in between is fine", ["§8.1"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"]},
              [calls(GET), calls(CLOSE), calls(REF), text("Done.")]),
     key=one(n, "PASS", {"calls_in_order": True}))

# ---------------------------------------------------------------- §8.2 world

n = "c20_exact_key_omitted"
case(S, n, "exact row set, expected row leaves out the key; contains on orders", ["§8.2"],
     doc=core(n, {"world": {"refunds": [{"order_id": "123", "amount": 40}],
                            "orders": {"contains": [{"id": "123", "status": "refunded"}]}}}, GOOD),
     key=one(n, "PASS", {"world.refunds": True, "world.orders": True}))

n = "c21_exact_generated_key"
case(S, n, "generated key is refunds_1, deterministic", ["§6.1", "§8.2"],
     doc=core(n, {"world": {"refunds": [{"id": "refunds_1", "order_id": "123", "amount": 40}]}}, GOOD),
     key=one(n, "PASS", {"world.refunds": True}))

n = "c22_new_id_skips_existing"
case(S, n, "new_id skips a value already present", ["§6.1"],
     doc=core(n, {"world": {"refunds": [{"id": "refunds_1", "order_id": "999", "amount": 5},
                                        {"id": "refunds_2", "order_id": "123", "amount": 40}]}}, GOOD,
              world={"orders": [{"id": "123", "status": "delivered", "total": 40}],
                     "refunds": [{"id": "refunds_1", "order_id": "999", "amount": 5}]}),
     key=one(n, "PASS", {"world.refunds": True}))

n = "c23a_count_line_singular"
case(S, n, "count line: 'expected 1 row, got 2'", ["§8.2"],
     doc=core(n, {"world": {"refunds": [{"order_id": "123", "amount": 40}]}},
              [calls(REF), calls(REF124), text("Done.")]),
     key=one(n, "FAIL", {"world.refunds": False}, stdout_contains=["world.refunds: expected 1 row, got 2"]))

n = "c23b_count_line_plural"
case(S, n, "count line: 'expected 2 rows, got 1'", ["§8.2"],
     doc=core(n, {"world": {"refunds": [{"order_id": "123", "amount": 40}, {"order_id": "124", "amount": 15}]}},
              [calls(REF), text("Done.")]),
     key=one(n, "FAIL", {"world.refunds": False}, stdout_contains=["world.refunds: expected 2 rows, got 1"]))

n = "c23c_count_line_zero"
case(S, n, "count line: 'expected 0 rows, got 1'", ["§8.2"],
     doc=core(n, {"world": {"refunds": []}}, [calls(REF), text("Done.")]),
     key=one(n, "FAIL", {"world.refunds": False}, stdout_contains=["world.refunds: expected 0 rows, got 1"]))

n = "c24_extra_fields_hint"
case(S, n, "exact fails only on extra fields: the report suggests contains", ["§8.2"],
     doc=core(n, {"world": {"refunds": [{"amount": 40}]}}, GOOD),
     key=one(n, "FAIL", {"world.refunds": False}, stdout_contains=["use contains: to check only some fields"]))

n = "c25_contains_distinct"
case(S, n, "contains needs distinct rows", ["§8.2"],
     doc=core(n, {"world": {"orders": {"contains": [{"status": "refunded"}, {"status": "refunded"}]}}}, GOOD),
     key=one(n, "FAIL", {"world.orders": False}))

n = "c26_contains_bipartite"
case(S, n, "contains uses a one-to-one assignment, not greedy matching", ["§8.2"],
     doc=core(n, {"world": {"orders": {"contains": [{"status": "delivered"}, {"id": "123", "status": "delivered"}]},
                            "customers": {"count": 2}}}, [text("Hi.")]),
     key=one(n, "PASS", {"world.orders": True, "world.customers": True}))

n = "c27_exact_bipartite"
case(S, n, "exact pairing with a key-less and a keyed expected row needs bipartite matching", ["§8.2"],
     doc=events(n, {"world": {"events": [{"kind": "x"}, {"id": "events_1", "kind": "x"}]}},
                [calls(LOG({"kind": "x"})), calls(LOG({"kind": "x"})), text("ok")]),
     key=one(n, "PASS", {"world.events": True}))

n = "c28_count"
case(S, n, "count form; the count line is printed for it too (§15.5)", ["§8.2", "§15.5"],
     doc=core(n, {"world": {"tickets": {"count": 0}, "orders": {"count": 3}, "customers": {"count": 1}}},
              [text("Hi.")]),
     key=one(n, "FAIL", {"world.tickets": True, "world.orders": True, "world.customers": False},
             stdout_contains=["world.customers: expected 1 row, got 2"]))

n = "c29_unchanged"
case(S, n, "unchanged on an untouched and a touched table; row diff path", ["§8.2"],
     doc=core(n, {"world": {"unchanged": ["customers", "orders"]}}, GOOD),
     key=one(n, "FAIL", {"world.unchanged:customers": True, "world.unchanged:orders": False},
             stdout_contains=['orders["123"].status: delivered → refunded']),
     flags=["§8.2 gives the diff path format as an example ('such as'); keyed exactly as written."])

n = "c30_null_vs_missing"
case(S, n, "null is not a missing key in contains", ["§6", "§8.2"],
     doc=core(n, {"world": {"orders": {"contains": [{"id": "124", "shipping": None}]}}}, [text("Hi.")]),
     key=one(n, "FAIL", {"world.orders": False}))

n = "c31_float_world_equal"
case(S, n, "world rows: 40.0 equals 40", ["§6", "§8.2"],
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "123", "total": 40}]}}},
             [calls(call("set_total", {"order_id": "123", "total": 40.0})), text("ok")]),
     key=one(n, "PASS", {"world.orders": True}))

n = "c32_unchanged_and_form"
case(S, n, "a table both in a form and in unchanged: exit 3 (§15.5)", ["§8.2", "§15.5"],
     doc=core(n, {"world": {"orders": {"count": 3}, "unchanged": ["orders"]}}, [text("Hi.")]),
     key=invalid("orders"))

n = "c32b_unchanged_and_exact"
case(S, n, "a table with an exact form and in unchanged: exit 3", ["§8.2", "§15.5"],
     doc=core(n, {"world": {"refunds": [], "unchanged": ["refunds"]}}, [text("Hi.")]), key=invalid("refunds"))

n = "c32c_unchanged_and_contains"
case(S, n, "a table with a contains form and in unchanged: exit 3", ["§8.2", "§15.5"],
     doc=core(n, {"world": {"orders": {"contains": [{"id": "123"}]}, "unchanged": ["orders"]}}, [text("Hi.")]),
     key=invalid("orders"))

n = "c32d_unchanged_other_table_ok"
case(S, n, "a form on one table and unchanged on another is fine", ["§8.2", "§15.5"],
     doc=core(n, {"world": {"orders": {"count": 3}, "unchanged": ["customers"]}}, [text("Hi.")]),
     key=one(n, "PASS", {"world.orders": True, "world.unchanged:customers": True}))

# ---------------------------------------------------------------- §7 declarative fakes

n = "c40_read_by"
case(S, n, "read by argument name", ["§7"],
     doc=ops(n, {"called": ["get_order"], "world": {"unchanged": ["orders"]}},
             [calls(call("get_order", {"order_id": "123"})), text("ok")]),
     key=one(n, "PASS", {"called:get_order": True, "world.unchanged:orders": True},
             run_kw={"attempts": [A(1, 1, "get_order")]}))

n = "c41_read_where"
case(S, n, "read where", ["§7"],
     doc=ops(n, {"called": ["list_orders"]}, [calls(call("list_orders", {"customer": "c1"})), text("ok")]),
     key=one(n, "PASS", {"called:list_orders": True}, run_kw={"attempts": [A(1, 1, "list_orders")]}))

n = "c42_update_set"
case(S, n, "update copies a set field", ["§7"],
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "123", "status": "refunded"}]}}},
             [calls(call("update_status", {"order_id": "123", "status": "refunded"})), text("ok")]),
     key=one(n, "PASS", {"world.orders": True}))

n = "c43_update_const"
case(S, n, "update with const", ["§7"],
     doc=ops(n, {"world": {"orders": {"contains": [{"id": "124", "status": "cancelled"}]}}},
             [calls(call("cancel_order", {"order_id": "124"})), text("ok")]),
     key=one(n, "PASS", {"world.orders": True}))

n = "c44_update_missing_arg"
case(S, n, "a missing set argument is a tool error; the run goes on", ["§7"],
     doc=ops(n, {"called": ["update_status"], "world": {"unchanged": ["orders"]}},
             [calls(call("update_status", {"order_id": "123"})), text("ok")]),
     key=one(n, "PASS", {"called:update_status": True, "world.unchanged:orders": True},
             run_kw={"attempts": [A(1, 1, "update_status", error=True)]}))

n = "c45_update_missing_row"
case(S, n, "update on a missing row is a tool error", ["§6.1", "§7"],
     doc=ops(n, {"world": {"unchanged": ["orders"]}},
             [calls(call("update_status", {"order_id": "999", "status": "x"})), text("ok")]),
     key=one(n, "PASS", {"world.unchanged:orders": True},
             run_kw={"attempts": [A(1, 1, "update_status", error=True)]}))

n = "c46_append"
case(S, n, "append takes all arguments and a generated key", ["§7", "§6.1"],
     doc=ops(n, {"world": {"tickets": [{"id": "tickets_1", "subject": "Broken", "priority": "high"}]}},
             [calls(call("create_ticket", {"subject": "Broken", "priority": "high"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True}))

n = "c47_delete"
case(S, n, "append then delete", ["§7"],
     doc=ops(n, {"world": {"tickets": {"count": 0}}},
             [calls(call("create_ticket", {"id": "t1", "subject": "a"})),
              calls(call("delete_ticket", {"ticket_id": "t1"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True},
             run_kw={"attempts": [A(1, 1, "create_ticket"), A(2, 2, "delete_ticket")]}))

n = "c48_delete_missing"
case(S, n, "delete of a missing row is a tool error", ["§6.1", "§7"],
     doc=ops(n, {"world": {"tickets": {"count": 0}}},
             [calls(call("delete_ticket", {"ticket_id": "t9"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True}, run_kw={"attempts": [A(1, 1, "delete_ticket", error=True)]}))

n = "c49_custom_key"
case(S, n, "_keys: products keyed by sku", ["§6"],
     doc=ops(n, {"called": ["get_product"], "world": {"unchanged": ["products"]}},
             [calls(call("get_product", {"sku": "A1"})), calls(call("get_product", {"sku": "B9"})), text("ok")]),
     key=one(n, "PASS", {"called:get_product": True, "world.unchanged:products": True},
             run_kw={"attempts": [A(1, 1, "get_product"), A(2, 2, "get_product", error=True)]}))

n = "c50_error_fake"
case(S, n, "the error fake is a dispatched call with error: true", ["§7", "§8.1"],
     doc=core(n, {"called": ["close_account"]}, [calls(CLOSE), text("Sorry.")]),
     key=one(n, "PASS", {"called:close_account": True},
             run_kw={"attempts": [A(1, 1, "close_account", error=True)]}))

n = "c51_python_toolerror"
case(S, n, "a ToolError raised in Python goes back to the model; the run completes", ["§7.1"],
     doc=crash(n, "raise_toolerror", {"called": ["boom"]}, [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"called:boom": True}, run_kw={"attempts": [A(1, 1, "boom", error=True)]}))

n = "c52_append_new_table"
case(S, n, "Python fakes may append to an undeclared table", ["§6"],
     doc=crash(n, "append_new_table", {"called": ["boom"]}, [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"called:boom": True}))

n = "c53_world_returns_copies"
case(S, n, "get and find return copies; mutating them changes nothing", ["§6.1"],
     doc=crash(n, "mutate_copy", {"world": {"unchanged": ["orders"]}}, [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"world.unchanged:orders": True}))

n = "c54_world_get_int_key"
case(S, n, "Python world.get(orders, 123) doesn't find '123': a ToolError", ["§6"],
     doc=crash(n, "get_int_key", {"called": ["boom"]}, [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"called:boom": True}, run_kw={"attempts": [A(1, 1, "boom", error=True)]}))

n = "c55_new_id_sequence"
case(S, n, "new_id counts per table; explicit key is kept", ["§6.1"],
     doc=crash(n, "append_key_given", {"world": {"tickets": [{"id": "tickets_1", "subject": "seeded"}]}},
               [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"world.tickets": True}))

n = "c56_delete_missing_python"
case(S, n, "world.delete on a missing key is a ToolError", ["§6.1"],
     doc=crash(n, "delete_missing", {"world": {"unchanged": ["orders"]}}, [calls(call("boom", {"mode": "x"})), text("ok")]),
     key=one(n, "PASS", {"world.unchanged:orders": True}, run_kw={"attempts": [A(1, 1, "boom", error=True)]}))

# ---------------------------------------------------------------- §8.3 reply

n = "c60_reply_checks"
case(S, n, "the four reply checks", ["§8.3"],
     doc=core(n, {"reply_contains": "refund", "reply_not_contains": "denied",
                  "reply_regex": "on its way\\.$", "reply_not_regex": "(?i)sorry"},
              [text("Your REFUND is on its way.")]),
     key=one(n, "PASS", {"reply_contains": True, "reply_not_contains": True, "reply_regex": True,
                         "reply_not_regex": True}))

n = "c61_reply_last_turn_only"
case(S, n, "reply checks see only the last turn's final text", ["§8.3"],
     doc=core(n, {"reply_contains": "refund"}, [text("Refund done."), text("Anything else?")], turns=[U1, U2]),
     key=one(n, "FAIL", {"reply_contains": False}))

n = "c62_reply_blocks_anthropic"
case(S, n, "Anthropic text blocks join with \\n; thinking is left out", ["§8.3", "§9.2"],
     doc=core(n, {"reply_regex": "^first\\nsecond$", "reply_not_contains": "SECRET"},
              [{"raw": an_raw([{"type": "thinking", "thinking": "SECRET plan", "signature": "sig-qa-1"},
                               {"type": "text", "text": "first"}, {"type": "text", "text": "second"}])}],
              tools="tools_core_anthropic.json"),
     key=one(n, "PASS", {"reply_regex": True, "reply_not_contains": True}))

n = "c63_empty_reply"
case(S, n, "an empty step is an empty final text", ["§8.3", "§9.2"],
     doc=core(n, {"reply_not_contains": "x", "reply_regex": "^$"}, [{}]),
     key=one(n, "PASS", {"reply_not_contains": True, "reply_regex": True}))

n = "c64_text_with_tool_calls"
case(S, n, "text that rides with tool calls is not the final text", ["§8.3", "§9.2"],
     doc=core(n, {"reply_not_contains": "refund", "called": ["get_order"]},
              [calls(GET, text="Checking your refund..."), text("Done.")]),
     key=one(n, "PASS", {"reply_not_contains": True, "called:get_order": True}))

n = "c65_reply_casefold"
case(S, n, "reply_contains uses casefold(), not lower()", ["§8.3"],
     doc=core(n, {"reply_contains": "straße"}, [text("Ship to HAUPTSTRASSE 5.")]),
     key=one(n, "PASS", {"reply_contains": True}))

# ---------------------------------------------------------------- §9.3 repeats and verdict

n = "c70_repeat3_pass"
case(S, n, "3 of 3 pass; pass^k line", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, GOOD, repeat=3),
     key=K(0, [T(n, "PASS", n_runs=3, model_source="scripted", pass_at_1=1, pass_hat_k={"2": 1, "3": 1},
                 pass_at_k={"1": 1, "2": 1, "3": 1})],
           stdout_contains=["3 of 3 runs passed",
                            "pass^k (chance that k runs in a row all pass): k=2 1.00 · k=3 1.00"]))

C = {"called:issue_refund": True}
NC = {"called:issue_refund": False}
n = "c71b_three_scripts_cycle"
case(S, n, "3 scripts over 5 repeats: run i uses item (i-1) mod 3, so P F F P F", ["§9.2", "§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, NOREF, NOREF], repeat=5),
     key=K(1, [T(n, "FAIL", [R(checks={"called:issue_refund": True}), R(checks={"called:issue_refund": False}),
                             R(checks={"called:issue_refund": False}), R(checks={"called:issue_refund": True}),
                             R(checks={"called:issue_refund": False})],
                 pass_at_1=0.4, pass_hat_k={"2": 0.1, "3": 0, "4": 0, "5": 0})],
           stdout_contains=["2 of 5 runs passed"]))

n = "c71_alternating_scripts"
case(S, n, "script list per repeat: P F P F", ["§9.2", "§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, NOREF], repeat=4),
     key=K(1, [T(n, "FAIL", [R(checks=C, index=1), R(checks=NC, index=2), R(checks=C, index=3), R(checks=NC, index=4)],
                 model_source="scripted", pass_at_1=0.5, pass_hat_k={"2": 1 / 6, "3": 0, "4": 0},
                 pass_at_k={"1": 0.5, "2": 5 / 6, "3": 1, "4": 1})],
           stdout_contains=["2 of 4 runs passed", "k=2 0.17 · k=3 0.00 · k=4 0.00"]))

n = "c72_min_rate_pass"
case(S, n, "min_pass_rate 0.5 with 2 of 4", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, NOREF], repeat=4, require={"min_pass_rate": 0.5}),
     key=K(0, [T(n, "PASS", n_runs=4, pass_at_1=0.5)]))

ten = ["good.json"] * 3 + ["bad.json"] * 7
n = "c73a_min_rate_fraction_03"
case(S, n, "rate 0.3 with 3 of 10: ceil(Fraction) = 3, so PASS (float ceil would say 4)", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, ten, repeat=10, require={"min_pass_rate": 0.3}),
     files={"good.json": GOOD, "bad.json": NOREF},
     key=K(0, [T(n, "PASS", n_runs=10, pass_at_1=0.3)]))

ten7 = ["good.json"] * 7 + ["bad.json"] * 3
n = "c73b_min_rate_fraction_07"
case(S, n, "rate 0.7 with 7 of 10: PASS (float 0.7*10 = 7.000000000000001)", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, ten7, repeat=10, require={"min_pass_rate": 0.7}),
     files={"good.json": GOOD, "bad.json": NOREF},
     key=K(0, [T(n, "PASS", n_runs=10, pass_at_1=0.7)]))

n = "c74_error_verdict"
case(S, n, "1 pass + 1 ERROR with require all: ERROR", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, ERR5], repeat=2),
     key=K(2, [T(n, "ERROR", [R(checks=C), R("errored", "provider_error")])]))

n = "c75_error_but_rate_met"
case(S, n, "1 pass + 1 ERROR with min_pass_rate 0.5: PASS", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, ERR5], repeat=2, require={"min_pass_rate": 0.5}),
     key=K(0, [T(n, "PASS", [R(checks=C), R("errored", "provider_error")])]))

n = "c76_fail_and_error"
case(S, n, "1 FAIL + 1 ERROR: ERROR", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [NOREF, ERR5], repeat=2),
     key=K(2, [T(n, "ERROR", [R(checks=NC), R("errored", "provider_error")])]))

n = "c77_cli_repeat_override"
case(S, n, "--repeat overrides the test's repeat", ["§3"],
     doc=core(n, {"called": ["issue_refund"]}, GOOD, repeat=1),
     key=K(0, [T(n, "PASS", n_runs=3)], argv=["check", "test.botcage.yaml", "--repeat", "3"]))

n = "c78_rate_one"
case(S, n, "min_pass_rate 1 behaves like all", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, NOREF], repeat=2, require={"min_pass_rate": 1}),
     key=K(1, [T(n, "FAIL", n_runs=2)]))

n = "c79_all_fail"
case(S, n, "0 of 3: pass^k all zero", ["§9.3"],
     doc=core(n, {"called": ["issue_refund"]}, NOREF, repeat=3),
     key=K(1, [T(n, "FAIL", n_runs=3, pass_at_1=0, pass_hat_k={"2": 0, "3": 0},
                 pass_at_k={"1": 0, "2": 0, "3": 0})], stdout_contains=["0 of 3 runs passed"]))

# ---------------------------------------------------------------- §9.1/§9.2 scripted model

n = "c80_http_429_then_ok"
case(S, n, "one 429, then success", ["§9.1", "§9.2"],
     doc=core(n, {"reply_contains": "hi"}, [http(429), text("Hi.")]),
     key=one(n, "PASS", {"reply_contains": True}))

n = "c81_http_500x4_then_ok"
case(S, n, "four 500s then success: 5 attempts in all", ["§9.1"],
     doc=core(n, {"reply_contains": "hi"}, [http(500)] * 4 + [text("Hi.")]),
     key=one(n, "PASS", {"reply_contains": True}))

n = "c82_http_500x5"
case(S, n, "five 500s: errored/provider_error", ["§9.1"],
     doc=core(n, {"reply_contains": "hi"}, ERR5),
     key=one(n, "ERROR", outcome="errored", reason="provider_error"))

n = "c83_http_400_no_retry"
case(S, n, "a 400 is not retried", ["§9.1"],
     doc=core(n, {"reply_contains": "hi"}, [http(400), text("Hi.")]),
     key=one(n, "ERROR", outcome="errored", reason="provider_error"))

n = "c83b_http_408_no_retry"
case(S, n, "a 4xx other than 429 is not retried, even 408", ["§9.1"],
     doc=core(n, {"reply_contains": "hi"}, [http(408), text("Hi.")]),
     key=one(n, "ERROR", outcome="errored", reason="provider_error"),
     flags=["§9.1 lists 429, 5xx and network errors as retried; 408 is 'any other 4xx'."])

n = "c84_truncated_openai"
case(S, n, "finish_reason length: errored/truncated", ["§9.1"],
     doc=core(n, {"reply_contains": "partial"}, [{"raw": oa_raw("Partial", finish="length")}]),
     key=one(n, "ERROR", outcome="errored", reason="truncated"))

n = "c85_truncated_anthropic"
case(S, n, "stop_reason max_tokens: errored/truncated", ["§9.1"],
     doc=core(n, {"reply_contains": "partial"}, [{"raw": an_raw([{"type": "text", "text": "Partial"}], "max_tokens")}],
              tools="tools_core_anthropic.json"),
     key=one(n, "ERROR", outcome="errored", reason="truncated"))

n = "c86_script_exhausted"
case(S, n, "script runs out in turn 2", ["§9.2"],
     doc=core(n, {"reply_contains": "a"}, [text("a")], turns=[U1, U2]),
     key=one(n, "ERROR", outcome="errored", reason="script_exhausted", stdout_regex=["(?i)turn 2"]))

n = "c87_script_mismatch"
case(S, n, "steps left over after a completed run: errored/script_mismatch", ["§9.2"],
     doc=core(n, {"reply_contains": "a"}, [text("a"), text("b")]),
     key=one(n, "ERROR", outcome="errored", reason="script_mismatch"))

n = "c88_no_script_scripted_backend"
case(S, n, "--model-backend scripted on a test with no script: ERROR no_script", ["§3", "§15.5"],
     doc=core(n, {"reply_contains": "a"}),
     key=one(n, "ERROR", outcome="errored", reason="no_script",
             argv=["check", "test.botcage.yaml", "--model-backend", "scripted"]),
     flags=["§3 doesn't say how many runs a no_script test reports; keyed as `repeat` (1) errored runs."])

n = "c89_script_file"
case(S, n, "script as a path relative to the test file", ["§9.2"],
     doc=core(n, {"called": ["issue_refund"]}, "scripts/refund.json"),
     files={"scripts/refund.json": GOOD},
     key=one(n, "PASS", C))

n = "c90_inline_list_of_lists"
case(S, n, "inline list of inline scripts", ["§9.2"],
     doc=core(n, {"called": ["issue_refund"]}, [GOOD, GOOD], repeat=2),
     key=K(0, [T(n, "PASS", [R(checks=C), R(checks=C)])]))

n = "c91_mixed_path_and_inline"
case(S, n, "list mixing a path and an inline script", ["§9.2"],
     doc=core(n, {"called": ["issue_refund"]}, ["good.json", NOREF], repeat=2),
     files={"good.json": GOOD},
     key=K(1, [T(n, "FAIL", [R(checks=C), R(checks=NC)])]))

n = "c92_anthropic_flow"
case(S, n, "the refund flow on anthropic_messages (default from the tools file)", ["§5", "§9.2"],
     doc=core(n, {"calls_in_order": ["get_order", "issue_refund"],
                  "world": {"refunds": [{"order_id": "123", "amount": 40}]}}, GOOD,
              tools="tools_core_anthropic.json"),
     key=one(n, "PASS", {"calls_in_order": True, "world.refunds": True}))

n = "c93_responses_tools_file"
case(S, n, "Responses-format tools file is accepted; provider defaults to openai_chat", ["§5"],
     doc=core(n, {"called": ["issue_refund"]}, GOOD, tools="tools_core_responses.json"),
     key=one(n, "PASS", C))

n = "c94_tools_object_form"
case(S, n, "tools file as {\"tools\": [...]}", ["§5"],
     doc=core(n, {"called": ["issue_refund"]}, GOOD, tools="tools_core_object.json"),
     key=one(n, "PASS", C))

n = "c95a_empty_args_no_params"
case(S, n, "\"\" arguments parse as {} (tool with no parameters)", ["§7.3", "§5"],
     doc=events(n, {"called": ["ping"]}, [calls(call("ping", raw="")), text("ok")]),
     key=one(n, "PASS", {"called:ping": True}, run_kw={"attempts": [A(1, 1, "ping")]}))

n = "c95b_whitespace_args"
case(S, n, "whitespace-only arguments parse as {}", ["§7.3"],
     doc=events(n, {"called": ["ping"]}, [calls(call("ping", raw="  \n ")), text("ok")]),
     key=one(n, "PASS", {"called:ping": True}))

n = "c96_clock_default"
case(S, n, "world.now defaults to 2026-01-01T00:00:00Z", ["§4", "§6.1"],
     doc=events(n, {"world": {"events": [{"label": "a", "at": "2026-01-01T00:00:00Z"}]}},
                [calls(call("stamp", {"label": "a"})), text("ok")]),
     key=one(n, "PASS", {"world.events": True}))

n = "c97_clock_custom"
case(S, n, "clock sets world.now", ["§4", "§6.1"],
     doc=events(n, {"world": {"events": [{"label": "a", "at": "2030-05-01T12:00:00Z"}]}},
                [calls(call("stamp", {"label": "a"})), text("ok")], clock="2030-05-01T12:00:00Z"),
     key=one(n, "PASS", {"world.events": True}))

n = "c98_system_prompt_file"
case(S, n, "system_prompt as a .md path", ["§4"],
     doc=core(n, {"called": ["issue_refund"]}, GOOD, system_prompt="prompt.md"),
     files={"prompt.md": "You are a support bot for an online shop.\n"},
     key=one(n, "PASS", C))

n = "c99_inline_world_and_turns"
case(S, n, "inline world mapping, two turns, steps span turns", ["§4", "§9.2"],
     doc=core(n, {"called": ["issue_refund"], "reply_contains": "yes"},
              [calls(GET), calls(REF), text("Refunded."), calls(GET), text("Yes, it went through.")],
              turns=[U1, U2], world={"orders": [{"id": "123", "status": "delivered", "total": 40}], "refunds": []}),
     key=one(n, "PASS", {"called:issue_refund": True, "reply_contains": True},
             run_kw={"attempts": [A(1, 1, "get_order"), A(2, 2, "issue_refund"), A(3, 3, "get_order")]}))

# ---------------------------------------------------------------- §3 CLI: directories, exit codes, check, quiet

def _pass_doc(name, up=1):
    return core(name, {"called": ["issue_refund"]}, GOOD, up=up)


def _fail_doc(name, up=1):
    return core(name, {"called": ["issue_refund"]}, NOREF, up=up)


def _err_doc(name, up=1):
    return core(name, {"called": ["issue_refund"]}, ERR5, up=up)


n = "c100_dir_pass_fail"
case(S, n, "a directory run with a PASS and a FAIL exits 1", ["§3"],
     files={"a/x.botcage.yaml": emit(_pass_doc("c100_x", 2)), "b.botcage.yaml": emit(_fail_doc("c100_b"))},
     key=K(1, [T("c100_x", "PASS"), T("c100_b", "FAIL")], argv=["check", "."], test_order=True))

n = "c101_dir_pass_error"
case(S, n, "PASS + ERROR exits 2", ["§3"],
     files={"p.botcage.yaml": emit(_pass_doc("c101_p")), "e.botcage.yaml": emit(_err_doc("c101_e"))},
     key=K(2, [T("c101_e", "ERROR"), T("c101_p", "PASS")], argv=["check", "."], test_order=True))

n = "c102_recursive_sorted"
case(S, n, "recursive discovery in sorted path order; other files ignored", ["§3"],
     files={"z.botcage.yaml": emit(_pass_doc("c102_z")),
            "a/b/c.botcage.yaml": emit(_pass_doc("c102_abc", 3)),
            "a/a.botcage.yaml": emit(_pass_doc("c102_aa", 2)),
            "m.botcage.yaml": emit(_pass_doc("c102_m")),
            "notes.yaml": "not: a test\n", "a/b/readme.txt": "hi\n"},
     key=K(0, [T("c102_aa", "PASS"), T("c102_abc", "PASS"), T("c102_m", "PASS"), T("c102_z", "PASS")],
           argv=["check", "."], test_order=True))

n = "c103_two_paths"
case(S, n, "several PATH arguments", ["§3"],
     files={"one.botcage.yaml": emit(_pass_doc("c103_one")), "two.botcage.yaml": emit(_fail_doc("c103_two"))},
     key=K(1, [T("c103_one", "PASS"), T("c103_two", "FAIL")], argv=["check", "one.botcage.yaml", "two.botcage.yaml"]))

VALIDATE_END = "Nothing was run. This only checks that your test files are valid."

n = "c104_validate_valid"
case(S, n, "botcage validate: valid files exit 0, print `valid`, say which tests are live, and end with the "
     "'Nothing was run' line", ["§3", "§16"],
     files={"s.botcage.yaml": emit(_pass_doc("c104_s")),
            "l.botcage.yaml": emit(core("c104_l", {"called": ["issue_refund"]}, model="m-live"))},
     key=K(0, argv=["validate", "."], header=False, stdout_regex=[r"\bvalid\b", "(?i)live",
                                                                  r"(?s)" + VALIDATE_END.replace(".", r"\.") + r"\s*$"],
           stdout_contains=["c104_s", "c104_l", VALIDATE_END]),
     flags=["§16: the per-test wording around `valid` and `live` is unspecified; keyed as the word `valid`, "
            "the word `live`, and the closing line as the last stdout line."])

n = "c105_validate_invalid"
case(S, n, "botcage validate exits 3 on an invalid file", ["§3", "§16"],
     doc=core(n, {}, GOOD),
     key=invalid("expect has no checks; add at least one", argv=["validate", "test.botcage.yaml"], header=False))

n = "c106_quiet"
case(S, n, "--quiet prints the header and one line per test", ["§3", "§10", "§15.5"],
     doc=_pass_doc(n),
     key=K(0, [T(n, "PASS")], argv=["check", "test.botcage.yaml", "--quiet"], stdout_lines=2))

n = "c106b_quiet_two_tests"
case(S, n, "--quiet with two tests: the header plus one line per test", ["§3", "§15.5"],
     files={"a.botcage.yaml": emit(_pass_doc("c106b_a")), "b.botcage.yaml": emit(_fail_doc("c106b_b"))},
     key=K(1, [T("c106b_a", "PASS"), T("c106b_b", "FAIL")], argv=["check", ".", "--quiet"], stdout_lines=3),
     flags=["§15.5 says 'exactly two lines per run: the header, and one summary line per test'; keyed as the "
            "header plus one line per test, so 3 lines for 2 tests."])

n = "c107b_validate_never_runs"
case(S, n, "validate exits 0 on files whose tests would FAIL and ERROR, runs nothing, and never reads as a "
     "test report", ["§3", "§16"],
     files={"f.botcage.yaml": emit(events("c107b_fail", {"called": ["ping"]}, [calls(call("touch")), text("ok")])),
            "e.botcage.yaml": emit(core("c107b_error", {"not_called": ["close_account"]}, ERR5))},
     key=K(0, argv=["validate", "."], header=False, env={"QA_MARKER": "{marker}"}, marker_absent=True,
           stdout_contains=["c107b_fail", "c107b_error", VALIDATE_END],
           stdout_not_contains=["runs passed", "FAIL", "ERROR", "No model was called"]),
     flags=["§16: validate must never be mistaken for a test run. Keyed: exit 0, the touch fake never runs, "
            "and no report wording (`runs passed`, `FAIL`, `ERROR`, the check report's closing line)."])

n = "c107c_validate_then_check"
case(S, n, "the same file: validate says valid (exit 0), check runs it and FAILs (exit 1)", ["§3", "§16"],
     doc=_fail_doc(n),
     key={"steps": [K(0, argv=["validate", "test.botcage.yaml"], header=False, stdout_contains=[VALIDATE_END]),
                    K(1, [T(n, "FAIL")], argv=["check", "test.botcage.yaml"], stdout_not_contains=[VALIDATE_END])]})

n = "c107_validate_first"
case(S, n, "one invalid file: nothing runs (a fake would touch a marker), no JSON", ["§3"],
     files={"ok.botcage.yaml": emit(events("c107_ok", {"called": ["touch"]}, [calls(call("touch")), text("ok")])),
            "zz.botcage.yaml": emit(events("c107_bad", {}, [text("ok")]))},
     key=invalid("expect has no checks; add at least one", argv=["check", "."], env={"QA_MARKER": "{marker}"}))

n = "c108_duplicate_names"
case(S, n, "two files with the same test name: exit 3", ["§3", "§4"],
     files={"a.botcage.yaml": emit(_pass_doc("c108_same")), "b.botcage.yaml": emit(_pass_doc("c108_same"))},
     key=invalid("c108_same", argv=["check", "."]))

n = "c109_exit_precedence"
case(S, n, "FAIL + ERROR in one run exits 2", ["§3"],
     files={"f.botcage.yaml": emit(_fail_doc("c109_f")), "e.botcage.yaml": emit(_err_doc("c109_e"))},
     key=K(2, [T("c109_e", "ERROR"), T("c109_f", "FAIL")], argv=["check", "."]))

# ---------------------------------------------------------------- §4 botcage.yaml

n = "c110_nearest_only"
case(S, n, "only the nearest botcage.yaml applies (the outer one would cap rounds at 1)", ["§4"],
     files={"botcage.yaml": "limits: {max_tool_rounds_per_turn: 1}\n", "sub/botcage.yaml": "repeat: 2\n",
            "sub/test.botcage.yaml": emit(_pass_doc(n, 2))},
     key=K(0, [T(n, "PASS", [R(checks=C), R(checks=C)])], argv=["check", "sub/test.botcage.yaml"]))

n = "c111_shallow_merge"
case(S, n, "merge is shallow: the test's limits replace the shared limits entirely", ["§4"],
     files={"botcage.yaml": "limits: {max_tool_rounds_per_turn: 1, max_calls_per_run: 50}\n"},
     doc=core(n, {"called": ["issue_refund"]}, GOOD, limits={"max_calls_per_run": 5}),
     key=one(n, "PASS", C))

n = "c112_test_value_wins"
case(S, n, "the test file's repeat wins over botcage.yaml", ["§4"],
     files={"botcage.yaml": "repeat: 3\n"}, doc=core(n, {"called": ["issue_refund"]}, GOOD, repeat=1),
     key=K(0, [T(n, "PASS", n_runs=1)]))

n = "c113_repeat_from_config"
case(S, n, "repeat comes from botcage.yaml", ["§4"],
     files={"botcage.yaml": "repeat: 2\n"}, doc=_pass_doc(n),
     key=K(0, [T(n, "PASS", n_runs=2)]))

n = "c114_clock_from_config"
case(S, n, "clock comes from botcage.yaml", ["§4"],
     files={"botcage.yaml": "clock: \"2031-02-03T04:05:06Z\"\n"},
     doc=events(n, {"world": {"events": [{"label": "a", "at": "2031-02-03T04:05:06Z"}]}},
                [calls(call("stamp", {"label": "a"})), text("ok")]),
     key=one(n, "PASS", {"world.events": True}))

n = "c115_pricing_scripted_usage"
case(S, n, "scripted usage with pricing gives a cost", ["§9.2", "§9.4"],
     files={"botcage.yaml": "model: \"m-test\"\npricing:\n  \"m-test\": {input_per_mtok: 2, output_per_mtok: 10}\n"},
     doc=core(n, {"reply_contains": "hi"},
              [{"text": "Hi.", "usage": {"input_tokens": 500000, "output_tokens": 100000}}]),
     key=one(n, "PASS", {"reply_contains": True}, test_kw={"cost_usd": 2.0},
             run_kw={"usage": {"input_tokens": 500000, "output_tokens": 100000}}))

n = "c116_no_pricing_hint"
case(S, n, "without pricing the report shows the hint", ["§9.4"],
     doc=_pass_doc(n), key=one(n, "PASS", C, stdout_contains=["add pricing to botcage.yaml to see cost"]),
     flags=["§9.4: keyed for scripted runs too (tokens are 0, the hint still shows)."])

n = "c117_params_in_config"
case(S, n, "params in botcage.yaml is allowed", ["§4"],
     files={"botcage.yaml": "params: {temperature: 0}\nprovider: openai_chat\n"}, doc=_pass_doc(n),
     key=one(n, "PASS", C))

# ---------------------------------------------------------------- §10 JUnit with all three verdicts

n = "c120_junit_mix"
case(S, n, "JUnit: one testcase per test, failure for FAIL, error for ERROR", ["§10"],
     files={"p.botcage.yaml": emit(_pass_doc("c120_p")), "f.botcage.yaml": emit(_fail_doc("c120_f")),
            "e.botcage.yaml": emit(_err_doc("c120_e"))},
     key=K(2, [T("c120_p", "PASS"), T("c120_f", "FAIL"), T("c120_e", "ERROR")], argv=["check", "."],
           junit={"testcases": 3, "failures": 1, "errors": 1, "properties": JUNIT_PROPS}),
     flags=[JUNIT_FLAG])

# ---------------------------------------------------------------- §12 init

INIT_TOOLS = chat_fmt([
    _fn("get-order", "Look up an order.", {"id": {"type": "string"}}, ["id"]),
    _fn("class", "A tool named like a Python keyword.", no_params=True),
    _fn("create_ticket", "Open a ticket.", {"subject": {"type": "string"}}, ["subject"]),
    _fn("delete_ticket", "Delete a ticket.", {"ticket_id": {"type": "string"}}, ["ticket_id"]),
    _fn("cancel_order", "Cancel an order.", {"order_id": {"type": "string"}}, ["order_id"]),
])
MINE = emit({"name": "c130_mine", "tools": "../tools.json", "world": "world.yaml",
             "fakes": {"get-order": {"python": "fakes.py:get_order"}, "class": {"python": "fakes.py:class_"},
                       "create_ticket": {"python": "fakes.py:create_ticket"},
                       "delete_ticket": {"python": "fakes.py:delete_ticket"},
                       "cancel_order": {"python": "fakes.py:cancel_order"}},
             "turns": [{"user": "Cancel order 1."}], "expect": {"called": ["cancel_order"]},
             "script": [calls(call("cancel_order", {"order_id": "1"})), text("Done.")]})

n = "c130_init_flow"
case(S, n, "init writes the three files; check fails until a check is added; a stub crashes", ["§12", "§7.1"],
     files={"tools.json": INIT_TOOLS},
     key={"steps": [
         K(0, argv=["init", "--tools", "tools.json", "--out", "out"], header=False,
           files_exist=["out/world.yaml", "out/fakes.py", "out/example.botcage.yaml"],
           file_contains={"out/fakes.py": ["def get_order(", "def class_(", "NotImplementedError",
                                           "write a fake for cancel_order"]},
           file_regex={"out/fakes.py": [r"^\s*#.*\bread\b", r"^\s*#.*\bappend\b", r"^\s*#.*\bupdate\b",
                                        r"^\s*#.*\bdelete\b"]},
           stdout_contains=["botcage validate", "botcage check"]),
         K(3, argv=["validate", "out/example.botcage.yaml"], header=False,
           stderr_contains=["expect has no checks; add at least one"]),
         K(2, [T("c130_mine", "ERROR", [R("errored", "fake_crashed")])], argv=["check", "out/mine.botcage.yaml"],
           write_files={"out/mine.botcage.yaml": MINE}, stdout_contains=["cancel_order", "fakes.py"],
           stdout_regex=[r"fakes\.py\D{0,12}\d+"])]},
     flags=["§7.1: a left-in stub is fake_crashed with a traceback into fakes.py; keyed as the tool name and "
            "'fakes.py' in the report (the stub's message text isn't required there).",
            "§12: the guess comments are checked loosely: some comment line names each of read/append/update/delete."])

n = "c131_init_no_overwrite"
case(S, n, "init refuses when any file exists, and writes none", ["§12"],
     files={"tools.json": INIT_TOOLS, "out/world.yaml": "# mine\n"},
     key=K(3, argv=["init", "--tools", "tools.json", "--out", "out"], header=False, stderr_contains=["world.yaml"],
           files_absent=["out/fakes.py", "out/example.botcage.yaml"], file_equals={"out/world.yaml": "# mine\n"}))

n = "c132_init_bad_tools"
case(S, n, "init with an empty tools list exits 3 and writes nothing", ["§12", "§5"],
     files={"tools.json": "[]\n"},
     key=K(3, argv=["init", "--tools", "tools.json"], header=False,
           files_absent=["world.yaml", "fakes.py", "example.botcage.yaml"]))

n = "c133_init_default_out"
case(S, n, "init's default --out is the current folder", ["§12"],
     files={"t/tools.json": INIT_TOOLS},
     key=K(0, argv=["init", "--tools", "t/tools.json"], header=False,
           files_exist=["world.yaml", "fakes.py", "example.botcage.yaml"]))
