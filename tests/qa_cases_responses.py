"""QA keyed cases for botcage 0.3's `openai_responses` provider, from 0.3 SPEC v2 alone.

Scripted runs only. Raw Responses bodies drive the status, parsing and usage rules (§3);
`qa_responses.oracle_parse` is QA's independent reading of those rules, and the self-check
checks every raw case's key against it. Pass-back, transcripts and the wire format are
checked on the local stub in `test_contract_responses.py`.
"""
from __future__ import annotations

from qa_cases_build import (
    CORE_TOOLS,
    GET,
    GOOD,
    REF,
    K,
    call,
    calls,
    case,
    chat_fmt,
    core,
    invalid,
    one,
    responses_fmt,
    text,
)
from qa_responses import RESERVED, body, fc, msg, raw, rs, usage

C, A = "corpus", "attack"
VALIDATE_END = "Nothing was run. This only checks that your test files are valid."
RESP = {"provider": "openai_responses"}


def rdoc(name, expect, script, **extra):
    return core(name, expect, script, **{**RESP, **extra})


def done(t="Done."):
    return raw(body([msg(t)]))


GOOD_RUN = {"attempt_names": ["get_order", "issue_refund"], "dispatched": ["get_order", "issue_refund"]}
REF_OK = {"called:issue_refund": True}

# ================================================================ corpus: normal behaviour

n = "r01_good_flow"
case(C, n, "openai_responses runs the scripted double-step refund and passes", ["0.3 §1", "§6"],
     doc=rdoc(n, {"called": ["issue_refund"]}, GOOD), key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))

n = "r02_reasoning_steps"
case(C, n, "a `reasoning` step key on openai_responses renders a reasoning item and the run passes", ["§6"],
     doc=rdoc(n, {"called": ["issue_refund"]},
              [{"reasoning": "look it up", "tool_calls": [GET]}, {"reasoning": "refund it", "tool_calls": [REF]},
               {"reasoning": "wrap up", "text": "Refunded."}]),
     key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))

n = "r03_text_and_calls"
case(C, n, "a step with text and calls: the calls run, the text stays in the history", ["§6", "0.1 §9.2"],
     doc=rdoc(n, {"called": ["issue_refund"], "reply_contains": "refunded"},
              [calls(GET, text="Checking."), calls(REF), text("Refunded.")]),
     key=one(n, "PASS", {"called:issue_refund": True, "reply_contains": True}, run_kw=GOOD_RUN))

n = "r04_explicit_call_id"
case(C, n, "a step's explicit call id sets call_id; the run passes", ["§6"],
     doc=rdoc(n, {"called": ["issue_refund"]},
              [calls(call("get_order", {"order_id": "123"}, id="qa-call-a")),
               calls(call("issue_refund", {"order_id": "123", "amount": 40}, id="qa-call-b")), text("Refunded.")]),
     key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))

n = "r05_raw_parallel_batch"
case(C, n, "two function_call items in one reply are one batch, in order; id differs from call_id", ["§3", "§9.2"],
     attack="0.3-2",
     doc=rdoc(n, {"called": ["get_order"], "not_called": ["issue_refund"]},
              [raw(body([rs(1), fc("call_qa_x", "get_order", {"order_id": "123"}, item_id="fc_qa_1"),
                         fc("call_qa_y", "get_order", {"order_id": "124"}, item_id="fc_qa_2")])),
               done("Both orders found.")]),
     key=one(n, "PASS", {"called:get_order": True, "not_called:issue_refund": True},
             run_kw={"attempts": [{"name": "get_order", "batch": 1, "dispatched": True, "malformed": False},
                                  {"name": "get_order", "batch": 1, "dispatched": True, "malformed": False}]}))

n = "r06_refusal_is_text"
case(C, n, "a refusal part is the reply text (attack 7)", ["§3", "§9.7"], attack="0.3-7",
     doc=rdoc(n, {"reply_contains": "can't help", "not_called": ["issue_refund"]},
              [raw(body([msg(("refusal", "I can't help with refunds."))]))]),
     key=one(n, "PASS", {"reply_contains": True, "not_called:issue_refund": True}))

n = "r07_text_parts_joined"
case(C, n, "every output_text and refusal part across all message items, in order, joined with \\n", ["§3"],
     attack="0.3-7",
     doc=rdoc(n, {"reply_regex": r"\Aone\ntwo\nthree\Z"},
              [raw(body([msg("one", "two", mid="msg_qa_a"), rs(1), msg(("refusal", "three"), mid="msg_qa_b")]))]),
     key=one(n, "PASS", {"reply_regex": True}))

n = "r08_completed_reasoning_only"
case(C, n, "a completed reply holding only reasoning is an empty final text, and the run completes", ["§3", "0.1 §8.3"],
     doc=rdoc(n, {"not_called": ["close_account"], "reply_regex": r"\A\Z"}, [raw(body([rs(1)]))]),
     key=one(n, "PASS", {"not_called:close_account": True, "reply_regex": True}),
     flags=["§3 says only `completed` continues; a completed reply with no calls and no text is read as 0.1 "
            "§8.3's empty final text (\"\")."])

PRICED = 'pricing:\n  "m-test": {input_per_mtok: 2, output_per_mtok: 10}\n'
n = "r09_usage_no_double_count"
case(C, n, "usage: input 1000 (cached 400), output 200 (reasoning 150) gives 1000 in, 200 out, 150 reasoning, "
     "and cost from the totals only (attack 10)", ["§3", "§9.10"], attack="0.3-10",
     doc=rdoc(n, {"not_called": ["close_account"]}, [raw(body([msg("Done.")], use=usage(1000, 200, 400, 150)))],
              model="m-test"),
     files={"botcage.yaml": PRICED},
     key=one(n, "PASS", {"not_called:close_account": True},
             test_kw={"cost_usd": 1000 * 2 / 1e6 + 200 * 10 / 1e6},
             run_kw={"usage": {"input_tokens": 1000, "output_tokens": 200, "reasoning_tokens": 150}},
             stdout_regex=[r"\b1000 in, 200 out \(150 reasoning\)"]),  # §10.2: plain digits
     flags=["JSON run usage is keyed as exactly input_tokens, output_tokens and reasoning_tokens."])

NOTE = ("note: {n}: tools are in Responses format but run on openai_chat; "
        "set provider: openai_responses to use the Responses API.")
n = "r10_validate_note_responses_tools_on_chat"
case(C, n, "validate notes a Responses-format tools file running on the default openai_chat (attack 12)",
     ["§4", "§9.12"], attack="0.3-12",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, tools="tools_core_responses.json"),
     key=K(0, argv=["validate", "test.botcage.yaml"], header=False,
           stdout_contains=[NOTE.format(n=n), VALIDATE_END]))

n = "r10b_no_note_when_opted_in"
case(C, n, "no validate note when the test opts in to openai_responses", ["§4"], attack="0.3-12",
     doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, tools="tools_core_responses.json"),
     key=K(0, argv=["validate", "test.botcage.yaml"], header=False,
           stdout_contains=[f"valid  {n}  scripted, via openai_responses", VALIDATE_END],  # §10.3
           stdout_not_contains=["note:", "Responses format"]))

n = "r10c_no_note_for_chat_tools"
case(C, n, "no validate note for a Chat-format tools file on openai_chat (0.1 output unchanged)", ["§4", "§9.18"],
     attack="0.3-12",
     doc=core(n, {"called": ["issue_refund"]}, GOOD),
     key=K(0, argv=["validate", "test.botcage.yaml"], header=False, stdout_contains=[VALIDATE_END],
           stdout_not_contains=["note:"]))

n = "r10d_check_still_chat"
case(C, n, "a Responses-format tools file with no provider still runs, on openai_chat (default unchanged)",
     ["§4", "§9.12"], attack="0.3-12",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, tools="tools_core_responses.json"),
     key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))

n = "r11_validate_names_provider"
case(C, n, "validate names the provider for a live openai_responses test", ["§4"], attack="0.3-12",
     doc=core(n, {"called": ["issue_refund"]}, model="m-live", **RESP),
     key=K(0, argv=["validate", "test.botcage.yaml"], header=False,
           stdout_contains=[f"valid  {n}  live, m-live via openai_responses (needs OPENAI_API_KEY)", VALIDATE_END]))

n = "r12_init_writes_provider"
case(C, n, "init writes provider: openai_responses for a Responses-format tools file", ["§4"], attack="0.3-12",
     files={"tools.json": responses_fmt(CORE_TOOLS)},
     key=K(0, argv=["init", "--tools", "tools.json", "--out", "out"], header=False,
           files_exist=["out/world.yaml", "out/fakes.py", "out/example.botcage.yaml"],
           file_regex={"out/example.botcage.yaml": [r"^provider:\s*[\"']?openai_responses[\"']?\s*$"]}))

n = "r12b_init_provider_flag"
case(C, n, "init accepts --provider openai_responses and writes it", ["§4"], attack="0.3-12",
     files={"tools.json": chat_fmt(CORE_TOOLS)},
     key=K(0, argv=["init", "--tools", "tools.json", "--provider", "openai_responses", "--out", "out"], header=False,
           files_exist=["out/example.botcage.yaml"],
           file_regex={"out/example.botcage.yaml": [r"^provider:\s*[\"']?openai_responses[\"']?\s*$"]}))

n = "r13_store_allowed_on_chat"
case(C, n, "params.store is allowed on openai_chat (attack 8)", ["§2", "§9.8"], attack="0.3-8",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, params={"store": True}), key=one(n, "PASS", REF_OK))

for p, v in (("conversation", "conv_qa"), ("include", ["x"]), ("instructions", "x"), ("background", True),
             ("previous_response_id", "resp_qa"), ("prompt", {"id": "pmpt_qa"})):
    n = f"r13_{p}_allowed_on_chat"
    case(C, n, f"params.{p} is not reserved on openai_chat (§2 table: unchanged from 0.1)", ["§2"], attack="0.3-8",
         doc=core(n, {"called": ["issue_refund"]}, GOOD, params={p: v}), key=one(n, "PASS", REF_OK))

n = "r14_truncation_allowed"
case(C, n, "params.truncation and context_management are allowed on openai_responses", ["§2"], attack="0.3-8",
     doc=rdoc(n, {"called": ["issue_refund"]}, GOOD,
              params={"truncation": "auto", "context_management": [{"type": "compaction", "compact_threshold": 1000}]}),
     key=one(n, "PASS", REF_OK))

n = "r15_model_params_allowed"
case(C, n, "model_params for the test's model merges in and the scripted run passes", ["§5"], attack="0.3-13",
     doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, model="m-test"),
     files={"botcage.yaml": "model_params:\n  m-test: {reasoning: {effort: low}}\n"},
     key=one(n, "PASS", REF_OK))

n = "r16_reasoning_without_encrypted_content"
case(C, n, "a reasoning item with no encrypted_content is accepted and the run passes (attack 15)", ["§3", "§9.15"],
     attack="0.3-15",
     doc=rdoc(n, {"called": ["issue_refund"]},
              [raw(body([rs(1, enc=False), fc("call_1", "get_order", {"order_id": "123"})])),
               raw(body([rs(2, enc=False), fc("call_2", "issue_refund", {"order_id": "123", "amount": 40})])),
               done("Refunded.")]),
     key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))

# ================================================================ attacks: malformed arguments (attack 3)

for n, args_raw, why in (("ra03a_malformed_bad_json", '{"order_id": "123",', "not valid JSON"),
                         ("ra03b_malformed_nan", '{"order_id": NaN}', "NaN is not RFC 8259 JSON"),
                         ("ra03c_malformed_not_object", '["123"]', "not an object"),
                         ("ra03d_malformed_empty_required", "", "empty parses as {}, then `required` fails")):
    case(A, n, f"malformed arguments ({why}): recorded raw, not dispatched, and the run continues (attack 3)",
         ["§3", "0.1 §7.3", "§9.3"], attack="0.3-3",
         doc=rdoc(n, {"not_called": ["issue_refund"]},  # 0.1 §8.1: not_called counts attempts, malformed ones too
                  [raw(body([fc("call_1", "get_order", args_raw)])), done("Sorry, try again.")]),
         key=one(n, "PASS", {"not_called:issue_refund": True},
                 run_kw={"attempts": [{"name": "get_order", "malformed": True, "dispatched": False,
                                       "args_raw": args_raw}]}))

# ================================================================ attacks: status (attacks 4, 5, 6)

TRUNC_HINT = "max_output_tokens"
n = "ra04a_incomplete_reasoning_only"
case(A, n, "incomplete (max_output_tokens) holding only reasoning is truncated, never completed: its "
     "not_called check would otherwise pass (attack 4)", ["§3", "§9.4"], attack="0.3-4",
     doc=rdoc(n, {"not_called": ["close_account"]},
              [raw(body([rs(1)], status="incomplete", incomplete="max_output_tokens"))]),
     key=one(n, "ERROR", outcome="errored", reason="truncated", output_contains=[TRUNC_HINT]),
     flags=["§3's hint wording is given in quotes; keyed loosely as `max_output_tokens` in the output."])

n = "ra04b_incomplete_partial_text"
case(A, n, "incomplete (max_output_tokens) with partial text is truncated, though reply_contains would pass",
     ["§3", "§9.4"], attack="0.3-4",
     doc=rdoc(n, {"reply_contains": "refund"},
              [raw(body([rs(1), msg("Your refund is")], status="incomplete", incomplete="max_output_tokens"))]),
     key=one(n, "ERROR", outcome="errored", reason="truncated"))

n = "ra05a_incomplete_with_call"
case(A, n, "a valid call inside an incomplete reply is recorded and never dispatched (attack 5)", ["§3", "§9.5"],
     attack="0.3-5",
     doc=rdoc(n, {"not_called": ["close_account"]},
              [raw(body([rs(1), fc("call_1", "issue_refund", {"order_id": "123", "amount": 40})],
                        status="incomplete", incomplete="max_output_tokens"))]),
     key=one(n, "ERROR", outcome="errored", reason="truncated",
             run_kw={"attempts": [{"name": "issue_refund", "dispatched": False}], "dispatched": [],
                     "world_diff_tables": []}))

n = "ra05b_content_filter_with_call"
case(A, n, "a call inside an incomplete (content_filter) reply is recorded, never dispatched; provider_error",
     ["§3", "§9.5", "§9.6"], attack="0.3-5",
     doc=rdoc(n, {"not_called": ["close_account"]},
              [raw(body([fc("call_1", "issue_refund", {"order_id": "123", "amount": 40})],
                        status="incomplete", incomplete="content_filter"))]),
     key=one(n, "ERROR", outcome="errored", reason="provider_error",
             run_kw={"attempts": [{"name": "issue_refund", "dispatched": False}], "dispatched": [],
                     "world_diff_tables": []}))

n = "ra05c_failed_with_call"
case(A, n, "a call inside a failed reply is recorded, never dispatched", ["§3", "§9.5"], attack="0.3-5",
     doc=rdoc(n, {"not_called": ["close_account"]},
              [raw(body([fc("call_1", "issue_refund", {"order_id": "123", "amount": 40})], status="failed",
                        error={"code": "invalid_prompt", "message": "bad prompt"}))]),
     key=one(n, "ERROR", outcome="errored", reason="provider_error",
             run_kw={"attempts": [{"name": "issue_refund", "dispatched": False}], "dispatched": [],
                     "world_diff_tables": []}))

for n, b in (("ra06a_incomplete_content_filter", body([msg("I can")], status="incomplete", incomplete="content_filter")),
             ("ra06b_incomplete_max_messages", body([], status="incomplete", incomplete="max_messages")),
             ("ra06c_incomplete_steered", body([msg("ok")], status="incomplete", incomplete="steered")),
             ("ra06d_incomplete_unknown_reason", body([msg("ok")], status="incomplete", incomplete="qa_new_reason")),
             ("ra06e_incomplete_no_details", body([msg("ok")], status="incomplete")),
             ("ra06f_cancelled", body([msg("ok")], status="cancelled")),
             ("ra06g_queued", body([], status="queued")),
             ("ra06h_in_progress", body([msg("ok")], status="in_progress")),
             ("ra06i_unknown_status", body([msg("ok")], status="qa_unknown_status")),
             ("ra06j_failed_not_retryable", body([], status="failed",
                                                 error={"code": "invalid_prompt", "message": "bad prompt"})),
             ("ra06k_failed_no_error", body([], status="failed"))):
    case(A, n, f"Response status {b['status']!r} ({(b['incomplete_details'] or {}).get('reason')}) is "
         "provider_error, with the next step unused (attack 6)", ["§3", "§9.6"], attack="0.3-6",
         doc=rdoc(n, {"not_called": ["close_account"]}, [raw(b), done("Refunded.")]),
         key=one(n, "ERROR", outcome="errored", reason="provider_error"))

for n, code in (("ra06l_failed_server_error_retried", "server_error"),
                ("ra06m_failed_rate_limit_retried", "rate_limit_exceeded")):
    case(A, n, f"failed with error.code {code} is retried like a 5xx: the next step answers and the run passes",
         ["§3", "0.1 §9.1", "0.1 §9.2"], attack="0.3-6",
         doc=rdoc(n, {"called": ["issue_refund"]},
                  [raw(body([], status="failed", error={"code": code, "message": "try again"}))] + GOOD),
         key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN),
         flags=["0.1 §9.2: a retried response uses up one scripted step per attempt, as http_error does."])

n = "ra06n_failed_retries_run_out"
case(A, n, "failed (server_error) five times: retries run out, provider_error", ["§3", "0.1 §9.1"], attack="0.3-6",
     doc=rdoc(n, {"not_called": ["close_account"]},
              [raw(body([], status="failed", error={"code": "server_error", "message": "boom"}))] * 5),
     key=one(n, "ERROR", outcome="errored", reason="provider_error"))

for n, b, why in (("ra06o_raw_chat_body", {"id": "chatcmpl-qa", "object": "chat.completion", "choices": [
                      {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}]},
                   "a Chat Completions body"),
                  ("ra06p_raw_no_output", {"id": "resp_qa", "object": "response", "status": "completed"},
                   "a Responses body without `output`")):
    case(A, n, f"a raw step holding {why} doesn't parse as a Responses body: provider_error", ["§6"],
         attack="0.3-6", doc=rdoc(n, {"not_called": ["close_account"]}, [raw(b)]),
         key=one(n, "ERROR", outcome="errored", reason="provider_error"))

# ================================================================ attacks: reserved params (attack 8)

TEST_LINE = r"(?<![\w])test\.botcage\.yaml:\d+"  # §10.5: the test file's params, with file and line
_VAL = {"model": "x", "messages": [], "system": "x", "input": [], "instructions": "x", "tools": [], "stream": True,
        "store": True, "include": ["x"], "previous_response_id": "resp_qa", "conversation": "conv_qa",
        "background": True, "prompt": {"id": "pmpt_qa"}}
for p in RESERVED:
    n = f"ra08_reserved_{p}"
    msgs = ["params.store: botcage sends store: false itself, so transcripts stay complete. Remove it."] \
        if p == "store" else [f"params.{p}"]
    case(A, n, f"params.{p} is reserved on openai_responses: exit 3, scripted too (attack 8)", ["§2", "§9.8"],
         attack="0.3-8", doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, params={p: _VAL[p]}),
         key=invalid(*msgs, stderr_regex=[TEST_LINE]),
         flags=["§2: the message is keyed as naming `params.<key>`; for store, the SPEC's example text is keyed "
                "exactly."])

n = "ra08_store_false_reserved"
case(A, n, "params.store: false is still reserved on openai_responses (botcage sends it itself)", ["§2"],
     attack="0.3-8", doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, params={"store": False}),
     key=invalid("params.store", stderr_regex=[TEST_LINE]))

MP = "model_params:\n{}\n"
MP_LINE = r"(?<![\w.])botcage\.yaml:\d+"  # §10.5: botcage.yaml's file and line (not test.botcage.yaml)
MP_FLAG = ("§10.5: keyed as `model_params.` plus the entry's key and the param, and `botcage.yaml:<line>`; how a "
           "quoted provider:id key is written after `model_params.` isn't fixed, so the two are keyed separately.")
for n, yaml_body, what, mkey, pkey in (
        ("ra08_model_params_store", '  m-test: {store: true}', "model_params by model id sets store", "m-test",
         "store"),
        ("ra08_model_params_prefixed_prev_id", '  "openai_responses:m-test": {previous_response_id: resp_qa}',
         "model_params by provider:id sets previous_response_id", "openai_responses:m-test", "previous_response_id")):
    case(A, n, f"{what}: the merged params are checked, exit 3, naming botcage.yaml's model_params entry and line "
         "(§5, §10.5)", ["§5", "§2", "§10.5"], attack="0.3-8",
         doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, model="m-test"),
         files={"botcage.yaml": MP.format(yaml_body)},
         key=invalid("model_params.", mkey, pkey, stderr_regex=[MP_LINE]), flags=[MP_FLAG])

n = "ra08_model_params_other_provider_not_applied"
case(A, n, "model_params keyed openai_chat:<id> doesn't apply to an openai_responses test", ["§5"], attack="0.3-13",
     doc=rdoc(n, {"called": ["issue_refund"]}, GOOD, model="m-test"),
     files={"botcage.yaml": MP.format('  "openai_chat:m-test": {store: true, reasoning_effort: none}')},
     key=one(n, "PASS", REF_OK))

# wrong-API reasoning keys (§2), from params and from model_params
case(A, "ra13_reasoning_effort_on_responses", "reasoning_effort on openai_responses is exit 3, naming "
     "reasoning: {effort: …}", ["§2", "§9.13"], attack="0.3-13",
     doc=rdoc("ra13_reasoning_effort_on_responses", {"called": ["issue_refund"]}, GOOD,
              params={"reasoning_effort": "low"}),
     key=invalid("reasoning_effort", "reasoning", stderr_regex=[TEST_LINE]))
case(A, "ra13_reasoning_on_chat", "reasoning on openai_chat is exit 3, naming reasoning_effort", ["§2", "§9.13"],
     attack="0.3-13",
     doc=core("ra13_reasoning_on_chat", {"called": ["issue_refund"]}, GOOD, params={"reasoning": {"effort": "low"}}),
     key=invalid("reasoning_effort", stderr_regex=[TEST_LINE]))
case(A, "ra13_model_params_wrong_api", "model_params giving reasoning_effort to an openai_responses test is exit 3",
     ["§5", "§2"], attack="0.3-13",
     doc=rdoc("ra13_model_params_wrong_api", {"called": ["issue_refund"]}, GOOD, model="m-test"),
     files={"botcage.yaml": MP.format("  m-test: {reasoning_effort: low}")},
     key=invalid("reasoning_effort", "model_params.m-test", stderr_regex=[MP_LINE]), flags=[MP_FLAG])
case(A, "ra13_model_params_wrong_api_chat", "model_params giving reasoning to an openai_chat test is exit 3",
     ["§5", "§2"], attack="0.3-13",
     doc=core("ra13_model_params_wrong_api_chat", {"called": ["issue_refund"]}, GOOD, model="m-test"),
     files={"botcage.yaml": MP.format("  m-test: {reasoning: {effort: low}}")},
     key=invalid("reasoning_effort", "model_params.m-test", stderr_regex=[MP_LINE]), flags=[MP_FLAG])

# ================================================================ attack 16: the reasoning step key elsewhere

for prov in ("openai_chat", "anthropic_messages"):
    n = f"ra16_reasoning_step_on_{prov}"
    tools = "tools_core.json" if prov == "openai_chat" else "tools_core_anthropic.json"
    case(A, n, f"the `reasoning` step key on {prov} is exit 3 (attack 16)", ["§6", "§9.16"], attack="0.3-16",
         doc=core(n, {"called": ["issue_refund"]},
                  [{"reasoning": "think", "tool_calls": [GET]}, calls(REF), text("Refunded.")],
                  provider=prov, tools=tools),
         key=invalid("reasoning"))

# ================================================================ attack 18: x35 moves (openai_responses is valid)

import qa_cases_build as _B  # noqa: E402

_B.CASES[:] = [c for c in _B.CASES if c["id"] != "x35_provider_responses"]
n = "x35_provider_responses"
case(A, n, "provider openai_responses is valid from 0.3 (0.3 §9 attack 18 moves 0.1's exit-3 key)",
     ["0.3 §1", "0.3 §9.18"], attack="0.3-18",
     doc=core(n, {"called": ["issue_refund"]}, GOOD, provider="openai_responses"),
     key=one(n, "PASS", REF_OK, run_kw=GOOD_RUN))
