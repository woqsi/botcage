# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The openai_responses provider (0.3 SPEC): the scripted model and a local stub server. No real model is called."""

from __future__ import annotations

import json

import pytest
from conftest import CHAT_TOOLS, Project, cli

from botcage.config import LoadError, load_test
from botcage.engine import run_test
from botcage.providers import OpenAIResponses, ParseError

KEY = "sk-test-responses"
RESP = {"provider": "openai_responses", "model": "gpt-6-luna"}


def responses_tools(chat_tools=CHAT_TOOLS) -> list[dict]:
    out = []
    for t in chat_tools:
        fn = t["function"]
        item = {"type": "function", "name": fn["name"], "description": fn.get("description", "")}
        if "parameters" in fn:
            item["parameters"] = fn["parameters"]
        out.append(item)
    return out


def body(*output, status="completed", usage=(10, 2), **extra):
    b = {"id": "resp_1", "object": "response", "status": status, "output": list(output),
         "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}
    b.update(extra)
    return b


def msg(text, **extra):
    m = {"type": "message", "id": "msg_a", "status": "completed", "role": "assistant",
         "content": [{"type": "output_text", "text": text, "annotations": []}]}
    m.update(extra)
    return m


def fcall(call_id, name, arguments, item_id=None, **extra):
    f = {"type": "function_call", "id": item_id or "fc_" + call_id, "call_id": call_id, "name": name,
         "arguments": arguments, "status": "completed"}
    f.update(extra)
    return f


def reasoning(rid="rs_a", enc="gAAAA-opaque==", **extra):
    r = {"type": "reasoning", "id": rid, "summary": [], "encrypted_content": enc}
    r.update(extra)
    return r


REFUND = '{"order_id": "123", "amount": 40}'


@pytest.fixture
def live(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    return Project(tmp_path)


def run1(proj: Project, **over):
    spec = dict(RESP)
    spec.update(over)
    r = run_test(proj.load(**spec), "live")
    return r, r.runs[0]


# ---- request shape -------------------------------------------------------------------------------


def test_request_shape_store_include_instructions(live, stub):
    stub.queue(200, body(msg("Hi.")))
    r, run = run1(live, system_prompt="Be kind.", params={"reasoning": {"effort": "low"}, "max_output_tokens": 500})
    assert run.outcome == "completed" and run.final_text == "Hi."
    req = stub.requests[0]
    assert req["path"] == "/v1/responses" and req["headers"]["authorization"] == f"Bearer {KEY}"
    b = req["body"]
    assert b["model"] == "gpt-6-luna" and b["instructions"] == "Be kind."
    assert b["store"] is False and b["include"] == ["reasoning.encrypted_content"]
    assert b["input"] == [{"role": "user", "content": "Order 123 arrived broken. Refund me."}]
    assert b["reasoning"] == {"effort": "low"} and b["max_output_tokens"] == 500
    assert "messages" not in b and "system" not in b
    # converted from Chat format: flat, and no strict unless the source sets it (SPEC §4)
    assert b["tools"][0] == {"type": "function", "name": "get_order", "description": "Look up an order.",
                             "parameters": CHAT_TOOLS[0]["function"]["parameters"]}
    assert all("strict" not in t for t in b["tools"])
    assert b["tools"][4]["parameters"] == {"type": "object", "properties": {}}


def test_no_system_prompt_no_instructions(live, stub):
    stub.queue(200, body(msg("ok")))
    run1(live)
    assert "instructions" not in stub.requests[0]["body"]


def test_store_and_include_on_every_request_and_retry(live, stub):
    stub.queue(500, {"error": {"message": "boom"}})
    stub.queue(200, body(fcall("call_x", "issue_refund", REFUND)))
    stub.queue(200, body(msg("Refunded.")))
    _, run = run1(live)
    assert run.outcome == "completed" and len(stub.requests) == 3
    for req in stub.requests:
        assert req["body"]["store"] is False and req["body"]["include"] == ["reasoning.encrypted_content"]


def test_strict_kept_from_source(live, stub):
    tools = json.loads(json.dumps(CHAT_TOOLS))
    tools[0]["function"]["strict"] = True
    live.set_tools(tools)
    stub.queue(200, body(msg("ok")))
    run1(live)
    sent = stub.requests[0]["body"]["tools"]
    assert sent[0]["strict"] is True and all("strict" not in t for t in sent[1:])


def test_responses_tools_file_sent_verbatim(live, stub):
    rt = responses_tools()
    rt[0]["strict"] = False
    rt[0]["x_vendor"] = {"keep": [1, 2]}
    live.write("tools.json", json.dumps(rt))
    stub.queue(200, body(msg("ok")))
    run1(live)
    assert stub.requests[0]["body"]["tools"] == rt


def test_anthropic_tools_convert_to_responses(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    p = Project(tmp_path, "anthropic")
    stub.queue(200, body(msg("ok")))
    run_test(p.load(**RESP), "live")
    t = stub.requests[0]["body"]["tools"][1]
    assert t == {"type": "function", "name": "issue_refund", "description": "Refund an order.",
                 "parameters": CHAT_TOOLS[1]["function"]["parameters"]}


# ---- history and parsing -------------------------------------------------------------------------


def test_every_output_item_passed_back_unchanged(live, stub):
    """SPEC §3 / attack 1: every item, any type, unknown fields kept; strings identical; earlier turns too."""
    weird = {"type": "compaction", "id": "cmp_1", "encrypted_content": "zzz", "x": {"nested": [1, {"a": None}]}}
    first = [
        reasoning("rs_1", "enc+/=ÿ \\u00e9 ✓", summary=[{"type": "summary_text", "text": "think"}], extra_field=7),
        msg("Let me check.", phase="commentary"),
        weird,
        fcall("call_A", "issue_refund", '{ "order_id" : "123",\n "amount": 40 }', item_id="fc_zz", custom=True),
    ]
    stub.queue(200, body(*first))
    stub.queue(200, body(msg("Refunded.", phase="final_answer")))
    stub.queue(200, body(msg("Yes, it went through.")))
    r, run = run1(live, turns=[{"user": "Refund 123."}, {"user": "Did it go through?"}])
    assert run.outcome == "completed", run.detail
    second = stub.requests[1]["body"]["input"]
    assert second[0] == {"role": "user", "content": "Refund 123."}
    assert second[1:5] == first
    assert second[1]["encrypted_content"] == "enc+/=ÿ \\u00e9 ✓"
    assert second[4]["arguments"] == '{ "order_id" : "123",\n "amount": 40 }'
    assert set(second[5]) == {"type", "call_id", "output"} and second[5]["type"] == "function_call_output"
    assert second[5]["call_id"] == "call_A" and json.loads(second[5]["output"])["order_id"] == "123"
    third = stub.requests[2]["body"]["input"]
    assert third[1:5] == first and third[6] == msg("Refunded.", phase="final_answer")
    assert third[7] == {"role": "user", "content": "Did it go through?"}


def test_parallel_batch_references_call_id(live, stub):
    stub.queue(200, body(fcall("call_1", "get_order", '{"order_id": "123"}', item_id="fc_aaa"),
                         fcall("call_2", "issue_refund", REFUND, item_id="fc_bbb")))
    stub.queue(200, body(msg("done")))
    _, run = run1(live)
    inp = stub.requests[1]["body"]["input"]
    outs = [x for x in inp if x.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outs] == ["call_1", "call_2"]
    assert all("id" not in o for o in outs)
    assert [a["batch"] for a in run.attempts] == [1, 1] and json.loads(outs[0]["output"])["id"] == "123"


def test_malformed_arguments_follow_01_rules(live, stub):
    stub.queue(200, body(fcall("call_1", "issue_refund", '{"order_id": "123", amount: 40')))
    stub.queue(200, body(msg("sorry")))
    _, run = run1(live)
    a = run.attempts[0]
    assert a["malformed"] and not a["dispatched"] and a["args_raw"] == '{"order_id": "123", amount: 40'
    inp = stub.requests[1]["body"]["input"]
    assert inp[1]["arguments"] == '{"order_id": "123", amount: 40'
    assert json.loads(inp[2]["output"])["error"].startswith("invalid arguments: not valid JSON")


def test_tool_error_is_error_object(live, stub):
    stub.queue(200, body(fcall("call_1", "close_account", '{"customer_id": "c1"}')))
    stub.queue(200, body(msg("can't")))
    run1(live, expect={"called": ["close_account"]})
    assert json.loads(stub.requests[1]["body"]["input"][2]["output"]) == {"error": "not allowed in tests"}


def test_text_joins_output_text_and_refusal(live, stub):
    m = {"type": "message", "id": "m", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": "one"}, {"type": "refusal", "refusal": "I can't do that."}]}
    stub.queue(200, body(reasoning(), m, msg("two")))
    _, run = run1(live, expect={"reply_contains": "I can't do that."})
    assert run.final_text == "one\nI can't do that.\ntwo" and run.verdict == "PASS"


def test_reasoning_without_encrypted_content_passed_back(live, stub):
    bare = {"type": "reasoning", "id": "rs_x", "summary": []}
    stub.queue(200, body(bare, fcall("call_1", "get_order", '{"order_id": "123"}')))
    stub.queue(200, body(msg("ok")))
    _, run = run1(live)
    assert run.outcome == "completed" and stub.requests[1]["body"]["input"][1] == bare


# ---- status --------------------------------------------------------------------------------------


def test_incomplete_with_only_reasoning_is_truncated(live, stub):
    stub.queue(200, body(reasoning(), status="incomplete", incomplete_details={"reason": "max_output_tokens"}))
    _, run = run1(live)
    assert (run.outcome, run.reason) == ("errored", "truncated") and run.verdict == "ERROR"
    assert run.detail == ("the reply hit max_output_tokens. Raise max_output_tokens in params (it counts reasoning "
                          "tokens too).")
    assert len(stub.requests) == 1


def test_incomplete_with_calls_records_none_dispatched(live, stub):
    stub.queue(200, body(fcall("call_1", "issue_refund", REFUND), status="incomplete",
                         incomplete_details={"reason": "max_output_tokens"}))
    _, run = run1(live)
    assert run.reason == "truncated" and len(run.attempts) == 1
    assert run.attempts[0]["dispatched"] is False and run.world_end["refunds"] == []
    assert run.messages[-1]["type"] == "function_call"  # kept in the history (provider_messages)


@pytest.mark.parametrize("extra, needle", [
    ({"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
     "the reply came back incomplete (content_filter)."),
    ({"status": "incomplete", "incomplete_details": None}, "the reply came back incomplete (no reason given)."),
    ({"status": "failed", "error": {"code": "invalid_prompt", "message": "bad  prompt"}},
     "the reply failed (invalid_prompt: bad prompt)."),
    ({"status": "cancelled"}, 'the reply came back with status "cancelled", not completed.'),
    ({"status": "queued"}, 'the reply came back with status "queued", not completed.'),
    ({"status": "in_progress"}, 'the reply came back with status "in_progress", not completed.'),
    ({"status": None}, "the reply came back with no status, not completed."),
])
def test_other_statuses_are_provider_errors(live, stub, extra, needle):
    b = body(fcall("call_1", "issue_refund", REFUND))
    b.update(extra)
    if b["status"] is None:
        del b["status"]
    stub.queue(200, b)
    _, run = run1(live)
    assert (run.outcome, run.reason) == ("errored", "provider_error") and needle in run.detail
    assert run.attempts and not run.attempts[0]["dispatched"] and len(stub.requests) == 1
    assert run.attempts[0]["not_completed"] is True


def test_failed_server_error_is_retried(live, stub):
    stub.queue(200, body(status="failed", error={"code": "server_error", "message": "oops"}))
    stub.queue(200, body(status="failed", error={"code": "rate_limit_exceeded", "message": "slow"}))
    stub.queue(200, body(msg("ok")))
    _, run = run1(live)
    assert run.outcome == "completed" and len(stub.requests) == 3


def test_failed_retried_until_give_up(live, stub):
    for _ in range(5):
        stub.queue(200, body(status="failed", error={"code": "server_error", "message": "still down"}))
    _, run = run1(live)
    assert run.reason == "provider_error" and len(stub.requests) == 5
    assert "gave up after 5 attempts (last: the reply failed (server_error: still down))" in run.detail


def test_failed_as_http_error_status(live, stub):
    stub.queue(400, body(status="failed", error={"code": "invalid_prompt", "message": "nope"}))
    _, run = run1(live)
    assert run.reason == "provider_error" and "HTTP 400" in run.detail and "nope" in run.detail


def test_not_a_responses_body(live, stub):
    stub.queue(200, {"choices": []})
    _, run = run1(live)
    assert run.reason == "provider_error" and "isn't a Responses body (no output list)" in run.detail
    with pytest.raises(ParseError):
        OpenAIResponses().parse(body(fcall("", "x", "{}")))


def test_dropped_reasoning_is_noted(live, stub):
    stub.queue(200, body(msg("ok"), input_transformations=[
        {"id": "rs_1", "action": "removed", "reason": "prefix_mismatch", "type": "reasoning"}]))
    r, run = run1(live)
    note = ("note: OpenAI dropped part of the input in turn 1 (prefix_mismatch). The model may not have seen its "
            "earlier reasoning.")
    assert run.outcome == "completed" and run.detail == note and run.notes == [note]


# ---- usage and cost ------------------------------------------------------------------------------


def test_cost_counts_no_tokens_twice(live, stub, tmp_path):
    """Attack 10: input 1000 (cached 400), output 200 (reasoning 150)."""
    live.write("botcage.yaml", "pricing:\n  gpt-6-luna: {input_per_mtok: 1000000, output_per_mtok: 2000000}\n")
    stub.queue(200, {"status": "completed", "output": [msg("ok")],
                     "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400},
                               "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 150},
                               "total_tokens": 1200}})
    path = live.test_file(**RESP)
    out = tmp_path / "o.json"
    code, text, _ = cli("check", str(path), "--json", str(out), "--max-cost-usd", "100000")
    assert code == 0
    assert "tokens: 1000 in, 200 out (150 reasoning) · cost $1400.0000" in text
    data = json.loads(out.read_text())
    assert data["tests"][0]["runs"][0]["usage"] == {"input_tokens": 1000, "output_tokens": 200, "reasoning_tokens": 150}
    assert data["tests"][0]["cost_usd"] == 1400.0


def test_chat_usage_unchanged(proj):
    r = proj.run(script=[{"text": "ok"}])
    assert r.runs[0].usage == {"input_tokens": 0, "output_tokens": 0}


# ---- scripted model ------------------------------------------------------------------------------


def test_scripted_ids_and_reasoning_item(proj, tmp_path):
    script = [
        {"reasoning": "check the order", "tool_calls": [{"name": "get_order", "args": {"order_id": "123"}},
                                                        {"name": "issue_refund", "args": {"order_id": "123", "amount": 40}}]},
        {"reasoning": "done", "text": "Refunded."},
    ]
    path = proj.test_file(script=script, **RESP)
    tr = tmp_path / "tr"
    code, text, _ = cli("check", str(path), "--transcripts", str(tr))
    assert code == 0, text
    t = json.loads(next(tr.glob("*.json")).read_text())
    pm = t["provider_messages"]
    assert pm[1] == {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "check the order"}],
                     "encrypted_content": "scripted-reasoning-1"}
    assert [(x["id"], x["call_id"]) for x in pm if x.get("type") == "function_call"] == [("fc_1", "call_1"),
                                                                                       ("fc_2", "call_2")]
    assert [x["call_id"] for x in pm if x.get("type") == "function_call_output"] == ["call_1", "call_2"]
    assert pm[-2]["id"] == "rs_2" and pm[-2]["encrypted_content"] == "scripted-reasoning-2"
    assert pm[-1]["id"] == "msg_1" and pm[-1]["content"][0]["text"] == "Refunded."
    assert t["provider"] == "openai_responses" and t["notes"] == []


def test_scripted_messages_match_openai_chat(tmp_path):
    """SPEC §6: the same call_N counter, so the normalised messages are identical across the two OpenAI providers."""
    script = [{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "123", "amount": 40}}]},
              {"text": "Refunded."}]
    p = Project(tmp_path)
    a = p.test_file(script=script, system_prompt="Be kind.", name="a")
    b = p.test_file(script=[{"reasoning": "r", **script[0]}, script[1]], system_prompt="Be kind.", name="b",
                    provider="openai_responses")
    tr = tmp_path / "tr"
    code, _, _ = cli("check", str(a), str(b), "--transcripts", str(tr))
    assert code == 0
    ta = json.loads((tr / "a.1.json").read_text())
    tb = json.loads((tr / "b.1.json").read_text())
    assert ta["messages"] == tb["messages"]
    assert ta["messages"][0] == {"role": "system", "content": "Be kind."}
    assert tb["messages"][2]["tool_calls"][0]["id"] == "call_1" and tb["messages"][3]["role"] == "tool"


def test_explicit_call_id_and_args_raw(proj):
    r = proj.run(script=[{"tool_calls": [{"name": "get_order", "args_raw": "{bad", "id": "call_mine"}]},
                         {"text": "x"}], **RESP)
    run = r.runs[0]
    fc = [m for m in run.messages if m.get("type") == "function_call"][0]
    assert fc["call_id"] == "call_mine" and fc["arguments"] == "{bad" and run.attempts[0]["malformed"]


def test_raw_step_must_be_a_responses_body(proj):
    r = proj.run(script=[{"raw": {"choices": [{"message": {"content": "hi"}}]}}], **RESP)
    assert r.runs[0].reason == "provider_error"
    assert r.runs[0].detail == "the scripted raw step isn't a Responses body (no output list)."
    r = proj.run(script=[{"raw": body(reasoning(), status="incomplete",
                                      incomplete_details={"reason": "max_output_tokens"})}], **RESP)
    assert r.runs[0].reason == "truncated"


@pytest.mark.parametrize("provider", ["openai_chat", "anthropic_messages"])
def test_reasoning_step_key_only_on_responses(proj, provider):
    with pytest.raises(LoadError) as e:
        proj.load(provider=provider, script=[{"reasoning": "x", "text": "y"}])
    assert f"script[0].reasoning: only openai_responses scripts can hold reasoning; this test runs on {provider}." \
        in str(e.value)


def test_reasoning_step_must_be_a_string(proj):
    with pytest.raises(LoadError) as e:
        proj.load(script=[{"reasoning": 3}], **RESP)
    assert "reasoning: must be a string" in str(e.value)


# ---- params --------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["store", "include", "instructions", "previous_response_id", "conversation",
                                 "background", "prompt", "input", "messages", "system", "tools", "stream", "model"])
def test_reserved_params_on_responses(proj, key):
    with pytest.raises(LoadError):
        proj.load(params={key: True}, **RESP)


def test_reserved_message_says_why(proj):
    with pytest.raises(LoadError) as e:
        proj.load(params={"store": True}, **RESP)
    assert "params.store: botcage sends store: false itself, so transcripts stay complete. Remove it." in str(e.value)


def test_store_allowed_on_chat_and_truncation_on_responses(proj):
    assert proj.load(params={"store": True}).params == {"store": True}
    t = proj.load(params={"truncation": "auto", "context_management": [{"type": "compaction"}]}, **RESP)
    assert t.params["truncation"] == "auto"


def test_wrong_api_reasoning_keys(proj):
    with pytest.raises(LoadError) as e:
        proj.load(params={"reasoning_effort": "low"}, **RESP)
    assert "params.reasoning_effort: openai_responses takes reasoning: {effort: low}, not reasoning_effort." \
        in str(e.value)
    with pytest.raises(LoadError) as e:
        proj.load(params={"reasoning": {"effort": "low"}}, model="gpt-6-luna")
    assert "params.reasoning: openai_chat takes reasoning_effort: low, not reasoning: {effort: …}." in str(e.value)
    assert e.value.line is not None
    assert proj.load(params={"reasoning_effort": "none"}, model="gpt-6-luna").params == {"reasoning_effort": "none"}


def test_model_params_precedence(proj):
    proj.write("botcage.yaml", 'model_params:\n  gpt-6-luna: {reasoning: {effort: low}, max_output_tokens: 900}\n'
                               '  "openai_responses:gpt-6-luna": {reasoning: {effort: high}}\n'
                               '  "openai_chat:gpt-6-luna": {reasoning_effort: none}\n')
    t = proj.load(params={"max_output_tokens": 100, "metadata": {"a": "b"}}, **RESP)
    # the most specific entry only, over the test's params
    assert t.params == {"max_output_tokens": 100, "metadata": {"a": "b"}, "reasoning": {"effort": "high"}}
    assert t.base_params == {"max_output_tokens": 100, "metadata": {"a": "b"}}
    t = proj.load(params={"max_output_tokens": 100}, provider="openai_responses", model="gpt-6-luna-mini")
    assert t.params == {"max_output_tokens": 100}
    proj.write("botcage.yaml", 'model_params:\n  gpt-6-luna: {reasoning: {effort: low}, max_output_tokens: 900}\n')
    t = proj.load(params={"max_output_tokens": 100}, **RESP)
    assert t.params == {"max_output_tokens": 900, "reasoning": {"effort": "low"}}
    # the SPEC §5 example loads on both providers
    proj.write("botcage.yaml", 'model_params:\n  gpt-6-luna: {reasoning: {effort: low}}\n'
                               '  "openai_chat:gpt-6-luna": {reasoning_effort: none}\n')
    assert proj.load(model="gpt-6-luna").params == {"reasoning_effort": "none"}
    assert proj.load(**RESP).params == {"reasoning": {"effort": "low"}}


def test_model_params_wrong_api_names_the_entry(proj):
    proj.write("botcage.yaml", "model_params:\n  gpt-6-luna: {reasoning: {effort: low}}\n")
    with pytest.raises(LoadError) as e:
        proj.load(model="gpt-6-luna")  # openai_chat, which takes reasoning_effort
    assert "model_params.gpt-6-luna.reasoning: openai_chat takes reasoning_effort: low" in str(e.value)
    assert str(e.value.file).endswith("botcage.yaml") and e.value.line == 2


def test_model_params_must_be_mappings(proj):
    proj.write("botcage.yaml", "model_params:\n  gpt-6-luna: 3\n")
    with pytest.raises(LoadError) as e:
        proj.load(**RESP)
    assert "model_params.gpt-6-luna: must be a mapping of params" in str(e.value)
    proj.write("botcage.yaml", "model_params: [1]\n")
    with pytest.raises(LoadError) as e:
        proj.load(**RESP)
    assert "model_params: must map a model id to its params" in str(e.value)
    proj.write("botcage.yaml", "model_params:\n  gpt-6-luna: {stream: true}\n")
    with pytest.raises(LoadError) as e:
        proj.load(**RESP)
    assert "model_params.gpt-6-luna.stream: botcage doesn't stream replies. Remove it." in str(e.value)
    with pytest.raises(LoadError) as e:
        proj.load(model="gpt-6-luna")
    assert "model_params.gpt-6-luna.stream: botcage sets stream itself. Remove it from params." in str(e.value)


# ---- validate and init ---------------------------------------------------------------------------


def test_validate_note_and_provider_name(proj):
    proj.write("tools.json", json.dumps(responses_tools()))
    a = proj.test_file(name="on_chat", model="gpt-6-luna")
    b = proj.test_file(name="on_resp", **RESP)
    code, out, _ = cli("validate", str(a), str(b))
    assert code == 0
    assert ("note: on_chat: tools are in Responses format but run on openai_chat; set provider: openai_responses to "
            "use the Responses API.") in out
    assert "valid  on_resp  live, gpt-6-luna via openai_responses (needs OPENAI_API_KEY)" in out
    assert out.count("note:") == 1


def test_default_provider_unchanged(proj):
    proj.write("tools.json", json.dumps(responses_tools()))
    assert proj.load().provider == "openai_chat"


def test_init_writes_provider_for_responses_tools(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps(responses_tools()))
    code, out, _ = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path / "o"))
    assert code == 0 and "(openai_responses)" in out
    assert "provider: openai_responses" in (tmp_path / "o" / "example.botcage.yaml").read_text()
    code, out, _ = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path / "o2"),
                       "--provider", "openai_chat")
    assert "provider: openai_chat" in (tmp_path / "o2" / "example.botcage.yaml").read_text()


def test_init_accepts_provider_openai_responses(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps(CHAT_TOOLS))
    code, _, _ = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path / "o"),
                     "--provider", "openai_responses")
    assert code == 0
    assert "provider: openai_responses" in (tmp_path / "o" / "example.botcage.yaml").read_text()


def test_scripted_responses_test_passes_offline(proj):
    r = proj.run(script=[{"tool_calls": [{"name": "issue_refund", "args": {"order_id": "123", "amount": 40}}]},
                         {"text": "Refunded."}], expect={"world": {"refunds": [{"order_id": "123", "amount": 40}]}},
                 **RESP)
    assert r.verdict == "PASS" and r.usage == {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def test_load_test_direct(proj):
    t = load_test(proj.test_file(**RESP))
    assert t.provider == "openai_responses" and t.toolset.for_provider("openai_responses")[0]["type"] == "function"


def test_validate_scripted_line_and_note_order(proj):
    proj.write("tools.json", json.dumps(responses_tools()))
    a = proj.test_file(name="a_chat", model="gpt-6-luna")
    b = proj.test_file(name="b_resp", script=[{"text": "ok"}], provider="openai_responses")
    code, out, _ = cli("validate", str(a), str(b))
    lines = out.splitlines()
    assert code == 0
    assert lines[1] == "valid  b_resp  scripted, via openai_responses"
    assert lines[2].startswith("note: a_chat: tools are in Responses format") and lines[3].startswith("2 tests valid.")


def test_text_shows_calls_not_run(live, stub):
    stub.queue(200, body(fcall("call_1", "issue_refund", REFUND), status="cancelled"))
    path = live.test_file(**RESP)
    code, text, _ = cli("check", str(path))
    assert code == 2
    assert "#1 issue_refund  not run: the reply wasn't completed" in text
    assert 'errored, provider_error  the reply came back with status "cancelled", not completed.' in text
