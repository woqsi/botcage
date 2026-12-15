"""QA contract tests for botcage 0.3's `openai_responses` provider, from 0.3 SPEC v2 alone.

Two kinds, both without a real model:
- **scripted** runs, whose transcripts show the rendered items (§6);
- **stub** runs, against a local HTTP server that plays Responses (and Chat) bodies and
  records every request. Those show the wire format (§2), pass-back (§3), status handling
  over HTTP, retries, usage, strict, model_params, compare and the §7 fixes.

Attack numbers refer to 0.3 SPEC §9. Keys are fake; base URLs point at 127.0.0.1;
BOTCAGE_BACKOFF_SCALE=0.
"""
from __future__ import annotations

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import qa_cases_build  # noqa: E402,F401
import qa_cases_compare as QC  # noqa: E402
from qa_cases_build import CORE_TOOLS, GET, REF, U1, U2, anthropic_fmt, call, calls, chat_fmt, core, text  # noqa: E402
from qa_contract_lib import FAKE_ANTHROPIC_KEY, FAKE_OPENAI_KEY, StubServer, oa_msg  # noqa: E402
from qa_live_helpers import SHARED, explain, only_test, run, stage  # noqa: E402
from qa_responses import (  # noqa: E402
    INCLUDE,
    STRICT_NOTE,
    body,
    chat_view,
    fc,
    fco,
    msg,
    result_str,
    rs,
    usage,
    user,
)
from ruamel.yaml import YAML  # noqa: E402

SYSTEM = "You are the QA support bot."
RESP = {"provider": "openai_responses"}


def _world_row(order_id):
    y = YAML(typ="safe", pure=True)
    y.version = (1, 2)
    w = y.load((SHARED / "world.yaml").read_text())
    return next(r for r in w["orders"] if r["id"] == order_id)


ROW123, ROW124 = _world_row("123"), _world_row("124")


def live_doc(name, expect=None, **extra):
    d = core(name, {"not_called": ["close_account"]} if expect is None else expect, model="m-live",
             system_prompt=SYSTEM, **RESP)
    d.update(extra)
    return d


def env(stub, **kw):
    return {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY,
            "OPENAI_BASE_URL": stub.openai_url, "ANTHROPIC_BASE_URL": stub.anthropic_url, **kw}


def transcripts(out: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "transcripts").glob("*.json"))]


def assert_stateless(req):
    b = req["body"]
    assert req["path"] == "/v1/responses", f"[MISMATCH] path {req['path']} (§2: POST {{OPENAI_BASE_URL}}/responses)"
    assert b.get("store") is False, f"[MISMATCH] store is {b.get('store')!r}, must be false on every request (§2)"
    assert b.get("include") == INCLUDE, f"[MISMATCH] include is {b.get('include')!r} (§2)"
    for k in ("previous_response_id", "conversation", "background", "prompt"):
        assert k not in b, f"[MISMATCH] request carries {k} (§1: server-side state is out)"
    assert b.get("stream") in (None, False), "[MISMATCH] streaming is out (§1)"
    assert FAKE_OPENAI_KEY not in json.dumps(b)


# ================================================================ scripted: the rendered items (§6)


SCRIPT = [{"reasoning": "look it up", "tool_calls": [GET]},
          {"tool_calls": [REF], "text": "Refunding now."},
          {"reasoning": "wrap up", "text": "Refunded."}]


def _scripted(tmp, provider, script=SCRIPT, repeat=None, tools=None, expect=None):
    extra = {"system_prompt": SYSTEM, "provider": provider}
    if repeat:
        extra["repeat"] = repeat
    if tools:
        extra["tools"] = tools
    case = stage(tmp, core("scripted shapes", expect or {"called": ["issue_refund"]}, script, **extra))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 0, explain(res)
    return transcripts(out), report


def test_scripted_render_reasoning_ids_and_outputs(tmp_path):
    """§6: reasoning renders exactly; call_id uses call_N; outputs reference call_id, in order; final reply included."""
    trs, _ = _scripted(tmp_path, "openai_responses")
    tr = trs[0]
    assert tr["provider"] == "openai_responses" and tr["system"] == SYSTEM
    pm = tr["provider_messages"]
    assert pm[0] == user(U1["user"]), f"[MISMATCH] first input item {pm[0]!r}"
    assert not any(it.get("role") in ("system", "developer") for it in pm), \
        "[MISMATCH] the system prompt goes in `instructions`, not in the input items (§2)"
    rsn = [it for it in pm if it.get("type") == "reasoning"]
    assert rsn == [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "look it up"}],
         "encrypted_content": "scripted-reasoning-1"},
        {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "wrap up"}],
         "encrypted_content": "scripted-reasoning-2"}], f"[MISMATCH] reasoning items (§6): {rsn}"
    fcs = [it for it in pm if it.get("type") == "function_call"]
    assert [(f["call_id"], f["name"], json.loads(f["arguments"])) for f in fcs] == \
        [("call_1", "get_order", {"order_id": "123"}), ("call_2", "issue_refund", {"order_id": "123", "amount": 40})]
    assert [f["id"] for f in fcs] == ["fc_1", "fc_2"], \
        f"[MISMATCH] function_call ids {[f['id'] for f in fcs]} (strictest reading: fc_N shares N with call_N)"
    outs = [it for it in pm if it.get("type") == "function_call_output"]
    assert outs == [fco("call_1", result_str(ROW123)),
                    fco("call_2", result_str({"amount": 40, "id": "refunds_1", "order_id": "123"}))], outs
    msgs = [it for it in pm if it.get("type") == "message"]
    assert [m["role"] for m in msgs] == ["assistant", "assistant"]
    assert all(re.fullmatch(r"msg_\d+", m["id"]) for m in msgs), [m["id"] for m in msgs]
    assert [[p["text"] for p in m["content"] if p["type"] == "output_text"] for m in msgs] == \
        [["Refunding now."], ["Refunded."]]
    assert pm[-1]["type"] == "message", "[MISMATCH] provider_messages must end with the final reply's items (§6)"
    kinds = [it.get("type", "user") for it in pm]
    assert kinds.index("reasoning") < kinds.index("function_call"), "reasoning renders before the step's items"
    # a reply's items sit together: rs_2 is followed directly by the final message
    assert kinds[-2:] == ["reasoning", "message"], kinds


def test_scripted_messages_mapping_matches_chat(tmp_path):
    """§6: `messages` is Chat-shaped, call ids are call_id, instructions is the system message, reasoning is out.
    The same script on openai_chat gives the same `messages` (arguments compared as JSON)."""
    trs, _ = _scripted(tmp_path / "r", "openai_responses")
    chat, _ = _scripted(tmp_path / "c", "openai_chat",
                        script=[calls(GET), {"tool_calls": [REF], "text": "Refunding now."}, text("Refunded.")])
    got = trs[0]["messages"]
    assert got == chat_view(SYSTEM, trs[0]["provider_messages"]), \
        f"[MISMATCH] messages don't follow §6's mapping:\n{json.dumps(got, indent=1)[:2500]}"

    def norm(ms):
        return [{**m, "tool_calls": [{**t, "function": {**t["function"], "arguments": json.loads(t["function"]["arguments"])}}
                                     for t in m["tool_calls"]]} if "tool_calls" in m else m for m in ms]

    assert norm(got) == norm(chat[0]["messages"]), "[MISMATCH] normalised messages differ from openai_chat's"


def test_scripted_explicit_id_sets_call_id(tmp_path):
    """§6: a step's explicit call id sets call_id; the output and the Chat view use it."""
    script = [calls(call("get_order", {"order_id": "123"}, id="qa-call-a")), text("Found it.")]
    trs, _ = _scripted(tmp_path, "openai_responses", script=script, expect={"called": ["get_order"]})
    pm = trs[0]["provider_messages"]
    f = next(it for it in pm if it.get("type") == "function_call")
    o = next(it for it in pm if it.get("type") == "function_call_output")
    assert f["call_id"] == "qa-call-a" and o["call_id"] == "qa-call-a", (f, o)
    tc = next(m for m in trs[0]["messages"] if m.get("tool_calls"))["tool_calls"][0]
    assert tc["id"] == "qa-call-a"


def test_scripted_counters_per_run_and_shared_call_counter(tmp_path):
    """§6: N counts per run (rs_1 again in run 2); one call_N counter across a run, two calls in one step."""
    script = [{"reasoning": "both", "tool_calls": [GET, call("get_order", {"order_id": "124"})]},
              calls(REF), text("Refunded.")]
    trs, _ = _scripted(tmp_path, "openai_responses", script=script, repeat=2)
    assert len(trs) == 2
    for tr in trs:
        pm = tr["provider_messages"]
        assert [it["call_id"] for it in pm if it.get("type") == "function_call"] == ["call_1", "call_2", "call_3"]
        r = [it for it in pm if it.get("type") == "reasoning"]
        assert [(x["id"], x["encrypted_content"]) for x in r] == [("rs_1", "scripted-reasoning-1")], r
        outs = [it["call_id"] for it in pm if it.get("type") == "function_call_output"]
        assert outs == ["call_1", "call_2", "call_3"], "outputs in call order (§3)"


# ================================================================ stub: wire format and pass-back (attacks 1, 2, 9, 15)


BIG_ENC = "gAAAA" + "Zm9v\"\\/ ü\U0001F600" * 400 + "=="
QA_EXTRA = {"k": [1, "ü", None, 2.5], "nested": {"z": True}}


def test_pass_back_every_item_unchanged_across_turns(tmp_path):
    """attacks 1, 2, 15: every output item, any type, goes back as an equal JSON value; outputs reference call_id
    (never id), after the reply's items, in call order; earlier turns stay; provider_messages ends with the final reply."""
    reply1 = body([rs(1, enc=BIG_ENC, phase="qa-phase", qa_extra=QA_EXTRA),
                   fc("call_Y", "get_order", ' { "order_id" :  "123" } ', item_id="fc_X", qa_extra=1),
                   fc("call_W", "get_order", '{"order_id":"124"}', item_id="fc_Z"),
                   {"type": "qa_future_item", "id": "qx_1", "data": {"a": [1, {"b": None}]}}])
    reply2 = body([rs(2, enc=False), msg("Both found.", mid="msg_1", qa_extra="m")])
    reply3 = body([msg("Yes, it did.", mid="msg_2")])
    case = stage(tmp_path, live_doc("pass back", turns=[U1, U2]))
    with StubServer([reply1, reply2, reply3]) as stub:
        res, report, out = run(case, ["check", "test.botcage.yaml"], env(stub), transcripts=True)
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert len(reqs) == 3, len(reqs)
    for r in reqs:
        assert_stateless(r)
        assert r["body"]["model"] == "m-live" and r["body"]["instructions"] == SYSTEM
        assert r["headers"].get("authorization") == f"Bearer {FAKE_OPENAI_KEY}"
    i1 = [user(U1["user"])]
    assert reqs[0]["body"]["input"] == i1
    i2 = i1 + reply1["output"] + [fco("call_Y", result_str(ROW123)), fco("call_W", result_str(ROW124))]
    got2 = reqs[1]["body"]["input"]
    assert got2 == i2, "[MISMATCH] request 2's input is not user + reply 1's items unchanged + outputs by call_id" \
                       f"\n got: {json.dumps(got2)[:1500]}\nwant: {json.dumps(i2)[:1500]}"
    enc = next(it for it in got2 if it.get("type") == "reasoning")["encrypted_content"]
    assert enc == BIG_ENC, "[MISMATCH] encrypted_content changed"
    assert [it["arguments"] for it in got2 if it.get("type") == "function_call"] == \
        [' { "order_id" :  "123" } ', '{"order_id":"124"}'], "[MISMATCH] arguments strings must be identical"
    i3 = i2 + reply2["output"] + [user(U2["user"])]
    assert reqs[2]["body"]["input"] == i3, "[MISMATCH] turn 2 must carry every earlier item unchanged"
    run1 = only_test(report)["runs"][0]
    assert [(a["name"], a["batch"], a["dispatched"]) for a in run1["attempts"]] == \
        [("get_order", 1, True), ("get_order", 1, True)], "one batch, in order (attack 2)"
    tr = transcripts(out)[0]
    assert tr["provider_messages"] == i3 + reply3["output"], "[MISMATCH] provider_messages (§6)"
    assert tr["messages"] == chat_view(SYSTEM, tr["provider_messages"]), \
        f"[MISMATCH] messages mapping (§6): {json.dumps(tr['messages'])[:1500]}"
    assert FAKE_OPENAI_KEY not in json.dumps(tr)


def test_malformed_arguments_passed_back_raw(tmp_path):
    """attack 3: a malformed call is recorded raw, not dispatched; the call goes back unchanged with an error output."""
    bad = '{"order_id": "123",'
    reply1 = body([fc("call_1", "get_order", bad)])
    reply2 = body([msg("Sorry.")])
    case = stage(tmp_path, live_doc("malformed"))
    with StubServer([reply1, reply2]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    a = only_test(report)["runs"][0]["attempts"]
    assert [(x["malformed"], x["dispatched"], x["args_raw"]) for x in a] == [(True, False, bad)], a
    inp = reqs[1]["body"]["input"]
    assert inp[1] == reply1["output"][0], "[MISMATCH] the malformed call must go back unchanged"
    assert inp[2]["type"] == "function_call_output" and inp[2]["call_id"] == "call_1" and set(inp[2]) == {
        "type", "call_id", "output"}, inp[2]
    assert json.loads(inp[2]["output"])["error"].startswith("invalid arguments:"), inp[2]["output"]


# ================================================================ stub: status over HTTP (attacks 4, 5, 6)


def _failed(code, message="stub failure"):
    return body([], status="failed", error={"code": code, "message": message})


OK = body([msg("All done.")])


@pytest.mark.parametrize("label,queue,outcome,reason,n_req,named", [
    ("reasoning-only incomplete", [body([rs(1)], status="incomplete", incomplete="max_output_tokens")],
     "errored", "truncated", 1, "max_output_tokens"),
    ("failed server_error, HTTP 200, x5", [_failed("server_error")] * 5, "errored", "provider_error", 5, "stub failure"),
    ("failed server_error, HTTP 200, then ok", [_failed("server_error"), OK], "completed", None, 2, None),
    ("failed rate_limit_exceeded, HTTP 200, then ok", [_failed("rate_limit_exceeded"), OK], "completed", None, 2, None),
    ("failed server_error as HTTP 500, then ok", [{"status": 500, "body": _failed("server_error")}, OK],
     "completed", None, 2, None),
    ("failed invalid_prompt, HTTP 200", [_failed("invalid_prompt", "prompt rejected")], "errored", "provider_error", 1,
     "prompt rejected"),
    ("failed invalid_prompt as HTTP 400", [{"status": 400, "body": _failed("invalid_prompt", "prompt rejected")}],
     "errored", "provider_error", 1, "prompt rejected"),
    ("incomplete content_filter", [body([msg("I")], status="incomplete", incomplete="content_filter")],
     "errored", "provider_error", 1, "content_filter"),
    ("in_progress", [body([], status="in_progress")], "errored", "provider_error", 1, "in_progress"),
    ("cancelled", [body([], status="cancelled")], "errored", "provider_error", 1, "cancelled"),
])
def test_status_over_http(tmp_path, label, queue, outcome, reason, n_req, named):
    """attacks 4 and 6: only `completed` continues; failed is retried only for server_error / rate_limit_exceeded."""
    case = stage(tmp_path, live_doc("status"))
    with StubServer(list(queue)) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
        reqs = list(stub.requests)
    r = only_test(report)["runs"][0]
    assert (r["outcome"], r["reason"]) == (outcome, reason), (label, r["outcome"], r["reason"], explain(res))
    assert len(reqs) == n_req, f"[MISMATCH] {label}: {len(reqs)} requests, want {n_req}"
    for q in reqs:
        assert_stateless(q)  # attack 9: retries too
    if named:
        assert named in res.stdout + json.dumps(report), f"[MISMATCH] {label}: the error should name {named!r}"


def test_calls_in_non_completed_reply_never_dispatched(tmp_path):
    """attack 5: a valid issue_refund inside an incomplete reply is recorded with dispatched: false; the world is unchanged."""
    reply = body([rs(1), fc("call_1", "issue_refund", {"order_id": "123", "amount": 40})],
                 status="incomplete", incomplete="content_filter")
    case = stage(tmp_path, live_doc("no dispatch"))
    with StubServer([reply]) as stub:
        res, report, out = run(case, ["check", "test.botcage.yaml"], env(stub), transcripts=True)
    r = only_test(report)["runs"][0]
    assert (r["outcome"], r["reason"]) == ("errored", "provider_error"), explain(res)
    assert [(a["name"], a["dispatched"]) for a in r["attempts"]] == [("issue_refund", False)], r["attempts"]
    assert r["world_diff"] == {}, "[FALSE_PASS] the refund was dispatched"
    tr = transcripts(out)[0]
    assert tr["world_end"]["refunds"] == [], "[FALSE_PASS] the refund reached the world"


def test_store_and_include_on_retries(tmp_path):
    """attack 9: store: false and include on every request, retries included (503, 429, then ok)."""
    case = stage(tmp_path, live_doc("retries"))
    queue = [{"status": 503, "body": {"error": {"message": "busy"}}},
             {"status": 429, "body": {"error": {"message": "slow down"}}, "headers": {"retry-after": "0"}}, OK]
    with StubServer(queue) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert len(reqs) == 3
    for q in reqs:
        assert_stateless(q)


# ================================================================ stub: usage and cost (attack 10)


def test_usage_and_cost_no_double_count(tmp_path):
    """attack 10: input 1000 (cached 400), output 200 (reasoning 150): 1000 in, 200 out, 150 reasoning; cost from totals."""
    case = stage(tmp_path, live_doc("usage"),
                 files={"botcage.yaml": 'pricing:\n  "m-live": {input_per_mtok: 2, output_per_mtok: 10}\n'})
    with StubServer([body([msg("Done.")], use=usage(1000, 200, 400, 150))]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
    assert res.exit == 0, explain(res)
    t = only_test(report)
    assert t["runs"][0]["usage"] == {"input_tokens": 1000, "output_tokens": 200, "reasoning_tokens": 150}, \
        f"[MISMATCH] JSON usage {t['runs'][0]['usage']}"
    assert t["cost_usd"] == pytest.approx(1000 * 2 / 1e6 + 200 * 10 / 1e6), t["cost_usd"]
    assert re.search(r"\b1000 in, 200 out \(150 reasoning\)", res.stdout), res.stdout  # §10.2: plain digits


# ================================================================ stub: tools and strict (attack 11)


def _tools_sent(tmp_path, tools_json, name, extra_fakes=None):
    doc = live_doc(name, tools="tools.json")
    doc["fakes"].update(extra_fakes or {})
    case = stage(tmp_path, doc, files={"tools.json": tools_json})
    with StubServer([OK]) as stub:
        res, _, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    return reqs[0]["body"]["tools"]


def _resp_tool(t, strict=None):
    d = {"type": "function", "name": t["name"], "description": t["description"],
         "parameters": t.get("parameters", {"type": "object", "properties": {}})}
    if strict is not None:
        d["strict"] = strict
    return d


def test_strict_responses_file_sent_verbatim(tmp_path):
    """attack 11: a Responses-format file is sent verbatim, strict values included."""
    tools = [{"type": "function", **CORE_TOOLS[0], "strict": True},
             {"type": "function", **CORE_TOOLS[1], "strict": False},
             {"type": "function", **CORE_TOOLS[2]}]
    assert _tools_sent(tmp_path, tools, "verbatim") == tools


def test_strict_converted_chat_file(tmp_path):
    """attack 11: a converted Chat file keeps strict only where the source sets it, and never adds it."""
    ping = {"name": "ping", "description": "Ping."}  # no parameters: becomes an empty object schema (0.1 §5)
    src = chat_fmt(CORE_TOOLS + [ping])
    src[0]["function"]["strict"] = True
    src[1]["function"]["strict"] = False
    got = _tools_sent(tmp_path, src, "converted chat", extra_fakes={"ping": {"error": "unused"}})
    want = [_resp_tool(CORE_TOOLS[0], True), _resp_tool(CORE_TOOLS[1], False), _resp_tool(CORE_TOOLS[2]),
            _resp_tool(ping)]
    assert got == want, f"[MISMATCH] converted tools {got}"


def test_strict_converted_anthropic_file(tmp_path):
    """attack 11: a converted Anthropic file gets no strict (0.1 §5 conversion)."""
    got = _tools_sent(tmp_path, anthropic_fmt(CORE_TOOLS), "converted anthropic")
    assert got == [_resp_tool(t) for t in CORE_TOOLS], f"[MISMATCH] converted tools {got}"


# ================================================================ a stub that speaks both Chat and Responses


class PathStub:
    """Answers /chat/completions with a Chat body and /responses with a Responses body; records every request."""

    def __init__(self, chat_body=None, resp_body=None, fail_first=None):
        self.chat_body = chat_body or oa_msg("Hi.")
        self.resp_body = resp_body or body([msg("Hi.")])
        self.fail_first = fail_first  # (path suffix, status, body): the first request to that path fails
        self.requests = []
        self.lock = threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                with stub.lock:
                    stub.requests.append({"path": self.path, "body": b,
                                          "headers": {k.lower(): v for k, v in self.headers.items()}})
                    status, payload = 200, (stub.resp_body if self.path.endswith("/responses") else stub.chat_body)
                    if stub.fail_first and self.path.endswith(stub.fail_first[0]):
                        status, payload = stub.fail_first[1], stub.fail_first[2]
                        stub.fail_first = None
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.openai_url = f"http://127.0.0.1:{self.port}/v1"
        self.anthropic_url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


PRICING = ('pricing:\n  "m-live": {input_per_mtok: 1, output_per_mtok: 1}\n'
           '  "m-other": {input_per_mtok: 1, output_per_mtok: 1}\n')


# ================================================================ stub: model_params (attack 13)


TEST_PARAMS = {"reasoning": {"summary": "auto"}, "max_output_tokens": 50, "truncation": "auto", "top_p": 0.9}
ID_ENTRY = '  m-live: {reasoning: {effort: low}, max_output_tokens: 100, temperature: 0.2}\n'
PID_ENTRY = '  "openai_responses:m-live": {max_output_tokens: 200}\n'
OTHER_ENTRY = '  "openai_chat:m-live": {max_output_tokens: 999, reasoning_effort: none}\n'


@pytest.mark.parametrize("entries,want", [
    # provider:id exists: that whole entry wins; the id entry's temperature and reasoning are NOT sent (§11.1)
    (ID_ENTRY + PID_ENTRY + OTHER_ENTRY,
     {**TEST_PARAMS, "max_output_tokens": 200}),
    # only the id entry: it is merged shallowly, so its reasoning replaces the test's (not deep-merged)
    (ID_ENTRY + OTHER_ENTRY,
     {"reasoning": {"effort": "low"}, "max_output_tokens": 100, "temperature": 0.2, "truncation": "auto", "top_p": 0.9}),
    # no entry for this provider or id: the test's params as given
    (OTHER_ENTRY, TEST_PARAMS),
])
def test_model_params_precedence_shallow(tmp_path, entries, want):
    """attack 13 / §11.1: one entry per run (provider:id if present, else id), shallow-merged over the test's params;
    entries never combine."""
    case = stage(tmp_path, live_doc("model params", params=dict(TEST_PARAMS)),
                 files={"botcage.yaml": PRICING + "model_params:\n" + entries})
    with PathStub() as stub:
        res, _, _ = run(case, ["check", "test.botcage.yaml"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    b = reqs[0]["body"]
    sent = {k: b[k] for k in ("reasoning", "max_output_tokens", "temperature", "truncation", "top_p",
                              "reasoning_effort") if k in b}
    assert sent == want, f"[MISMATCH] merged params sent {sent}, want {want} (§11.1)"


def test_cross_provider_compare_with_model_params(tmp_path):
    """attack 13 and §4: openai_chat:<id> against openai_responses:<id>; each side gets its own model_params;
    the columns keep both prefixes (the names would read the same); the strict note is in the header."""
    bc = PRICING + ("model_params:\n"
                    '  "openai_chat:m-live": {reasoning_effort: none}\n'
                    '  "openai_responses:m-live": {reasoning: {effort: low}}\n')
    case = stage(tmp_path, QC.cmp_doc("xprov"), files={"botcage.yaml": bc})
    with PathStub() as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "openai_chat:m-live",
                                    "--model", "openai_responses:m-live", "--repeat", "2", "--max-cost-usd", "5"],
                             env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    chat = [r for r in reqs if r["path"].endswith("/chat/completions")]
    resp = [r for r in reqs if r["path"].endswith("/responses")]
    assert len(chat) == 4 and len(resp) == 2, (len(chat), len(resp))
    assert all(r["body"].get("reasoning_effort") == "none" and "reasoning" not in r["body"] for r in chat)
    assert all(r["body"].get("reasoning") == {"effort": "low"} and "reasoning_effort" not in r["body"] for r in resp)
    for r in resp:
        assert_stateless(r)
        assert all(t.get("type") == "function" and "name" in t and "function" not in t for t in r["body"]["tools"]), \
            "tools converted to Responses format"
    assert "A: openai_chat:m-live · B: openai_responses:m-live · K=2 · A/A on" in res.stdout, res.stdout
    body_txt = res.stdout.replace("A: openai_chat:m-live · B: openai_responses:m-live · K=2 · A/A on", "")
    assert "openai_chat:m-live again" in body_txt and "openai_responses:m-live" in body_txt, body_txt
    assert STRICT_NOTE in res.stdout, "[MISMATCH] the strict note when one side is openai_responses (§4)"
    assert report["sides"] == {"A": "openai_chat:m-live", "B": "openai_responses:m-live"}


def test_compare_prefix_stripped_in_columns(tmp_path):
    """§4: openai_responses: is a provider prefix (0.2 §9.2) and columns strip it (0.2 §11.4)."""
    case = stage(tmp_path, QC.cmp_doc("strip"), files={"botcage.yaml": PRICING})
    with PathStub() as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "openai_responses:m-live",
                                    "--model", "m-other", "--repeat", "2", "--max-cost-usd", "5"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert sum(r["path"].endswith("/responses") for r in reqs) == 4, "A and A′ go to /responses"
    assert all(r["body"]["model"] == "m-live" for r in reqs if r["path"].endswith("/responses"))
    header = "A: openai_responses:m-live · B: m-other · K=2 · A/A on"
    assert header in res.stdout, res.stdout
    rest = res.stdout.replace(header, "")
    assert "m-live again" in rest and "openai_responses:" not in rest, f"[MISMATCH] column names\n{rest}"
    assert STRICT_NOTE in res.stdout


def test_compare_both_responses_has_no_strict_note(tmp_path):
    """§10.4: the strict note appears only when exactly one side is openai_responses."""
    case = stage(tmp_path, QC.cmp_doc("both resp"), files={"botcage.yaml": PRICING})
    with PathStub() as stub:
        res, _, _ = run(case, ["compare", "test.botcage.yaml", "--model", "openai_responses:m-live",
                               "--model", "openai_responses:m-other", "--repeat", "2", "--max-cost-usd", "5"], env(stub))
    assert res.exit == 0, explain(res)
    assert STRICT_NOTE not in res.stdout + res.stderr, "[MISMATCH] both sides are Responses: no strict note"


def test_compare_chat_only_has_no_strict_note(tmp_path):
    """§4: the strict header line appears only when one side is openai_responses."""
    case = stage(tmp_path, QC.cmp_doc("no note"), files={"botcage.yaml": PRICING})
    with PathStub() as stub:
        res, _, _ = run(case, ["compare", "test.botcage.yaml", "--model", "m-live", "--model", "m-other",
                               "--repeat", "2", "--max-cost-usd", "5"], env(stub))
    assert res.exit == 0, explain(res)
    assert STRICT_NOTE not in res.stdout + res.stderr


def test_prompt_axis_goes_into_instructions(tmp_path):
    """attack 14: --prompt sends each side's prompt as `instructions`, never as an input item."""
    doc = QC.cmp_doc("prompts", model="m-live", provider="openai_responses")
    case = stage(tmp_path, doc, files={"botcage.yaml": PRICING, "p1.md": "PROMPT ONE\n", "p2.md": "PROMPT TWO\n"})
    with PathStub() as stub:
        res, _, _ = run(case, ["compare", "test.botcage.yaml", "--prompt", "p1.md", "--prompt", "p2.md",
                               "--repeat", "2", "--max-cost-usd", "5"], env(stub))
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert all(r["path"].endswith("/responses") for r in reqs)
    assert [r["body"]["instructions"].strip() for r in reqs] == ["PROMPT ONE", "PROMPT TWO", "PROMPT ONE"] * 2
    for r in reqs:
        assert not any(it.get("role") in ("system", "developer") for it in r["body"]["input"])
    assert STRICT_NOTE not in res.stdout, "[MISMATCH] both sides are openai_responses: no strict note (§10.4)"


# ================================================================ §7 fixes (attack 17)


@pytest.mark.parametrize("cap,shown", [("0.004", "$0.004"), ("1.005", "$1.005"), ("0.015", "$0.015"),
                                       ("2.5", "$2.50"), ("0.01", "$0.01"), ("3", "$3.00"), ("100", "$100.00")])
def test_cap_shown_as_typed_when_rounding_changes_it(tmp_path, cap, shown):
    """attack 17 / §7.1: the plan line uses :g when 2-decimal rounding would change the cap, else 2 decimals."""
    assert format(float(cap), "g") == shown[1:] or f"{float(cap):.2f}" == shown[1:]  # QA's own arithmetic
    case = stage(tmp_path, QC.cmp_doc("cap"), files={"botcage.yaml": PRICING, "a.json": [QC.good().steps_list()]})
    with PathStub() as stub:
        res, _, _ = run(case, ["compare", "test.botcage.yaml", "--model", "scripted:a.json", "--model", "m-live",
                               "--repeat", "2", "--max-cost-usd", cap], env(stub))
    assert f"Spend stops at {shown} (--max-cost-usd)." in res.stderr, f"[MISMATCH] cap {cap}\n{res.stderr}"


def _block(text, start, stop_names):
    i = text.index(start)
    j = min([text.index(s, i + 1) for s in stop_names if s in text[i + 1:]] + [len(text)])
    return text[i:j]


def test_side_skipped_entirely_per_test(tmp_path):
    """attack 17 / §7.2: B's first run gets a 400, so B is skipped entirely in the second test. There the text drops
    B from rate lines and doesn't list an outcome row whose only difference is B; Markdown shows `skipped`; JSON keeps
    the zeros (§11.2: Markdown keeps the outcome row, with `skipped` in B's cell).
    In the first test, B has one errored run, so it isn't skipped entirely and keeps its rates."""
    docs = {"a.botcage.yaml": QC.cmp_doc("first test"), "b.botcage.yaml": QC.cmp_doc("second test")}
    case = stage(tmp_path, docs, files={"botcage.yaml": PRICING,
                                        "sa/first-test.json": [QC.good().steps_list()],
                                        "sa/second-test.json": [QC.good().steps_list()]})
    with PathStub(fail_first=("/chat/completions", 400, {"error": {"message": "model not found"}})) as stub:
        res, report, _ = run(case, ["compare", ".", "--model", "scripted:sa", "--model", "m-live", "--repeat", "2",
                                    "--max-cost-usd", "5", "--markdown", "o.md"], env(stub))
    assert res.exit == 2, explain(res)
    t1 = _block(res.stdout, "first test", ["second test"])
    t2 = _block(res.stdout, "second test", ["\ntokens "])
    assert re.search(r"m-live \d+/1\b", t1), f"[MISMATCH] B keeps its rates in the first test\n{t1}"
    rate_lines = [ln for ln in t2.splitlines() if re.search(r"\b\d+/\d+\b", ln)]
    assert not any("m-live" in ln for ln in rate_lines), f"[MISMATCH] the skipped side is still in a rate line\n{t2}"
    assert "0/0" not in t2, f"[MISMATCH] 0/0 shown for the skipped side\n{t2}"
    assert not re.search(r"(?m)^\s*outcome: completed:", t2), f"[MISMATCH] an outcome row that differs only by B\n{t2}"
    md = (case / "o.md").read_text(encoding="utf-8")
    md2 = md[md.index("### second test"):]
    assert "0/0" not in md2, "[MISMATCH] Markdown shows 0/0 for the skipped side"
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in md2.splitlines() if ln.startswith("|")]
    header = next(r for r in rows if r and r[0] == "Feature")
    oc_rows = [r for r in rows if r and r[0] == "outcome: completed"]
    assert oc_rows, f"[MISMATCH] §11.2: Markdown keeps every outcome row, the skipped side's too\n{md2[:1500]}"
    assert oc_rows[0][header.index("m-live")] == "skipped", \
        f"[MISMATCH] §11.2: B's cell in the outcome row shows `skipped`: {oc_rows[0]}"
    t = report["tests"][1]
    assert t["outcomes"]["B"]["skipped"] == 2 and t["outcomes"]["B"]["completed"] == 0
    oc = [f for f in t["features"] if f["feature"] == "outcome: completed"]
    assert oc and oc[0]["b"] == 0 and oc[0]["n_b"] == 0, "[MISMATCH] JSON keeps the zeros"
