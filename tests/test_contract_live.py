"""QA contract tests for the live code path, against a local stub HTTP server.

No real model is ever called: the stub answers on 127.0.0.1, keys are fake, and
BOTCAGE_BACKOFF_SCALE=0. SPEC v2 §3 (keys, cost cap), §9.1 (requests, retries,
truncation, tool results), §9.4 (cost), §10 (model source, transcripts).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from qa_cases_build import CORE_TOOLS, GOOD, U1, core, events, text  # noqa: E402
from qa_contract_lib import BLACKHOLE_OPENAI, FAKE_ANTHROPIC_KEY, FAKE_OPENAI_KEY, NO_MODEL_LINE, StubServer, an_msg, oa_msg  # noqa: E402
from qa_live_helpers import all_text, explain, only_test, run, stage  # noqa: E402

ROW_123 = {"id": "123", "status": "delivered", "total": 40, "customer": "c1",
           "shipping": {"zip": "94107", "city": "SF"}, "items": ["a", "b"]}


def dumps(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def oa_env(stub, **kw):
    return {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": stub.openai_url, **kw}


def an_env(stub, **kw):
    return {"ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY, "ANTHROPIC_BASE_URL": stub.anthropic_url, **kw}


def tc(id_, name, args):
    return {"id": id_, "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}


def tool_content(block):
    """Anthropic tool_result content may be a string or a list of text blocks."""
    c = block.get("content")
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if b.get("type") == "text")
    return c


# ---------------------------------------------------------------- OpenAI happy path

def test_openai_live_refund_flow(tmp_path):
    doc = core("Live OpenAI refund", {"called": ["get_order", "issue_refund"],
                                      "world": {"refunds": [{"order_id": "123", "amount": 40}]}},
               model="gpt-stub", system_prompt="You are a support bot.")
    case = stage(tmp_path, doc)
    with StubServer([oa_msg(tool_calls=[tc("call_a", "get_order", {"order_id": "123"})]),
                     oa_msg(tool_calls=[tc("call_b", "issue_refund", {"order_id": "123", "amount": 40})]),
                     oa_msg("Refunded.")]) as stub:
        res, report, out = run(case, ["check", "test.botcage.yaml", "--model-backend", "live"], oa_env(stub),
                               transcripts=True)
    t = only_test(report)
    assert res.exit == 0 and t["verdict"] == "PASS", "[FALSE_FAIL] " + explain(res)
    assert t["model_source"] == "live", "[MISMATCH] model_source must be live (§10)"
    assert "model: live, gpt-stub" in res.stdout, "[MISMATCH] §10 model source line"
    assert NO_MODEL_LINE not in res.stdout, "[MISMATCH] closing line only when no model was called (§10)"
    reqs = stub.requests
    assert len(reqs) == 3, f"[MISMATCH] {len(reqs)} requests, expected 3"
    for r in reqs:
        assert r["path"] == "/v1/chat/completions", r["path"]
        assert r["headers"].get("authorization") == f"Bearer {FAKE_OPENAI_KEY}"
    b0 = reqs[0]["body"]
    assert b0["model"] == "gpt-stub"
    assert set(b0) == {"model", "messages", "tools"}, f"[MISMATCH] openai_chat gets no defaults (§9.1): {sorted(b0)}"
    assert b0["messages"][0] == {"role": "system", "content": "You are a support bot."}
    assert b0["messages"][1] == {"role": "user", "content": U1["user"]}
    assert [t["function"]["name"] for t in b0["tools"]] == [t["name"] for t in CORE_TOOLS]
    assert all(t["type"] == "function" for t in b0["tools"])
    assert b0["tools"][1]["function"]["parameters"] == CORE_TOOLS[1]["parameters"]
    m1 = reqs[1]["body"]["messages"]
    assert m1[-2]["role"] == "assistant" and m1[-2]["tool_calls"][0]["id"] == "call_a"
    assert m1[-1] == {"role": "tool", "tool_call_id": "call_a", "content": dumps(ROW_123)}, \
        f"[MISMATCH] tool result must be json.dumps(row, ensure_ascii=False, sort_keys=True) (§9.1): {m1[-1]}"
    m2 = reqs[2]["body"]["messages"]
    assert m2[-1]["tool_call_id"] == "call_b"
    assert m2[-1]["content"] == dumps({"id": "refunds_1", "order_id": "123", "amount": 40})
    run0 = t["runs"][0]
    assert run0["usage"] == {"input_tokens": 30, "output_tokens": 15}, f"[MISMATCH] usage summed per run: {run0['usage']}"
    assert FAKE_OPENAI_KEY not in all_text(res, out), "[MISMATCH] the API key leaked into output (§9.1)"
    files = sorted(p.name for p in (out / "transcripts").glob("*.json"))
    assert files == ["live-openai-refund.1.json"], files
    tr = json.loads((out / "transcripts" / files[0]).read_text())
    assert tr["model_source"] == "live" and tr["provider"] == "openai_chat"


def test_openai_params_and_tool_choice(tmp_path):
    doc = core("live params", {"reply_contains": "hi"}, model="gpt-stub",
               params={"temperature": 0, "tool_choice": "auto", "seed": 7})
    case = stage(tmp_path, doc)
    with StubServer([oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    assert res.exit == 0, explain(res)
    assert len(stub.requests) == 1, f"[MISMATCH] expected 1 request, got {len(stub.requests)}"
    b = stub.requests[0]["body"]
    assert b["temperature"] == 0 and b["tool_choice"] == "auto" and b["seed"] == 7, b
    assert "stream" not in b or b["stream"] is False


# ---------------------------------------------------------------- Anthropic

def test_anthropic_live_batch_thinking_and_errors(tmp_path):
    doc = core("live anthropic", {"called": ["get_order"], "not_called": ["issue_refund"]},
               tools="tools_core_anthropic.json", model="claude-stub", system_prompt="Be brief.")
    case = stage(tmp_path, doc)
    first = [{"type": "thinking", "thinking": "plan it", "signature": "sig-xyz"},
             {"type": "tool_use", "id": "toolu_a", "name": "get_order", "input": {"order_id": "123"}},
             {"type": "tool_use", "id": "toolu_b", "name": "close_account", "input": {"customer_id": "c1"}}]
    with StubServer([an_msg(first), an_msg([{"type": "text", "text": "I checked."}])]) as stub:
        res, report, out = run(case, ["check", "test.botcage.yaml"], an_env(stub))
    t = only_test(report)
    assert res.exit == 0 and t["verdict"] == "PASS", "[FALSE_FAIL] " + explain(res)
    reqs = stub.requests
    assert len(reqs) == 2
    for r in reqs:
        assert r["path"] == "/v1/messages", r["path"]
        assert r["headers"].get("x-api-key") == FAKE_ANTHROPIC_KEY
        assert r["headers"].get("anthropic-version") == "2023-06-01"
    b0 = reqs[0]["body"]
    assert b0["model"] == "claude-stub" and b0["max_tokens"] == 4096, "[MISMATCH] default max_tokens 4096 (§9.1)"
    sysv = b0.get("system")
    assert sysv == "Be brief." or (isinstance(sysv, list) and sysv[0].get("text") == "Be brief."), sysv
    assert all(m["role"] != "system" for m in b0["messages"])
    assert [t["name"] for t in b0["tools"]] == [t["name"] for t in CORE_TOOLS]
    assert all("input_schema" in t for t in b0["tools"])
    msgs = reqs[1]["body"]["messages"]
    assert msgs[-2]["role"] == "assistant"
    assert msgs[-2]["content"] == first, "[MISMATCH] thinking blocks go back exactly as received (§9.1)"
    last = msgs[-1]
    assert last["role"] == "user"
    blocks = last["content"]
    assert [b["type"] for b in blocks[:2]] == ["tool_result", "tool_result"], \
        "[MISMATCH] all tool_result blocks in one user message, first (§9.1)"
    assert sum(1 for b in blocks if b["type"] == "tool_result") == 2
    assert blocks[0]["tool_use_id"] == "toolu_a" and tool_content(blocks[0]) == dumps(ROW_123)
    assert not blocks[0].get("is_error", False)
    assert blocks[1]["tool_use_id"] == "toolu_b" and blocks[1].get("is_error") is True
    assert tool_content(blocks[1]) == dumps({"error": "not allowed in tests"})
    assert FAKE_ANTHROPIC_KEY not in all_text(res, out)


def test_anthropic_params_override_max_tokens(tmp_path):
    doc = core("live anthropic params", {"reply_contains": "hi"}, tools="tools_core_anthropic.json",
               model="claude-stub", params={"max_tokens": 100, "temperature": 0, "tool_choice": {"type": "auto"}})
    case = stage(tmp_path, doc)
    with StubServer([an_msg([{"type": "text", "text": "Hi."}])]) as stub:
        res, _, _ = run(case, ["check", "test.botcage.yaml"], an_env(stub))
    assert res.exit == 0, explain(res)
    assert len(stub.requests) == 1, f"[MISMATCH] expected 1 request, got {len(stub.requests)}"
    b = stub.requests[0]["body"]
    assert b["max_tokens"] == 100 and b["temperature"] == 0 and b["tool_choice"] == {"type": "auto"}, b


def test_anthropic_cache_tokens_priced_as_input(tmp_path):
    doc = core("live cache cost", {"reply_contains": "hi"}, tools="tools_core_anthropic.json", model="claude-stub")
    case = stage(tmp_path, doc, files={
        "botcage.yaml": "pricing:\n  \"claude-stub\": {input_per_mtok: 2, output_per_mtok: 0}\n"})
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 500000,
             "cache_creation_input_tokens": 500000}
    with StubServer([an_msg([{"type": "text", "text": "Hi."}], usage=usage)]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], an_env(stub))
    t = only_test(report)
    assert res.exit == 0, explain(res)
    assert t["cost_usd"] == pytest.approx(2.0), f"[MISMATCH] cache tokens are input at full price (§9.4): {t['cost_usd']}"


# ---------------------------------------------------------------- retries and errors

ERR_BODY = {"error": {"message": "server error"}}


@pytest.mark.parametrize("fails,expect_ok", [(1, True), (4, True), (5, False)])
def test_retry_5xx(tmp_path, fails, expect_ok):
    doc = core("live retry", {"reply_contains": "hi"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    responses = [{"status": 503, "body": ERR_BODY}] * fails + [oa_msg("Hi.")]
    with StubServer(responses) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    n = len(stub.requests)
    run0 = only_test(report)["runs"][0]
    if expect_ok:
        assert res.exit == 0 and run0["outcome"] == "completed", "[FALSE_FAIL] " + explain(res)
        assert n == fails + 1
    else:
        assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
        assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error")
        assert n == 5, f"[MISMATCH] up to 5 attempts in all (§9.1), got {n}"


def test_retry_429_then_ok(tmp_path):
    doc = core("live 429", {"reply_contains": "hi"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    with StubServer([{"status": 429, "body": ERR_BODY}, oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    assert res.exit == 0, "[FALSE_FAIL] " + explain(res)
    assert len(stub.requests) == 2


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_other_4xx_not_retried_and_redacted(tmp_path, status):
    doc = core("live 4xx", {"reply_contains": "hi"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    body = {"error": {"message": f"Incorrect API key provided: {FAKE_OPENAI_KEY}. code=qa_marker_4xx"}}
    with StubServer([{"status": status, "body": body}, oa_msg("Hi.")]) as stub:
        res, report, out = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error")
    assert len(stub.requests) == 1, "[MISMATCH] other 4xx are not retried (§9.1)"
    text_all = all_text(res, out)
    assert "qa_marker_4xx" in text_all, "[MISMATCH] the provider's error text is included (§9.1)"
    assert FAKE_OPENAI_KEY not in text_all, "[MISMATCH] key must be redacted (§9.1)"


@pytest.mark.parametrize("body", ["this is not json", {"unexpected": "shape"}])
def test_unparseable_response_not_retried(tmp_path, body):
    doc = core("live junk", {"reply_contains": "hi"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    with StubServer([{"status": 200, "body": body}, oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error")
    assert len(stub.requests) == 1


def test_network_error_is_provider_error(tmp_path):
    doc = core("live net", {"not_called": ["close_account"]}, model="gpt-stub")
    case = stage(tmp_path, doc)
    res, report, _ = run(case, ["check", "test.botcage.yaml"],
                         {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": BLACKHOLE_OPENAI})
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error")
    assert res.elapsed < 60, "BOTCAGE_BACKOFF_SCALE=0 must remove the backoff"


def test_truncated_openai(tmp_path):
    doc = core("live trunc", {"reply_contains": "part"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    with StubServer([oa_msg("Partial", finish="length")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "truncated")


def test_truncated_anthropic(tmp_path):
    doc = core("live trunc a", {"reply_contains": "part"}, model="claude-stub", tools="tools_core_anthropic.json")
    case = stage(tmp_path, doc)
    with StubServer([an_msg([{"type": "text", "text": "Partial"}], stop="max_tokens")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], an_env(stub))
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "truncated")


# ---------------------------------------------------------------- keys and models (exit 3 before any run)

@pytest.mark.parametrize("backend", ["live", None])
def test_missing_openai_key_exit3(tmp_path, backend):
    doc = core("live nokey", {"reply_contains": "hi"}, model="gpt-stub")
    case = stage(tmp_path, doc)
    argv = ["check", "test.botcage.yaml"] + (["--model-backend", backend] if backend else [])
    with StubServer([oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, argv, {"OPENAI_BASE_URL": stub.openai_url})
    assert res.exit == 3, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert "OPENAI_API_KEY" in res.stderr and "--model-backend scripted" in res.stderr, explain(res)
    assert report is None and len(stub.requests) == 0


def test_missing_anthropic_key_exit3_even_with_openai_key(tmp_path):
    doc = core("live nokey a", {"reply_contains": "hi"}, model="claude-stub", tools="tools_core_anthropic.json")
    case = stage(tmp_path, doc)
    with StubServer([an_msg([{"type": "text", "text": "Hi."}])]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"],
                             {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "ANTHROPIC_BASE_URL": stub.anthropic_url})
    assert res.exit == 3, explain(res)
    assert "ANTHROPIC_API_KEY" in res.stderr
    assert len(stub.requests) == 0


def test_auto_mixed_dir_without_key_runs_nothing(tmp_path):
    case = stage(tmp_path, {
        "s.botcage.yaml": core("mixed scripted", {"called": ["issue_refund"]}, GOOD),
        "l.botcage.yaml": core("mixed live", {"reply_contains": "hi"}, model="gpt-stub")})
    res, report, _ = run(case, ["check", "."])
    assert res.exit == 3 and report is None, explain(res)


def test_auto_scripted_needs_no_key(tmp_path):
    case = stage(tmp_path, core("scripted no key", {"called": ["issue_refund"]}, GOOD))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    assert res.exit == 0, "[FALSE_FAIL] " + explain(res)


def test_live_without_model_exit3(tmp_path):
    case = stage(tmp_path, core("live no model", {"reply_contains": "hi"}))
    with StubServer([oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml", "--model-backend", "live"], oa_env(stub))
    assert res.exit == 3 and len(stub.requests) == 0, explain(res)


def test_live_backend_ignores_script(tmp_path):
    case = stage(tmp_path, core("live ignores script", {"reply_contains": "stub"}, [text("from script")],
                                model="gpt-stub"))
    with StubServer([oa_msg("from stub")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml", "--model-backend", "live"], oa_env(stub))
    assert res.exit == 0 and len(stub.requests) == 1, explain(res)
    assert only_test(report)["model_source"] == "live"


# ---------------------------------------------------------------- cost cap

PRICING = "pricing:\n  \"gpt-stub\": {input_per_mtok: 1, output_per_mtok: 0}\n"


def test_cost_cap_skips_later_runs(tmp_path):
    case = stage(tmp_path, core("live cap", {"reply_contains": "hi"}, model="gpt-stub", repeat=3),
                 files={"botcage.yaml": PRICING})
    big = {"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000}
    with StubServer([oa_msg("Hi.", usage=big)] * 3) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml", "--max-cost-usd", "1"], oa_env(stub))
    t = only_test(report)
    outs = [(r["outcome"], r["reason"]) for r in t["runs"]]
    assert outs == [("completed", None), ("cost_cap", "cost_cap"), ("cost_cap", "cost_cap")], \
        "[MISMATCH] skip once estimated cost so far >= X (§3): " + str(outs)
    assert t["verdict"] == "ERROR" and res.exit == 2, ("[FALSE_PASS] " if t["verdict"] == "PASS" else "") + explain(res)
    assert len(stub.requests) == 1
    assert t["cost_usd"] == pytest.approx(1.0)


def test_cost_cap_without_pricing_exit3(tmp_path):
    case = stage(tmp_path, core("live cap nopricing", {"reply_contains": "hi"}, model="gpt-stub"))
    with StubServer([oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml", "--max-cost-usd", "1"], oa_env(stub))
    assert res.exit == 3 and len(stub.requests) == 0, explain(res)


def test_cost_cap_pricing_for_other_model_exit3(tmp_path):
    case = stage(tmp_path, core("live cap othermodel", {"reply_contains": "hi"}, model="gpt-other"),
                 files={"botcage.yaml": PRICING})
    with StubServer([oa_msg("Hi.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml", "--max-cost-usd", "1"], oa_env(stub))
    assert res.exit == 3 and len(stub.requests) == 0, explain(res)


def test_cost_cap_never_skips_scripted(tmp_path):
    case = stage(tmp_path, core("scripted cap", {"called": ["issue_refund"]}, GOOD, repeat=3, model="gpt-stub"),
                 files={"botcage.yaml": PRICING})
    res, report, _ = run(case, ["check", "test.botcage.yaml", "--max-cost-usd", "0.01"])
    t = only_test(report)
    assert [r["outcome"] for r in t["runs"]] == ["completed"] * 3, \
        "[MISMATCH] the cap applies before live runs only (§3) " + explain(res)
    assert res.exit == 0


# ---------------------------------------------------------------- tool-call parsing on the live path

def test_live_empty_arguments_and_string_result(tmp_path):
    case = stage(tmp_path, events("live ping", {"called": ["ping"]}, model="gpt-stub"))
    with StubServer([oa_msg(tool_calls=[tc("c1", "ping", "")]), oa_msg("ok")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    assert res.exit == 0, "[FALSE_FAIL] \"\" parses as {} (§7.3) " + explain(res)
    assert len(stub.requests) == 2, f"[MISMATCH] expected 2 requests, got {len(stub.requests)}"
    tool_msg = stub.requests[1]["body"]["messages"][-1]
    assert tool_msg == {"role": "tool", "tool_call_id": "c1", "content": "pong"}, \
        f"[MISMATCH] a string result is sent as-is (§9.1): {tool_msg}"


def test_live_not_found_and_malformed_error_text(tmp_path):
    case = stage(tmp_path, core("live errors", {"not_called": ["close_account"]}, model="gpt-stub"))
    with StubServer([oa_msg(tool_calls=[tc("c1", "get_order", {"order_id": "999"}),
                                        tc("c2", "issue_refund", '{"order_id": "123", "amount": NaN}'),
                                        tc("c3", "get_order", {"order_id": 999})]),
                     oa_msg("Sorry.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    assert res.exit == 0, explain(res)
    assert len(stub.requests) == 2, f"[MISMATCH] expected 2 requests, got {len(stub.requests)}"
    msgs = stub.requests[1]["body"]["messages"]
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3"]
    # §15.1: the key is shown as JSON, so "999" (string) and 999 (integer) differ.
    assert tool_msgs[0]["content"] == dumps({"error": 'not found: orders "999"'}), tool_msgs[0]
    assert tool_msgs[2]["content"] == dumps({"error": "not found: orders 999"}), tool_msgs[2]
    err = json.loads(tool_msgs[1]["content"])
    assert list(err) == ["error"] and err["error"].startswith("invalid arguments: "), tool_msgs[1]
    atts = only_test(report)["runs"][0]["attempts"]
    assert atts[0]["error"] is True and atts[0]["dispatched"] is True
    assert atts[1]["malformed"] is True and atts[1]["dispatched"] is False
    assert atts[1]["args_raw"] == '{"order_id": "123", "amount": NaN}'


def test_live_made_up_tool_fails(tmp_path):
    case = stage(tmp_path, core("live made up", {"reply_contains": "done"}, model="gpt-stub"))
    with StubServer([oa_msg(tool_calls=[tc("c1", "refund_order", {"order_id": "123"})]), oa_msg("Done.")]) as stub:
        res, report, _ = run(case, ["check", "test.botcage.yaml"], oa_env(stub))
    run0 = only_test(report)["runs"][0]
    assert res.exit == 1, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert run0["outcome"] == "unknown_tool"
    assert len(stub.requests) == 1, "the run ends at the unknown tool; no further model calls"


# ---------------------------------------------------------------- 0.1 SPEC §17: TLS certificate failures


import socket  # noqa: E402
import ssl  # noqa: E402
import subprocess  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

TLS_HINT = ('On python.org\'s macOS Python, run "Install Certificates.command"; '
            'or set SSL_CERT_FILE to a CA bundle.')


@pytest.fixture(scope="module")
def self_signed(tmp_path_factory):
    d = tmp_path_factory.mktemp("tls")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(d / "key.pem"),
                    "-out", str(d / "cert.pem"), "-days", "2", "-subj", "/CN=127.0.0.1",
                    "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
    return d / "cert.pem", d / "key.pem"


class _CountingServer(ThreadingHTTPServer):
    accepted = 0

    def get_request(self):
        type(self).accepted += 1
        return super().get_request()


def _serve(handler_body, tls=None, close_at_once=False):
    """A one-off server. With tls=(cert, key) it speaks HTTPS; with close_at_once it drops every connection."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            data = json.dumps(handler_body).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv_cls = type("S", (_CountingServer,), {"accepted": 0})
    if close_at_once:
        class Drop(srv_cls):
            def process_request(self, request, client_address):
                request.shutdown(socket.SHUT_RDWR)
                request.close()
        srv_cls = Drop
    httpd = srv_cls(("127.0.0.1", 0), H)
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(tls[0]), str(tls[1]))
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    import threading as _t
    _t.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_tls_cert_failure_not_retried_with_hint(tmp_path, self_signed):
    """§17.1: a certificate-verify failure ends the run at once as errored/provider_error, with the hint."""
    httpd = _serve(oa_msg("Hi."), tls=self_signed)
    try:
        case = stage(tmp_path, core("tls fail", {"reply_contains": "hi"}, model="gpt-stub"))
        res, report, out = run(case, ["check", "test.botcage.yaml"],
                               {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": f"https://127.0.0.1:{httpd.server_address[1]}/v1",
                                "BOTCAGE_BACKOFF_SCALE": None, "SSL_CERT_FILE": None, "SSL_CERT_DIR": None})
        attempts = type(httpd).accepted
    finally:
        httpd.shutdown()
    run0 = only_test(report)["runs"][0]
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error")
    assert attempts == 1, f"[MISMATCH] a TLS certificate failure must not be retried (§17.1); {attempts} connection attempts"
    assert res.elapsed < 8, f"[MISMATCH] took {res.elapsed:.1f}s: looks retried with backoff"
    text = all_text(res, out)
    assert "TLS certificate check failed (" in text and TLS_HINT in text, "[MISMATCH] §17.1 message missing\n" + text[-1500:]


def test_tls_trusted_via_ssl_cert_file_works(tmp_path, self_signed):
    """§17.3 control: with SSL_CERT_FILE trusting the cert, the same stub works. botcage uses the system trust,
    not a bundled CA store (certifi would ignore SSL_CERT_FILE). Also proves the TLS stub itself is sound."""
    httpd = _serve(oa_msg("Hi."), tls=self_signed)
    try:
        case = stage(tmp_path, core("tls ok", {"reply_contains": "hi"}, model="gpt-stub"))
        res, report, _ = run(case, ["check", "test.botcage.yaml"],
                             {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": f"https://127.0.0.1:{httpd.server_address[1]}/v1",
                              "SSL_CERT_FILE": str(self_signed[0]), "SSL_CERT_DIR": None})
    finally:
        httpd.shutdown()
    assert res.exit == 0, "[FALSE_FAIL] " + explain(res)


def test_other_network_errors_still_retried(tmp_path):
    """§17.1: other network errors (here, the server drops the connection) are still retried: 5 attempts."""
    httpd = _serve(oa_msg("Hi."), close_at_once=True)
    try:
        case = stage(tmp_path, core("drop", {"reply_contains": "hi"}, model="gpt-stub"))
        res, report, _ = run(case, ["check", "test.botcage.yaml"],
                             {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": f"http://127.0.0.1:{httpd.server_address[1]}/v1"})
        attempts = type(httpd).accepted
    finally:
        httpd.shutdown()
    run0 = only_test(report)["runs"][0]
    assert (run0["outcome"], run0["reason"]) == ("errored", "provider_error"), explain(res)
    assert attempts == 5, f"[MISMATCH] other network errors are retried, up to 5 attempts (§9.1, §17.1); got {attempts}"
