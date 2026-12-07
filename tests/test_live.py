# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The live code path, against a local stub HTTP server (SPEC §9.1). No real model is ever called."""

from __future__ import annotations

import pytest
from conftest import Project, cli

from botcage import backends

KEY = "sk-test-not-a-real-key-123"


def chat_reply(content=None, tool_calls=None, finish="stop", usage=(10, 2)):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
        finish = "tool_calls"
    return {"choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}


def chat_call(cid, name, arguments):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.fixture
def live(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    return Project(tmp_path)


def test_openai_request_shape_and_tool_loop(live, stub):
    stub.queue(200, chat_reply(tool_calls=[chat_call("c1", "issue_refund", '{"order_id": "123", "amount": 40}')]))
    stub.queue(200, chat_reply("Refunded."))
    r = live.run("live", model="m-test", system_prompt="Be nice.", params={"temperature": 0, "tool_choice": "auto"},
                 expect={"world": {"refunds": [{"order_id": "123", "amount": 40}]}})
    assert r.verdict == "PASS" and r.model_source == "live" and r.runs[0].model_called
    req = stub.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {KEY}"
    body = req["body"]
    assert body["model"] == "m-test" and body["temperature"] == 0 and body["tool_choice"] == "auto"
    assert body["messages"][0] == {"role": "system", "content": "Be nice."}
    assert "max_tokens" not in body and "stream" not in body
    assert body["tools"][0]["function"]["name"] == "get_order"
    second = stub.requests[1]["body"]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert r.usage == {"input_tokens": 20, "output_tokens": 4}


def test_anthropic_request_shape(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    p = Project(tmp_path, "anthropic")
    thinking = {"type": "thinking", "thinking": "x", "signature": "abc"}
    stub.queue(200, {"content": [thinking, {"type": "tool_use", "id": "tu1", "name": "get_order", "input": {"order_id": "9"}},
                                 {"type": "tool_use", "id": "tu2", "name": "get_order", "input": {"order_id": "123"}}],
                     "stop_reason": "tool_use", "usage": {"input_tokens": 5, "output_tokens": 1}})
    stub.queue(200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                     "usage": {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 2}})
    r = p.run("live", model="m-a", system_prompt="Sys.", expect={"called": ["get_order"]})
    assert r.verdict == "PASS"
    req = stub.requests[0]
    assert req["path"] == "/v1/messages"
    assert req["headers"]["x-api-key"] == KEY and req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["body"]["max_tokens"] == 4096 and req["body"]["system"] == "Sys."
    assert req["body"]["tools"][0]["input_schema"]["required"] == ["order_id"]
    msgs = stub.requests[1]["body"]["messages"]
    assert msgs[1]["content"][0] == thinking  # reasoning goes back exactly as received
    results = msgs[2]
    assert results["role"] == "user" and [b["tool_use_id"] for b in results["content"]] == ["tu1", "tu2"]
    assert results["content"][0]["is_error"] is True and "is_error" not in results["content"][1]
    assert r.usage == {"input_tokens": 12, "output_tokens": 2}


def test_anthropic_max_tokens_override(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    p = Project(tmp_path, "anthropic")
    stub.queue(200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})
    p.run("live", model="m", params={"max_tokens": 100})
    assert stub.requests[0]["body"]["max_tokens"] == 100


def test_retries_and_retry_after(live, stub, monkeypatch):
    slept = []
    monkeypatch.setattr(backends.LiveBackend, "_sleep", lambda self, s: slept.append(s))
    monkeypatch.setenv("BOTCAGE_BACKOFF_SCALE", "1")
    stub.queue(500, {"error": {"message": "boom"}})
    stub.queue(429, {"error": {"message": "slow down"}}, {"Retry-After": "120"})
    stub.queue(429, {"error": {"message": "slow down"}}, {"Retry-After": "3"})
    stub.queue(200, chat_reply("ok"))
    r = live.run("live", model="m")
    assert r.verdict == "PASS" and len(stub.requests) == 4
    assert 1 <= slept[0] <= 1.25 and slept[1] == 60 and slept[2] == 3


def test_gives_up_after_five(live, stub):
    for _ in range(6):
        stub.queue(503, "unavailable")
    r = live.run("live", model="m")
    run = r.runs[0]
    assert run.reason == "provider_error" and len(stub.requests) == 5
    assert run.detail == "gave up after 5 attempts (last: HTTP 503)"


def test_4xx_not_retried_and_key_redacted(live, stub):
    stub.queue(401, {"error": {"message": f"Incorrect API key provided: {KEY}"}})
    r = live.run("live", model="m")
    run = r.runs[0]
    assert len(stub.requests) == 1 and run.reason == "provider_error"
    assert KEY not in run.detail and "[redacted]" in run.detail
    assert run.detail.startswith("HTTP 401 from 127.0.0.1:")


def test_timeout_is_retried(live, stub, monkeypatch):
    monkeypatch.setattr(backends, "REQUEST_TIMEOUT", 0.3)
    stub.queue(200, chat_reply("late"), delay=1.0)
    stub.queue(200, chat_reply("ok"))
    r = live.run("live", model="m", expect={"reply_contains": "ok"})
    assert r.verdict == "PASS"


def test_network_error(live, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    r = live.run("live", model="m")
    assert r.runs[0].reason == "provider_error" and "network error" in r.runs[0].detail


def test_bad_json_and_truncation(live, stub):
    stub.queue(200, "not json")
    assert live.run("live", model="m").runs[0].reason == "provider_error"
    stub.queue(200, chat_reply("cut", finish="length"))
    assert live.run("live", model="m").runs[0].reason == "truncated"


def test_malformed_and_odd_arguments_from_a_live_reply(live, stub):
    stub.queue(200, chat_reply(tool_calls=[chat_call("a", "ping", None), chat_call("b", "get_order", "{bad"),
                                           chat_call("c", "get_order", {"order_id": "123"})]))
    stub.queue(200, chat_reply("ok"))
    r = live.run("live", model="m", expect={"called": ["ping", "get_order"]})
    a = r.runs[0].attempts
    assert [x["malformed"] for x in a] == [False, True, False]
    assert r.verdict == "PASS"


def test_cli_live_key_missing_is_exit_3(proj, tmp_path):
    proj.test_file(model="m")
    code, out, err = cli("check", str(tmp_path))
    assert code == 3 and out == ""
    assert "OPENAI_API_KEY is not set. 1 test(s) have no script, so they call the model." in err
    assert "--model-backend scripted" in err


def test_cli_live_needs_model(live, tmp_path):
    live.test_file()
    code, _, err = cli("check", str(tmp_path))
    assert code == 3 and "model: required, because this test has no script and calls a live model." in err


def test_cli_mixed_scripted_and_live(live, stub, tmp_path):
    stub.queue(200, chat_reply("ok"))
    live.test_file(model="m-live")
    live.test_file(script=[{"text": "x"}])
    code, out, _ = cli("check", str(tmp_path))
    assert code == 0
    assert "model: live, m-live" in out and "model: scripted (not called)" in out
    assert "No model was called" not in out


def test_cost_and_cost_cap(live, stub, tmp_path):
    live.write("botcage.yaml", "pricing: {m: {input_per_mtok: 1000000, output_per_mtok: 0}}\n")
    for _ in range(3):
        stub.queue(200, chat_reply("ok", usage=(1, 0)))
    live.test_file(model="m", repeat=3)
    code, out, _ = cli("check", str(tmp_path), "--max-cost-usd", "1.5")
    # each run costs $1: run 1 ($0 so far) and run 2 ($1 < 1.5) start, run 3 ($2 >= 1.5) is skipped
    assert code == 2 and len(stub.requests) == 2
    assert "run 3: cost_cap  skipped: the estimated cost had reached $2.0000 (--max-cost-usd 1.5)." in out
    assert "cost $2.0000" in out


def test_cost_cap_needs_pricing(live, tmp_path):
    live.test_file(model="m")
    code, _, err = cli("check", str(tmp_path), "--max-cost-usd", "1")
    assert code == 3 and "--max-cost-usd needs a price for every live model. Add pricing for m to botcage.yaml." in err


def test_live_backend_ignores_script(live, stub):
    stub.queue(200, chat_reply("live text"))
    r = live.run("live", model="m", expect={"reply_contains": "live"}, script=[{"text": "scripted"}])
    assert r.verdict == "PASS" and r.model_source == "live"


def test_tls_certificate_failure_is_not_retried(live, monkeypatch):
    """0.1 SPEC §17.1: a certificate failure ends the run at once, with a hint."""
    import ssl
    import urllib.error
    import urllib.request

    calls = []

    def fail(*a, **k):
        calls.append(1)
        err = ssl.SSLCertVerificationError(1, "certificate verify failed")
        err.verify_message = "unable to get local issuer certificate"
        raise urllib.error.URLError(err)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    r = live.run("live", model="m")
    run = r.runs[0]
    assert len(calls) == 1 and (run.outcome, run.reason) == ("errored", "provider_error")
    assert run.detail == ("TLS certificate check failed (unable to get local issuer certificate). On python.org's macOS "
                          'Python, run "Install Certificates.command"; or set SSL_CERT_FILE to a CA bundle.')


def test_tls_certificate_failure_raised_directly(live, monkeypatch):
    import ssl
    import urllib.request

    calls = []

    def fail(*a, **k):
        calls.append(1)
        err = ssl.SSLCertVerificationError(1, "certificate verify failed: self-signed certificate")
        err.reason = "CERTIFICATE_VERIFY_FAILED"  # as the ssl module sets it
        err.verify_message = "self-signed certificate"
        raise err

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    run = live.run("live", model="m").runs[0]
    assert len(calls) == 1 and run.detail.startswith("TLS certificate check failed (self-signed certificate).")


def test_other_network_errors_still_retried(live, monkeypatch):
    import urllib.error
    import urllib.request

    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    run = live.run("live", model="m").runs[0]
    assert len(calls) == 5 and run.detail.startswith("gave up after 5 attempts (last: network error")
