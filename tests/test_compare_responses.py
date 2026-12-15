# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""compare with openai_responses sides, model_params, and the 0.3 §7 fixes. Stub server and scripted only."""

from __future__ import annotations

import json

import pytest
from conftest import Project, cli

from botcage import compare as cm


def chat_reply(tokens=1):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 0}}


def resp_reply(tokens=1, reasoning=3):
    return {"status": "completed",
            "output": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "e"},
                       {"type": "message", "id": "m", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": tokens, "output_tokens": reasoning + 1,
                      "output_tokens_details": {"reasoning_tokens": reasoning}}}


@pytest.fixture
def live(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    p = Project(tmp_path)
    p.write("botcage.yaml", "pricing:\n  gpt-6-luna: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "  m1: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "  m2: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "model_params:\n"
                            "  gpt-6-luna: {reasoning: {effort: low}}\n"
                            '  "openai_chat:gpt-6-luna": {reasoning_effort: none}\n')
    return p


def test_cross_provider_same_model_with_model_params(live, stub, tmp_path):
    for _ in range(2):
        stub.queue(200, chat_reply())
        stub.queue(200, resp_reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.json"
    md = tmp_path / "o.md"
    code, text, err = cli("compare", str(path), "--model", "openai_chat:gpt-6-luna", "--model",
                          "openai_responses:gpt-6-luna", "--repeat", "2", "--no-aa", "--max-cost-usd", "100",
                          "--json", str(out), "--markdown", str(md))
    assert code == 0, err
    assert [r["path"] for r in stub.requests] == ["/v1/chat/completions", "/v1/responses"] * 2
    chat, resp = stub.requests[0]["body"], stub.requests[1]["body"]
    assert chat["reasoning_effort"] == "none" and "reasoning" not in chat
    assert resp["reasoning"] == {"effort": "low"} and "reasoning_effort" not in resp and resp["store"] is False
    assert resp["tools"][0]["type"] == "function" and "function" not in resp["tools"][0]
    # both prefixes kept: the stripped names would read the same (SPEC §4)
    assert "A: openai_chat:gpt-6-luna · B: openai_responses:gpt-6-luna · K=2 · A/A off" in text
    assert cm.money(2) == "$2.00"
    assert ("tokens  openai_chat:gpt-6-luna 2 in, 0 out · $2.00 · openai_responses:gpt-6-luna 2 in, 8 out "
            "(6 reasoning) · $2.00") in text
    assert text.splitlines()[2] == ("note: OpenAI Responses applies strict tool schemas when it can; malformed-argument "
                                    "differences between Chat and Responses sides may come from that.")
    assert "OpenAI Responses applies strict tool schemas" in md.read_text()
    data = json.loads(out.read_text())
    assert data["usage"]["A"] == {"input_tokens": 2, "output_tokens": 0, "cost_usd": 2.0}
    assert data["usage"]["B"] == {"input_tokens": 2, "output_tokens": 8, "reasoning_tokens": 6, "cost_usd": 2.0}


def test_responses_prefix_stripped_in_columns(live, stub):
    for _ in range(2):
        stub.queue(200, resp_reply())
        stub.queue(200, chat_reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "openai_responses:m1", "--model", "m2", "--repeat", "2",
                        "--no-aa", "--max-cost-usd", "100")
    assert code == 0
    assert "A: openai_responses:m1 · B: m2" in text and "tokens  m1 2 in, 8 out (6 reasoning) · $2.00 · m2 2 in" in text


def test_no_strict_note_without_a_responses_side(live, stub):
    for _ in range(4):
        stub.queue(200, chat_reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--no-aa",
                        "--max-cost-usd", "100")
    assert code == 0 and "strict tool schemas" not in text


def test_side_params_checked_per_provider(live, stub):
    live.write("botcage.yaml", (live.root / "botcage.yaml").read_text().replace(
        '  "openai_chat:gpt-6-luna": {reasoning_effort: none}\n', ""))
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, _, err = cli("compare", str(path), "--model", "openai_responses:gpt-6-luna", "--model", "gpt-6-luna",
                       "--repeat", "2", "--max-cost-usd", "100")
    assert code == 3 and stub.requests == []
    assert "botcage.yaml:6: model_params.gpt-6-luna.reasoning: openai_chat takes reasoning_effort: low, not " \
           "reasoning: {effort: …}. (side B)" in err


def test_test_params_rechecked_on_a_responses_side(live, stub):
    path = live.test_file(expect={"not_called": ["close_account"]}, params={"store": True})
    code, _, err = cli("compare", str(path), "--model", "m1", "--model", "openai_responses:m2", "--repeat", "2",
                       "--max-cost-usd", "100")
    assert code == 3 and "params.store: botcage sends store: false itself, so transcripts stay complete. Remove it. " \
                         "(side B)" in err


def test_scripted_reasoning_step_on_a_chat_test(tmp_path):
    p = Project(tmp_path)
    path = p.test_file(expect={"not_called": ["close_account"]})
    a = p.write("a.json", json.dumps([{"reasoning": "x", "text": "ok"}]))
    b = p.write("b.json", json.dumps([{"text": "ok"}]))
    code, _, err = cli("compare", str(path), "--model", f"scripted:{a}", "--model", f"scripted:{b}", "--repeat", "2")
    assert code == 3 and "script[0].reasoning: only openai_responses scripts can hold reasoning; this test runs on " \
                         "openai_chat." in err


def test_prompt_compare_goes_into_instructions(live, stub, tmp_path):
    for _ in range(2):
        stub.queue(200, resp_reply())
        stub.queue(200, resp_reply())
    path = live.test_file(expect={"not_called": ["close_account"]}, provider="openai_responses", model="m1")
    pa = live.write("a.md", "Prompt A.")
    pb = live.write("b.md", "Prompt B.")
    code, text, _ = cli("compare", str(path), "--prompt", str(pa), "--prompt", str(pb), "--repeat", "2", "--no-aa",
                        "--max-cost-usd", "100")
    assert code == 0, text
    assert [r["body"]["instructions"] for r in stub.requests] == ["Prompt A.", "Prompt B."] * 2


@pytest.mark.parametrize("cap, shown", [("0.004", "$0.004"), ("1.005", "$1.005"), ("2.5", "$2.50"), ("3", "$3.00"),
                                        ("0.01", "$0.01")])
def test_cap_as_typed(cap, shown):
    assert cm.cap_text(float(cap)) == shown


def test_cap_in_plan_line(live, stub):
    stub.queue(200, chat_reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    _, _, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--max-cost-usd", "0.004")
    assert "Spend stops at $0.004 (--max-cost-usd)." in err


def test_skipped_side_dropped_from_text_and_marked_in_markdown(live, stub, tmp_path):
    """SPEC §7.2: in the second test every run of side B is skipped."""
    stub.queue(200, chat_reply())
    stub.queue(404, {"error": {"message": "The model `nope` does not exist"}})
    for _ in range(11):  # t1: A2, A'1..3, A3; t2: A1..3, A'1..3
        stub.queue(200, chat_reply())
    cfg = (live.root / "botcage.yaml").read_text().replace("pricing:\n", "pricing:\n  nope: {input_per_mtok: 1, "
                                                                          "output_per_mtok: 1}\n")
    live.write("botcage.yaml", cfg)
    p1 = live.test_file(expect={"not_called": ["close_account"]})
    p2 = live.test_file(expect={"not_called": ["close_account"]})
    md = tmp_path / "o.md"
    out = tmp_path / "o.json"
    code, text, _ = cli("compare", str(p1), str(p2), "--model", "m1", "--model", "nope", "--repeat", "3",
                        "--max-cost-usd", "100", "--markdown", str(md), "--json", str(out))
    assert code == 2
    second = text.split("\nt2 ")[1]
    rate_lines = [x for x in second.splitlines() if x.startswith("    outcome: ")]
    assert all("nope 0/0" not in x for x in rate_lines)
    assert "outcome: completed" not in second  # A and A again agree; the only difference was the skipped side
    first = text.split("\nt1 ")[1].split("\nt2 ")[0]
    assert "nope 0/1" in first  # in t1, B's first run errored, so B isn't skipped entirely there
    mdt = md.read_text().split("### t2")[1]
    assert "| outcome: completed | 3/3 | skipped | 3/3 |" in mdt
    data = json.loads(out.read_text())
    f = [x for x in data["tests"][1]["features"] if x["feature"] == "outcome: completed"][0]
    assert (f["b"], f["n_b"]) == (0, 0)  # JSON keeps the zeros


def test_no_strict_note_when_both_sides_are_responses(live, stub):
    for _ in range(4):
        stub.queue(200, resp_reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "openai_responses:m1", "--model", "openai_responses:m2",
                        "--repeat", "2", "--no-aa", "--max-cost-usd", "100")
    assert code == 0 and "strict tool schemas" not in text
