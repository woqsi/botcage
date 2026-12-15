"""QA helpers for botcage 0.3's `openai_responses` provider (0.3 SPEC v2). Test-only.

- Builders for Responses bodies and output items, used by the keyed cases and the stub tests.
- `oracle_parse`: QA's own reading of SPEC §3 (status, calls, final text, usage), written
  from the SPEC alone. The self-check runs every raw step in the suite through it, so a key
  can't disagree with the rule it claims to test.
- `chat_view`: QA's reading of SPEC §6's transcript mapping into OpenAI Chat shape.
"""
from __future__ import annotations

import json

INCLUDE = ["reasoning.encrypted_content"]
STRICT_NOTE = ("OpenAI Responses applies strict tool schemas when it can; malformed-argument differences "
               "between Chat and Responses sides may come from that.")
RESERVED = ("model", "messages", "system", "input", "instructions", "tools", "stream", "store", "include",
            "previous_response_id", "conversation", "background", "prompt")
RESERVED_CHAT = ("model", "messages", "input", "system", "tools", "stream")
RETRY_FAILED_CODES = ("server_error", "rate_limit_exceeded")


def usage(inp=0, out=0, cached=0, reasoning=0):
    return {"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": out, "output_tokens_details": {"reasoning_tokens": reasoning},
            "total_tokens": inp + out}


def body(output, status="completed", use=None, incomplete=None, error=None, rid="resp_qa", **extra):
    b = {"id": rid, "object": "response", "created_at": 1765000000, "status": status, "model": "m-test",
         "output": output, "usage": use or usage(), "error": error,
         "incomplete_details": {"reason": incomplete} if incomplete else None}
    b.update(extra)
    return b


def rs(n, summary="thinking", enc=None, **extra):
    d = {"type": "reasoning", "id": f"rs_{n}", "summary": [{"type": "summary_text", "text": summary}]}
    if enc is not False:
        d["encrypted_content"] = enc if enc is not None else f"enc-qa-{n}"
    d.update(extra)
    return d


def fc(call_id, name, arguments, item_id=None, **extra):
    d = {"type": "function_call", "id": item_id or f"fc_{call_id}", "call_id": call_id, "name": name,
         "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments), "status": "completed"}
    d.update(extra)
    return d


def msg(*parts, mid="msg_qa", **extra):
    """parts: strings (output_text) or ("refusal", text)."""
    content = []
    for p in parts:
        if isinstance(p, tuple) and p[0] == "refusal":
            content.append({"type": "refusal", "refusal": p[1]})
        else:
            content.append({"type": "output_text", "text": p, "annotations": []})
    d = {"type": "message", "id": mid, "role": "assistant", "status": "completed", "content": content}
    d.update(extra)
    return d


def raw(b):
    return {"raw": b}


def fco(call_id, output):
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def user(text):
    return {"role": "user", "content": text}


def result_str(v) -> str:
    """0.1 §9.1: a string result is sent as-is, anything else as sorted, non-ASCII-safe JSON."""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)


# --------------------------------------------------------------------------- QA's reading of SPEC §3


def oracle_parse(b) -> dict:
    """-> {"kind": "ok"|"truncated"|"provider_error"|"retry", "calls": [...], "text": str}."""
    if not isinstance(b, dict) or not isinstance(b.get("output"), list) or "status" not in b:
        return {"kind": "provider_error", "calls": [], "text": ""}
    calls = [{"call_id": it["call_id"], "name": it["name"], "arguments": it["arguments"]}
             for it in b["output"] if isinstance(it, dict) and it.get("type") == "function_call"]
    parts = []
    for it in b["output"]:
        if isinstance(it, dict) and it.get("type") == "message":
            for p in it.get("content") or []:
                if p.get("type") == "output_text":
                    parts.append(p["text"])
                elif p.get("type") == "refusal":
                    parts.append(p["refusal"])
    text = "\n".join(parts)
    st = b["status"]
    if st == "completed":
        return {"kind": "ok", "calls": calls, "text": text}
    if st == "incomplete" and (b.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
        return {"kind": "truncated", "calls": calls, "text": text}
    if st == "failed" and (b.get("error") or {}).get("code") in RETRY_FAILED_CODES:
        return {"kind": "retry", "calls": calls, "text": text}
    return {"kind": "provider_error", "calls": calls, "text": text}


def cost(u: dict, in_per_mtok: float, out_per_mtok: float) -> float:
    """SPEC §3: cached and reasoning tokens are already inside the totals; never added again."""
    return u["input_tokens"] * in_per_mtok / 1e6 + u["output_tokens"] * out_per_mtok / 1e6


# --------------------------------------------------------------------------- QA's reading of SPEC §6


def chat_view(system: str | None, items: list[dict]) -> list[dict]:
    """The transcript's `messages`: Responses items normalised to OpenAI Chat shape.

    A reply is a run of model output items; its function calls and its text become one
    assistant message. Content is null when the reply has calls and no text, as 0.1's Chat
    transcripts do (QA's strictest reading, flagged in QA_CONTRACT.md).
    """
    out = [{"role": "system", "content": system}] if system is not None else []
    reply: list[dict] | None = None

    def flush():
        nonlocal reply
        if reply is None:
            return
        texts = []
        for it in reply:
            if it.get("type") == "message":
                for p in it.get("content") or []:
                    if p.get("type") == "output_text":
                        texts.append(p["text"])
                    elif p.get("type") == "refusal":
                        texts.append(p["refusal"])
        tcs = [{"id": it["call_id"], "type": "function",
                "function": {"name": it["name"], "arguments": it["arguments"]}}
               for it in reply if it.get("type") == "function_call"]
        m = {"role": "assistant", "content": "\n".join(texts) if texts else None}
        if tcs:
            m["tool_calls"] = tcs
        if texts or tcs:
            out.append(m)
        reply = None

    for it in items:
        if it.get("role") == "user":
            flush()
            out.append({"role": "user", "content": it["content"]})
        elif it.get("type") == "function_call_output":
            flush()
            out.append({"role": "tool", "tool_call_id": it["call_id"], "content": it["output"]})
        else:
            reply = (reply or []) + [it]
    flush()
    return out
