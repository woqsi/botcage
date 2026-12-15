# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Provider wire formats (SPEC §9.1, §9.2): OpenAI Chat Completions, Anthropic Messages and, from 0.3,
OpenAI Responses (0.3 SPEC §2-§3, §6).

Each adapter builds requests, parses responses, writes tool results, renders scripted steps
into its own wire format (so scripted runs go through the same parser), and normalises a
history to OpenAI Chat shape for transcripts.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from botcage.values import strict_loads


class ParseError(Exception):
    """A provider response botcage can't read."""


@dataclass
class RawCall:
    id: str
    name: str
    args_raw: str | None  # the arguments string as received (OpenAI), or the JSON of `input` (Anthropic)
    value: Any  # the decoded arguments, or _UNPARSED
    parse_error: str | None = None  # why the arguments aren't an object


@dataclass
class Reply:
    text_parts: list[str]
    calls: list[RawCall]
    truncated: bool
    usage: dict
    assistant_message: dict
    extra: dict = field(default_factory=dict)
    # 0.3 (openai_responses only; the other adapters leave these at their defaults):
    history: list[dict] | None = None  # the items to append to the history, in place of assistant_message
    stop: tuple[str, str] | None = None  # (reason, detail): the reply ends the run as errored
    retry: str | None = None  # a retryable failure, retried like a 5xx (the text is the "last" error)
    dropped: list[str] = field(default_factory=list)  # removal reasons the provider reported for withheld input

    @property
    def text(self) -> str:
        return "\n".join(self.text_parts)


def _usage(inp: int = 0, out: int = 0) -> dict:
    return {"input_tokens": int(inp or 0), "output_tokens": int(out or 0)}


def _int(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) else 0


class OpenAIChat:
    name = "openai_chat"
    key_env = "OPENAI_API_KEY"
    base_env = "OPENAI_BASE_URL"
    default_base = "https://api.openai.com/v1"
    id_prefix = "call_"

    # ---- requests -------------------------------------------------------------------
    def url(self, base: str) -> str:
        return base.rstrip("/") + "/chat/completions"

    def headers(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def wire_messages(self, system: str | None, messages: list[dict]) -> list[dict]:
        head = [{"role": "system", "content": system}] if system is not None else []
        return head + messages

    def body(self, model: str | None, system: str | None, tools: list[dict], messages: list[dict], params: dict) -> dict:
        body: dict = dict(params)
        body["model"] = model
        body["messages"] = self.wire_messages(system, messages)
        body["tools"] = tools
        return body

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    # ---- responses ------------------------------------------------------------------
    def parse(self, body: Any) -> Reply:
        try:
            choice = body["choices"][0]
            msg = choice["message"]
            if not isinstance(msg, dict):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError) as e:
            raise ParseError(f"not an OpenAI Chat completion: {e}") from None
        content = msg.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            parts = [content]
        elif isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        calls: list[RawCall] = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                raise ParseError(f"tool_calls[{i}] has no function")
            fn = tc["function"]
            name = fn.get("name")
            if not isinstance(name, str):
                raise ParseError(f"tool_calls[{i}] has no name")
            raw = fn.get("arguments")
            calls.append(_openai_args(str(tc.get("id") or f"call_{i + 1}"), name, raw))
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        assistant: dict = {"role": "assistant", "content": content if content is not None else None}
        if msg.get("tool_calls"):
            assistant["tool_calls"] = copy.deepcopy(msg["tool_calls"])
        return Reply(
            text_parts=parts,
            calls=calls,
            truncated=choice.get("finish_reason") == "length",
            usage=_usage(_int(usage.get("prompt_tokens")), _int(usage.get("completion_tokens"))),
            assistant_message=assistant,
        )

    def tool_results(self, results: list[tuple[str, str, bool]]) -> list[dict]:
        return [{"role": "tool", "tool_call_id": cid, "content": content} for cid, content, _err in results]

    # ---- scripted -------------------------------------------------------------------
    def render(self, step: dict, next_id) -> dict:
        msg: dict = {"role": "assistant", "content": step.get("text", "" if "tool_calls" not in step else None)}
        if "tool_calls" in step:
            tcs = []
            for c in step["tool_calls"]:
                cid = c.get("id") or next_id(self.id_prefix)
                args = c["args_raw"] if "args_raw" in c else json.dumps(c["args"], ensure_ascii=False)
                tcs.append({"id": cid, "type": "function", "function": {"name": c["name"], "arguments": args}})
            msg["tool_calls"] = tcs
        u = step.get("usage", {})
        return {
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "model": "scripted",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if "tool_calls" in step else "stop"}],
            "usage": {"prompt_tokens": u.get("input_tokens", 0), "completion_tokens": u.get("output_tokens", 0)},
        }

    # ---- transcripts ----------------------------------------------------------------
    def normalise(self, system: str | None, messages: list[dict]) -> list[dict]:
        return copy.deepcopy(self.wire_messages(system, messages))


def _openai_args(cid: str, name: str, raw: Any) -> RawCall:
    if isinstance(raw, dict):  # some compatible servers send an object
        return RawCall(cid, name, json.dumps(raw, ensure_ascii=False), raw)
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        return RawCall(cid, name, json.dumps(raw), None, "not an object")
    if not raw.strip():
        return RawCall(cid, name, raw, {})
    try:
        value = strict_loads(raw)
    except ValueError as e:
        return RawCall(cid, name, raw, None, f"not valid JSON ({getattr(e, 'msg', e)})")
    if not isinstance(value, dict):
        return RawCall(cid, name, raw, value, "not an object")
    return RawCall(cid, name, raw, value)


class AnthropicMessages:
    name = "anthropic_messages"
    key_env = "ANTHROPIC_API_KEY"
    base_env = "ANTHROPIC_BASE_URL"
    default_base = "https://api.anthropic.com"
    id_prefix = "toolu_"
    default_max_tokens = 4096

    def url(self, base: str) -> str:
        return base.rstrip("/") + "/v1/messages"

    def headers(self, key: str) -> dict:
        return {"x-api-key": key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    def wire_messages(self, system: str | None, messages: list[dict]) -> list[dict]:
        return messages

    def body(self, model: str | None, system: str | None, tools: list[dict], messages: list[dict], params: dict) -> dict:
        body: dict = {"max_tokens": self.default_max_tokens}
        body.update(params)
        body["model"] = model
        if system is not None:
            body["system"] = system
        body["messages"] = messages
        body["tools"] = tools
        return body

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def parse(self, body: Any) -> Reply:
        try:
            content = body["content"]
            if not isinstance(content, list):
                raise TypeError("content is not a list")
        except (KeyError, TypeError) as e:
            raise ParseError(f"not an Anthropic Messages response: {e}") from None
        parts: list[str] = []
        calls: list[RawCall] = []
        for i, block in enumerate(content):
            if not isinstance(block, dict):
                raise ParseError(f"content[{i}] is not an object")
            t = block.get("type")
            if t == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif t == "tool_use":
                name = block.get("name")
                if not isinstance(name, str):
                    raise ParseError(f"content[{i}] tool_use has no name")
                value = block.get("input")
                raw = json.dumps(value, ensure_ascii=False)
                err = None if isinstance(value, dict) else "not an object"
                calls.append(RawCall(str(block.get("id") or f"toolu_{i + 1}"), name, raw, value, err))
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        inp = _int(usage.get("input_tokens")) + _int(usage.get("cache_creation_input_tokens")) + _int(
            usage.get("cache_read_input_tokens"))
        return Reply(
            text_parts=parts,
            calls=calls,
            truncated=body.get("stop_reason") == "max_tokens",
            usage=_usage(inp, _int(usage.get("output_tokens"))),
            assistant_message={"role": "assistant", "content": copy.deepcopy(content)},
        )

    def tool_results(self, results: list[tuple[str, str, bool]]) -> list[dict]:
        blocks = []
        for cid, content, err in results:
            b: dict = {"type": "tool_result", "tool_use_id": cid, "content": content}
            if err:
                b["is_error"] = True
            blocks.append(b)
        return [{"role": "user", "content": blocks}] if blocks else []

    def render(self, step: dict, next_id) -> dict:
        content: list[dict] = []
        if "text" in step:
            content.append({"type": "text", "text": step["text"]})
        for c in step.get("tool_calls", []):
            cid = c.get("id") or next_id(self.id_prefix)
            if "args_raw" in c:
                try:
                    value: Any = strict_loads(c["args_raw"])
                except ValueError:
                    value = c["args_raw"]
            else:
                value = c["args"]
            content.append({"type": "tool_use", "id": cid, "name": c["name"], "input": value})
        u = step.get("usage", {})
        return {
            "id": "msg_scripted",
            "type": "message",
            "role": "assistant",
            "model": "scripted",
            "content": content,
            "stop_reason": "tool_use" if "tool_calls" in step else "end_turn",
            "usage": {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)},
        }

    def normalise(self, system: str | None, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        if system is not None:
            out.append({"role": "system", "content": system})
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                continue
            if role == "assistant":
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                calls = [
                    {
                        "id": b.get("id"),
                        "type": "function",
                        "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input"), ensure_ascii=False)},
                    }
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_use"
                ]
                msg: dict = {"role": "assistant", "content": "\n".join(texts) if texts else None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                texts = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        c = b.get("content")
                        if isinstance(c, list):
                            c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                        out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": c})
                    elif b.get("type") == "text":
                        texts.append(b.get("text", ""))
                if texts:
                    out.append({"role": "user", "content": "\n".join(texts)})
        return out


_RESPONSES_RETRY_CODES = ("server_error", "rate_limit_exceeded")
TRUNCATED_RESPONSES = "the reply hit max_output_tokens. Raise max_output_tokens in params (it counts reasoning tokens too)."


class OpenAIResponses:
    """OpenAI Responses, stateless (0.3 SPEC §2): store false, every output item passed back unchanged."""

    name = "openai_responses"
    key_env = "OPENAI_API_KEY"
    base_env = "OPENAI_BASE_URL"
    default_base = "https://api.openai.com/v1"
    id_prefix = "call_"

    def __init__(self) -> None:
        self._n = {"rs": 0, "msg": 0, "fc": 0}  # scripted item ids; one adapter per run, so N counts per run

    # ---- requests -------------------------------------------------------------------
    def url(self, base: str) -> str:
        return base.rstrip("/") + "/responses"

    def headers(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def wire_messages(self, system: str | None, messages: list[dict]) -> list[dict]:
        return list(messages)  # the input items; the system prompt goes in `instructions`

    def body(self, model: str | None, system: str | None, tools: list[dict], messages: list[dict], params: dict) -> dict:
        body: dict = dict(params)
        body["model"] = model
        if system is not None:
            body["instructions"] = system
        body["input"] = list(messages)
        body["tools"] = tools
        body["store"] = False
        body["include"] = ["reasoning.encrypted_content"]
        return body

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    # ---- responses ------------------------------------------------------------------
    def parse(self, body: Any) -> Reply:
        if not isinstance(body, dict) or not isinstance(body.get("output"), list):
            raise ParseError("isn't a Responses body (no output list)")
        output = body["output"]
        parts: list[str] = []
        calls: list[RawCall] = []
        for i, item in enumerate(output):
            if not isinstance(item, dict):
                raise ParseError(f"isn't a Responses body (output[{i}] is not an object)")
            kind = item.get("type")
            if kind == "function_call":
                name, cid = item.get("name"), item.get("call_id")
                if not isinstance(name, str):
                    raise ParseError(f"isn't a Responses body (output[{i}], a function_call, has no name)")
                if not isinstance(cid, str) or not cid:
                    raise ParseError(f"isn't a Responses body (output[{i}], a function_call, has no call_id)")
                calls.append(_openai_args(cid, name, item.get("arguments")))
            elif kind == "message":
                content = item.get("content")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                            parts.append(part["text"])
                        elif part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
                            parts.append(part["refusal"])
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        u = _usage(_int(usage.get("input_tokens")), _int(usage.get("output_tokens")))
        u["reasoning_tokens"] = _int(details.get("reasoning_tokens"))
        reply = Reply(
            text_parts=parts,
            calls=calls,
            truncated=False,
            usage=u,
            assistant_message={},
            history=copy.deepcopy(output),
        )
        status = body.get("status")
        if status != "completed":
            reply.stop = self._stop(body, status)
            if reply.stop is None:
                err = body.get("error") if isinstance(body.get("error"), dict) else {}
                reply.retry = f"the reply failed ({err.get('code')}: {_err_message(err)})"
        dropped = body.get("input_transformations")
        if isinstance(dropped, list):
            for d in dropped:
                why = d.get("reason") if isinstance(d, dict) else None
                reply.dropped.append(why if isinstance(why, str) and why else "no reason given")
        return reply

    @staticmethod
    def _stop(body: dict, status: Any) -> tuple[str, str] | None:
        """(reason, detail) for a status other than completed; None for a retryable failure."""
        if status == "incomplete":
            details = body.get("incomplete_details") if isinstance(body.get("incomplete_details"), dict) else {}
            why = details.get("reason")
            if why == "max_output_tokens":
                return "truncated", TRUNCATED_RESPONSES
            shown = why if isinstance(why, str) and why else "no reason given"
            return "provider_error", f"the reply came back incomplete ({shown})."
        if status == "failed":
            err = body.get("error") if isinstance(body.get("error"), dict) else {}
            if err.get("code") in _RESPONSES_RETRY_CODES:
                return None
            code = f"{err['code']}: " if isinstance(err.get("code"), str) and err["code"] else ""
            return "provider_error", f"the reply failed ({code}{_err_message(err)})."
        if status is None:
            return "provider_error", "the reply came back with no status, not completed."
        return "provider_error", f"the reply came back with status {json.dumps(status)}, not completed."

    def tool_results(self, results: list[tuple[str, str, bool]]) -> list[dict]:
        return [{"type": "function_call_output", "call_id": cid, "output": content} for cid, content, _err in results]

    # ---- scripted -------------------------------------------------------------------
    def _id(self, kind: str) -> str:
        self._n[kind] += 1
        return f"{kind}_{self._n[kind]}"

    def render(self, step: dict, next_id) -> dict:
        output: list[dict] = []
        if "reasoning" in step:
            rid = self._id("rs")
            output.append({"type": "reasoning", "id": rid,
                           "summary": [{"type": "summary_text", "text": step["reasoning"]}],
                           "encrypted_content": f"scripted-reasoning-{self._n['rs']}"})
        if "text" in step or "tool_calls" not in step:
            output.append({"type": "message", "id": self._id("msg"), "status": "completed", "role": "assistant",
                           "content": [{"type": "output_text", "text": step.get("text", ""), "annotations": []}]})
        for c in step.get("tool_calls", []):
            cid = c.get("id") or next_id(self.id_prefix)
            args = c["args_raw"] if "args_raw" in c else json.dumps(c["args"], ensure_ascii=False)
            output.append({"type": "function_call", "id": self._id("fc"), "call_id": cid, "name": c["name"],
                           "arguments": args, "status": "completed"})
        u = step.get("usage", {})
        return {
            "id": "resp_scripted",
            "object": "response",
            "model": "scripted",
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)},
        }

    # ---- transcripts ----------------------------------------------------------------
    def normalise(self, system: str | None, messages: list[dict]) -> list[dict]:
        """OpenAI Chat shape (0.3 SPEC §6): one assistant message per reply; reasoning and other items left out."""
        out: list[dict] = []
        if system is not None:
            out.append({"role": "system", "content": system})
        reply: list[dict] | None = None

        def flush() -> None:
            if reply is None:
                return
            texts: list[str] = []
            calls: list[dict] = []
            for item in reply:
                if item.get("type") == "message":
                    for part in item.get("content") if isinstance(item.get("content"), list) else []:
                        if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                            texts.append(part["text"])
                        elif isinstance(part, dict) and part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
                            texts.append(part["refusal"])
                elif item.get("type") == "function_call":
                    args = item.get("arguments")
                    calls.append({"id": item.get("call_id"), "type": "function",
                                  "function": {"name": item.get("name"),
                                               "arguments": args if isinstance(args, str) else json.dumps(args)}})
            msg: dict = {"role": "assistant", "content": "\n".join(texts) if texts else None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)

        for m in messages:
            if not isinstance(m, dict):
                continue
            if m.get("type") == "function_call_output":
                flush()
                reply = None
                o = m.get("output")
                out.append({"role": "tool", "tool_call_id": m.get("call_id"),
                            "content": o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)})
            elif m.get("role") == "user" and m.get("type", "message") == "message":
                flush()
                reply = None
                out.append({"role": "user", "content": m.get("content")})
            else:
                if reply is None:
                    reply = []
                reply.append(m)
        flush()
        return out


def _err_message(err: dict) -> str:
    msg = err.get("message")
    return " ".join(msg.split())[:500] if isinstance(msg, str) and msg.strip() else "no message given"


ADAPTERS = {"openai_chat": OpenAIChat, "anthropic_messages": AnthropicMessages, "openai_responses": OpenAIResponses}


def adapter_for(provider: str):
    return ADAPTERS[provider]()
