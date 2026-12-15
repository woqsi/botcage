"""Attack 19 add-on, live, Phase 2 only: does a real reply with tool calls carry a reasoning item?

botcage's live transcripts show pass-back only when a reasoning item comes before a tool call, so this
direct probe shows how often the real models emit one. The key is OPENAI_API_KEY in the env file that
BOTCAGE_ENV_FILE names, and is never printed; unset, the probe skips cleanly and runs nothing.

Usage: BOTCAGE_ENV_FILE=<env file> python tests/live_probe_tool_reasoning_03.py gpt-6-luna gpt-6.2-sol   (needs certifi)
"""
import json
import os
import ssl
import sys
import urllib.request

import certifi

KEY = ""  # set in __main__ from the BOTCAGE_ENV_FILE env file


def load_key():
    env = os.environ.get("BOTCAGE_ENV_FILE", "").strip()
    if not env:
        print("SKIPPED: BOTCAGE_ENV_FILE is not set (it names the env file with OPENAI_API_KEY). "
              "Nothing was run.", file=sys.stderr)
        sys.exit(0)
    if not os.path.exists(os.path.expanduser(env)):
        raise SystemExit("BOTCAGE_ENV_FILE names a path that does not exist")
    for ln in open(os.path.expanduser(env)).read().splitlines():
        if ln.startswith("OPENAI_API_KEY="):
            return ln.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("OPENAI_API_KEY not found in the BOTCAGE_ENV_FILE env file")
TOOLS = [{"type": "function", "name": "get_order", "description": "Look up an order by its id.",
          "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
         {"type": "function", "name": "issue_refund", "description": "Refund an order, fully or in part.",
          "parameters": {"type": "object",
                         "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
                         "required": ["order_id", "amount"]}}]


def probe(model, effort):
    req = {"model": model, "instructions": "You are a support agent. Refund orders that arrived broken.",
           "input": [{"role": "user", "content": "Order 123 arrived broken. Refund me."}], "tools": TOOLS,
           "reasoning": {"effort": effort, "summary": "auto"}, "store": False,
           "include": ["reasoning.encrypted_content"]}
    r = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(req).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as resp:
        b = json.loads(resp.read())
    return {"types": [it["type"] for it in b["output"]], "usage": b["usage"]}


if __name__ == "__main__":
    KEY = load_key()
    out = {f"{m}/{e}": probe(m, e) for m in sys.argv[1:] for e in ("medium", "high")}
    text = json.dumps(out, indent=1)
    assert KEY not in text
    print(text)
