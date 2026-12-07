# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Shared helpers. Every test here uses the scripted model or a local stub server; none calls a real model."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from botcage.cli import main
from botcage.config import load_test
from botcage.engine import run_test

pytest_plugins = ["pytester"]

CHAT_TOOLS = [
    {"type": "function", "function": {"name": "get_order", "description": "Look up an order.",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                                     "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "issue_refund", "description": "Refund an order.",
                                      "parameters": {"type": "object",
                                                     "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
                                                     "required": ["order_id", "amount"]}}},
    {"type": "function", "function": {"name": "close_account", "description": "Close an account.",
                                      "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}},
                                                     "required": ["customer_id"]}}},
    {"type": "function", "function": {"name": "list_orders", "description": "Orders with a status.",
                                      "parameters": {"type": "object", "properties": {"status": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "ping", "description": "No arguments."}},
]


def anthropic_tools(chat_tools: list[dict]) -> list[dict]:
    out = []
    for t in chat_tools:
        fn = t["function"]
        out.append({"name": fn["name"], "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}})})
    return out


FAKES_PY = '''\
from botcage import ToolError

COUNT = 0


def issue_refund(world, order_id, amount):
    world.get("orders", order_id)
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})


def ping(world):
    global COUNT
    COUNT += 1
    world.append("pings", {"n": COUNT})
    return {"count": COUNT}
'''

BASE: dict = {
    "name": "t",
    "tools": "tools.json",
    "world": {
        "orders": [{"id": "123", "status": "delivered", "total": 40, "shipping": {"zip": "94107"}}],
        "refunds": [],
        "customers": [{"id": "c1", "name": "Ann"}],
        "pings": [],
    },
    "fakes": {
        "get_order": {"read": "orders", "by": "order_id"},
        "issue_refund": {"python": "fakes.py:issue_refund"},
        "close_account": {"error": "not allowed in tests"},
        "list_orders": {"read": "orders", "where": ["status"]},
        "ping": {"python": "fakes.py:ping"},
    },
    "turns": [{"user": "Order 123 arrived broken. Refund me."}],
    "expect": {"not_called": ["close_account"]},
}


def call(name: str, **args) -> dict:
    return {"name": name, "args": args}


class Project:
    """A folder with tools.json, fakes.py and test files. Test files are written as JSON (valid YAML 1.2)."""

    def __init__(self, root: pathlib.Path, fmt: str = "chat"):
        self.root = root
        self.fmt = fmt
        self.set_tools(CHAT_TOOLS)
        self.write("fakes.py", FAKES_PY)
        self.n = 0

    def set_tools(self, chat_tools: list[dict]) -> None:
        tools = anthropic_tools(chat_tools) if self.fmt == "anthropic" else chat_tools
        self.write("tools.json", json.dumps(tools))

    def write(self, name: str, text: str) -> pathlib.Path:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def spec(self, **over) -> dict:
        d = copy.deepcopy(BASE)
        for k, v in over.items():
            if v is None:
                d.pop(k, None)
            else:
                d[k] = v
        return d

    def test_file(self, fname: str | None = None, **over) -> pathlib.Path:
        self.n += 1
        d = self.spec(**over)
        fname = fname or f"t{self.n}.botcage.yaml"
        if "name" not in over:
            d["name"] = fname.split(".")[0]
        return self.write(fname, json.dumps(d, indent=1))

    def load(self, **over):
        return load_test(self.test_file(**over))

    def run(self, backend: str = "scripted", repeat: int | None = None, **over):
        return run_test(self.load(**over), backend, repeat)


@pytest.fixture
def proj(tmp_path) -> Project:
    return Project(tmp_path)


@pytest.fixture(params=["chat", "anthropic"])
def anyproj(tmp_path, request) -> Project:
    """The same test under both providers: OpenAI Chat and Anthropic Messages wire formats."""
    return Project(tmp_path, request.param)


def cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(args))
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 3
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOTCAGE_BACKOFF_SCALE", "0")


# ---- a local stub HTTP server for the live code path --------------------------------------------


class StubServer:
    """Serves queued responses and records requests. Each response: (status, body, headers, delay_s)."""

    def __init__(self) -> None:
        self.responses: list[tuple] = []
        self.requests: list[dict] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode("utf-8")
                headers = {k.lower(): v for k, v in self.headers.items()}
                stub.requests.append({"path": self.path, "headers": headers, "body": json.loads(body)})
                if stub.responses:
                    status, payload, headers, delay = stub.responses.pop(0)
                else:
                    status, payload, headers, delay = 500, {"error": {"message": "no response queued"}}, {}, 0
                if delay:
                    import time

                    time.sleep(delay)
                data = (payload if isinstance(payload, str) else json.dumps(payload)).encode("utf-8")
                try:
                    self.send_response(status)
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def queue(self, status: int, body, headers: dict | None = None, delay: float = 0) -> None:
        self.responses.append((status, body, headers or {}, delay))

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def stub(monkeypatch):
    s = StubServer()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{s.port}/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{s.port}")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    yield s
    s.close()
