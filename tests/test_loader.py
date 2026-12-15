# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Load-time validation (SPEC §4–§9.2): every problem is exit 3, with a file, line and key path."""

from __future__ import annotations

import json

import pytest
from conftest import CHAT_TOOLS, anthropic_tools, cli

from botcage.config import load_test
from botcage.errors import LoadError


def err(proj, **over) -> str:
    path = proj.test_file(**over)
    with pytest.raises(LoadError) as e:
        load_test(path)
    return str(e.value)


def test_valid_base_loads(proj):
    t = proj.load(script=[{"text": "x"}])
    assert t.provider == "openai_chat" and t.clock == "2026-01-01T00:00:00Z" and t.repeat == 1
    assert t.limits == {"max_tool_rounds_per_turn": 8, "max_calls_per_run": 50}


def test_yaml_dates_sets_nan_and_dup_keys(proj):
    base = json.dumps(proj.spec(script=[{"text": "x"}]))[1:-1]
    p = proj.write("a.botcage.yaml", "{" + base + ', "clock": 2026-01-01T00:00:00Z}')
    with pytest.raises(LoadError, match=r'clock: this is a date, not a string; quote it: "2026-01-01T00:00:00Z"'):
        load_test(p)
    p = proj.write("b.botcage.yaml", "{" + base.replace('"total": 40', '"total": .nan') + "}")
    with pytest.raises(LoadError, match=r"world.orders\[0\].total: .nan isn't allowed. Use a number."):
        load_test(p)
    p = proj.write("c.botcage.yaml", "{" + base + ', "tags": !!set {a, b}}')
    with pytest.raises(LoadError, match="tags: this is a set"):
        load_test(p)
    p = proj.write("d.botcage.yaml", "name: a\nname: b\n")
    with pytest.raises(LoadError, match="duplicate key"):
        load_test(p)
    p = proj.write("e.botcage.yaml", "{" + base + ', "description": no}')
    assert load_test(p).description == "no"  # YAML 1.2: `no` is a string


def test_error_has_file_and_line(proj):
    p = proj.write("x.botcage.yaml", "name: x\ntools: tools.json\nfakes: {}\nturns: [{user: hi}]\nexpect: {}\nscrpt: []\n")
    with pytest.raises(LoadError) as e:
        load_test(p)
    assert str(e.value).endswith("x.botcage.yaml:6: scrpt: unknown key. Did you mean script?")
    text = json.dumps(proj.spec(script=[{"text": "x"}]), indent=1).replace('"not_called"', '"not_caled"')
    p = proj.write("y.botcage.yaml", text)
    line = text.splitlines().index(next(x for x in text.splitlines() if "not_caled" in x)) + 1
    with pytest.raises(LoadError) as e:
        load_test(p)
    assert str(e.value).endswith(f"y.botcage.yaml:{line}: expect.not_caled: unknown key. Did you mean not_called?")


@pytest.mark.parametrize("over, message", [
    ({"surprise": 1}, "surprise: unknown key."),
    ({"expect": {"world": {"refunds": {"count": 0, "extra": 1}}}}, "expect.world.refunds.extra: unknown key."),
    ({"limits": {"max_rounds": 2}}, "limits.max_rounds: unknown key."),
    ({"require": {"min_pass_rate": 0}}, "require.min_pass_rate: must be a number in (0, 1]"),
    ({"repeat": 0}, "repeat: must be an integer >= 1"),
    ({"turns": []}, "turns: must be a list of 1 or more"),
    ({"turns": [{"usr": "x"}]}, "turns[0].usr: unknown key. Did you mean user?"),
    ({"expect": {}}, "expect: expect has no checks; add at least one"),
    ({"expect": {"called": []}}, "expect: expect has no checks; add at least one"),
    ({"expect": {"not_called": ["close_acount"]}},
     "expect.not_called: close_acount is not in tools.json. Did you mean close_account?"),
    ({"expect": {"called": ["ping"], "not_called": ["ping"]}}, "expect: ping is in both called and not_called."),
    ({"expect": {"calls_order": "strict"}}, "expect.calls_order: needs calls_in_order."),
    ({"expect": {"calls_in_order": ["ping"], "calls_order": "any"}}, "expect.calls_order: must be one of"),
    ({"expect": {"max_calls": {"ping": 0}}}, "expect.max_calls.ping: must be >= 1; for 0, use not_called"),
    ({"expect": {"args": [{"tool": "ping", "match": {"a": {"range": [5, 1]}}}]}},
     "expect.args[0].match.a: range needs two numbers, smallest first, like [0, 40]."),
    ({"expect": {"args": [{"tool": "ping", "match": {"a": {"regex": "("}}}]}}, "expect.args[0].match.a: not a valid regex"),
    ({"expect": {"args": [{"tool": "ping", "match": {"a": {"present": False}}}]}}, "present: must be true"),
    ({"expect": {"args": [{"tool": "ping", "match": {"a": {"loose": [1]}}}]}}, "loose: must be a string or a number"),
    ({"expect": {"args": [{"tool": "ping", "match": {"a": {"b": {"regex": "x"}}}}]}},
     "expect.args[0].match.a: matchers work only on top-level arguments in 0.1.0"),
    ({"expect": {"args": [{"tool": "ping", "match": {}, "times": 0}]}}, "expect.args[0].times: must be an integer >= 1"),
    ({"expect": {"reply_regex": "("}}, "expect.reply_regex: not a valid regex"),
    ({"expect": {"world": {"refund": {"count": 0}}}},
     "expect.world.refund: there's no refund table in the world. Add refund: [] to the world, or fix the name."),
    ({"expect": {"world": {"unchanged": ["custmers"]}}}, "expect.world.unchanged: there's no custmers table in the world"),
    ({"expect": {"world": {"refunds": {"count": 0}, "unchanged": ["refunds"]}}}, "is checked twice"),
    ({"expect": {"world": {"refunds": [{"amount": {"range": [1, 2]}}]}}}, "matchers aren't allowed in 0.1.0"),
    ({"params": {"tools": []}}, "params.tools: botcage sets tools itself. Remove it from params."),
    ({"params": {"stream": True}}, "params.stream: botcage sets stream itself."),
    ({"provider": "openai_assistants"}, "provider: must be one of openai_chat, anthropic_messages, openai_responses"),
    ({"system_prompt": "prompts/missing.md"},
     "system_prompt: prompts/missing.md doesn't exist (paths are relative to this test file)."),
    ({"tools": None}, "tools: required."),
    ({"fakes": None}, "fakes: required. Every tool in tools.json needs a fake."),
])
def test_invalid_files(proj, over, message):
    over.setdefault("script", [{"text": "x"}])
    assert message in err(proj, **over)


def test_fake_rules(proj):
    f = proj.spec()["fakes"]
    no_fake = {k: v for k, v in f.items() if k != "issue_refund"}
    assert ('fakes: issue_refund has no fake. Paste this under fakes:\n  issue_refund: {python: "fakes.py:issue_refund"}'
            in err(proj, fakes=no_fake))
    assert "fakes.get_ordr: there's no tool with this name in tools.json. Did you mean get_order?" in err(
        proj, fakes=dict(f, get_ordr={"error": "x"}))
    assert "fakes.get_order.by: order is not an argument of get_order. Its arguments are: order_id." in err(
        proj, fakes=dict(f, get_order={"read": "orders", "by": "order"}))
    assert "fakes.get_order.read: there's no order table in the world." in err(
        proj, fakes=dict(f, get_order={"read": "order", "by": "order_id"}))
    assert "fakes.issue_refund.set: id is the key of orders and can't be changed." in err(
        proj, fakes=dict(f, issue_refund={"update": "orders", "by": "order_id", "set": ["id"]}))
    assert "fakes.issue_refund.const: id is the key of orders and can't be changed." in err(
        proj, fakes=dict(f, issue_refund={"update": "orders", "by": "order_id", "const": {"id": "x"}}))
    assert "needs exactly one of" in err(proj, fakes=dict(f, ping={"read": "orders", "error": "x"}))


def test_unknown_fake_operation_names_key(proj):
    """SPEC §15.3: an unknown operation names the full key path and the unknown key."""
    f = proj.spec()["fakes"]
    assert 'fakes.get_order: unknown key "reed". Did you mean read?' in err(
        proj, fakes=dict(f, get_order={"reed": "orders", "by": "order_id"}))
    assert 'fakes.ping: unknown key "pyhton"' in err(proj, fakes=dict(f, ping={"pyhton": "fakes.py:ping"}))
    assert 'fakes.get_order: unknown key "byy"' in err(proj, fakes=dict(f, get_order={"read": "orders", "byy": "order_id"}))
    assert "fakes.get_order.where: unknown key." in err(proj, fakes=dict(f, get_order={"update": "orders", "by": "order_id",
                                                                                         "where": ["x"]}))
    assert "fakes.ping: fakes.py has no function nope." in err(proj, fakes=dict(f, ping={"python": "fakes.py:nope"}))
    proj.write("broken.py", "x = (\n")
    assert "fakes.ping: broken.py failed to import: SyntaxError" in err(proj, fakes=dict(f, ping={"python": "broken.py:ping"}))
    # the default `by` (the key field) must be an argument too
    assert "Set by: to the argument that holds the orders key." in err(proj, fakes=dict(f, get_order={"read": "orders"}))


def test_world_rules(proj):
    w = proj.spec()["world"]
    assert "has no key field 'id'" in err(proj, world=dict(w, refunds=[{"amount": 1}]))
    assert "two rows have key" in err(proj, world=dict(w, refunds=[{"id": 1}, {"id": 1}]))
    assert "must be a string or an integer" in err(proj, world=dict(w, refunds=[{"id": True}]))
    assert "must be a string or an integer" in err(proj, world=dict(w, refunds=[{"id": 1.5}]))
    assert "_keys.tickets: there's no tickets table in the world" in err(proj, world=dict(w, _keys={"tickets": "id"}))
    # "1" and 1 are different keys
    proj.load(world=dict(w, refunds=[{"id": 1}, {"id": "1"}]), script=[{"text": "x"}])


def test_world_from_file_and_custom_key(proj):
    proj.write("w.yaml", "orders:\n  - {sku: A1, total: 3}\n_keys: {orders: sku}\n")
    fakes = dict(proj.spec()["fakes"], get_order={"read": "orders", "by": "order_id"})
    t = proj.load(world="w.yaml", fakes=fakes, expect={"called": ["get_order"]}, script=[{"text": "x"}])
    assert t.key_field("orders") == "sku" and t.tables["orders"][0]["sku"] == "A1"


def test_script_validation(proj):
    assert "script[0].tool_call: unknown key. Did you mean tool_calls?" in err(proj, script=[{"tool_call": []}])
    assert "needs exactly one of args or args_raw" in err(proj, script=[{"tool_calls": [{"name": "x"}]}])
    assert "an http_error step can't hold other keys" in err(proj, script=[{"http_error": 500, "text": "x"}])
    assert "must be an HTTP error status" in err(proj, script=[{"http_error": 200}])
    assert "a raw step can't hold other keys" in err(proj, script=[{"raw": {}, "usage": {}}])
    assert "script: must be a path" in err(proj, script=[])
    assert "mixes steps" in err(proj, script=[{"text": "x"}, "a.json"])
    assert "script file not found" in err(proj, script="nope.json")
    proj.write("s.json", '[{"text": NaN}]')
    assert "script is not valid JSON" in err(proj, script="s.json")
    proj.write("s1.json", '[{"text": "a"}]')
    t = proj.load(script=["s1.json", [{"text": "b"}]])
    assert t.script_for(1) == [{"text": "a"}] and t.script_for(2) == [{"text": "b"}] and t.script_for(3) == [{"text": "a"}]


def test_tools_files(proj):
    def tools_err(data) -> str:
        proj.write("tools.json", data if isinstance(data, str) else json.dumps(data))
        return err(proj, script=[{"text": "x"}])

    assert "no tools. botcage tests tool-calling bots, so it needs at least one." in tools_err([])
    assert "item 2 is in Anthropic format but item 1 is OpenAI Chat. Use one format." in tools_err(
        [CHAT_TOOLS[0], anthropic_tools(CHAT_TOOLS)[1]])
    assert "item 1 (web_search) is a built-in server tool." in tools_err([{"type": "web_search"}])
    assert "item 1: tool names may use letters, digits, _ and -, up to 64 characters." in tools_err(
        [{"type": "function", "function": {"name": "bad name"}}])
    assert "two tools are named get_order." in tools_err([CHAT_TOOLS[0], CHAT_TOOLS[0]])
    assert "tools file is not valid JSON" in tools_err("[")


def test_tools_formats_and_conversion(proj):
    resp = [{"type": "function", "name": t["function"]["name"], **({"parameters": t["function"]["parameters"]}
                                                                    if "parameters" in t["function"] else {})}
            for t in CHAT_TOOLS]
    proj.write("tools.json", json.dumps({"tools": resp}))
    t = proj.load(script=[{"text": "x"}])
    assert t.toolset.format == "responses" and t.provider == "openai_chat"
    wire = t.toolset.for_provider("openai_chat")
    assert wire[4] == {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}
    t = proj.load(provider="anthropic_messages", script=[{"text": "x"}])
    assert t.toolset.for_provider("anthropic_messages")[4] == {"name": "ping", "input_schema": {"type": "object", "properties": {}}}
    proj.write("tools.json", json.dumps(anthropic_tools(CHAT_TOOLS)))
    t = proj.load(script=[{"text": "x"}])
    assert t.provider == "anthropic_messages"


def test_botcage_yaml_nearest_and_shallow_merge(proj):
    proj.write("botcage.yaml", "model: m1\nparams: {temperature: 0, top_p: 1}\nlimits: {max_calls_per_run: 5}\n"
                               "pricing: {m1: {input_per_mtok: 1, output_per_mtok: 2}}\nrepeat: 3\n")
    t = proj.load(params={"temperature": 1}, script=[{"text": "x"}])
    assert t.model == "m1" and t.params == {"temperature": 1} and t.repeat == 3
    assert t.limits == {"max_tool_rounds_per_turn": 8, "max_calls_per_run": 5}
    assert t.pricing["m1"]["output_per_mtok"] == 2
    proj.write("botcage.yaml", "tools: x.json\n")
    assert "tools: unknown key." in err(proj, script=[{"text": "x"}])


def test_cli_validates_everything_first(proj, tmp_path):
    proj.test_file(script=[{"text": "x"}])
    proj.test_file(expect={})
    code, out, errtext = cli("check", str(tmp_path))
    assert code == 3 and out == ""
    assert "expect: expect has no checks; add at least one" in errtext
    assert errtext.strip().endswith("botcage: 1 problem; nothing ran.")


def test_zero_tests_and_duplicates(proj, tmp_path):
    (tmp_path / "empty").mkdir()
    code, _, e = cli("check", str(tmp_path / "empty"))
    assert code == 3 and "no tests found in" in e and "Test files end in .botcage.yaml." in e
    code, _, e = cli("check", str(tmp_path / "missing"))
    assert code == 3
    proj.test_file("a.botcage.yaml", name="Double Refund", script=[{"text": "x"}])
    proj.test_file("b.botcage.yaml", name="Double Refund", script=[{"text": "x"}])
    code, _, e = cli("validate", str(tmp_path))
    assert code == 3 and 'name: "Double Refund" is also used by' in e


def test_slug_clash(proj, tmp_path):
    proj.test_file("a.botcage.yaml", name="Double Refund", script=[{"text": "x"}])
    proj.test_file("b.botcage.yaml", name="double-refund", script=[{"text": "x"}])
    code, _, e = cli("validate", str(tmp_path))
    assert code == 3 and "would write the same transcript file. Rename one test." in e
