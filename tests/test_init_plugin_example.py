# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`init` (SPEC §12), the pytest plugin (§11), the README example (§14), and the small pieces under them."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest
from conftest import CHAT_TOOLS, cli

from botcage.checks import in_order, max_matching, strict_order
from botcage.errors import ToolError, WorldMisuse
from botcage.values import jeq, loose_eq
from botcage.world import World

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "double_refund"


# ---- init -------------------------------------------------------------------------------------------------


def test_init_writes_all_three_then_refuses(tmp_path):
    tools = [*CHAT_TOOLS,
             {"type": "function", "function": {"name": "delete-item", "parameters": {"type": "object",
                                                                                      "properties": {"item_id": {}}}}},
             {"type": "function", "function": {"name": "import", "parameters": {"type": "object", "properties": {
                 "class": {}, "x": {}}, "required": ["x"]}}}]
    (tmp_path / "tools.json").write_text(json.dumps(tools))
    out = tmp_path / "bots"
    code, text, _ = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(out))
    assert code == 0
    assert text.startswith("Wrote world.yaml, fakes.py and example.botcage.yaml for 7 tools (openai_chat).")
    assert "  3. Run botcage validate, then botcage check." in text
    fakes = (out / "fakes.py").read_text()
    assert "#   get_order: {read: <table>, by: order_id}" in fakes
    assert "#   delete-item: {delete: <table>, by: item_id}" in fakes
    assert "def delete_item(world, item_id=None):" in fakes
    assert "def import_(world, x, **args):" in fakes
    assert '# No guess from the name. See "Fakes" in the README.' in fakes
    assert 'raise NotImplementedError("write a fake for delete-item")' in fakes
    compile(fakes, "fakes.py", "exec")
    yaml = (out / "example.botcage.yaml").read_text()
    assert "tools: ../tools.json" in yaml and 'delete-item: {python: "fakes.py:delete_item"}' in yaml
    # the commented script example fills in the first tool's first required field
    assert '#   - tool_calls: [{name: get_order, args: {order_id: "1"}}]' in yaml
    # it fails check until a check is added: that's intended
    code, _, err = cli("validate", str(out))
    assert code == 3 and "expect: expect has no checks; add at least one" in err
    # all or none
    (out / "world.yaml").unlink()
    code, _, err = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(out))
    assert code == 3
    assert err.strip() == ("botcage init: fakes.py and example.botcage.yaml already exist; nothing was written. "
                           "Move them, or use --out DIR.")
    assert not (out / "world.yaml").exists()


def test_init_stub_runs_as_fake_crashed(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps(CHAT_TOOLS[:1]))
    assert cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path))[0] == 0
    y = tmp_path / "example.botcage.yaml"
    y.write_text(y.read_text().replace("expect: {}", "expect: {called: [get_order]}")
                 + "script:\n  - tool_calls: [{name: get_order, args: {order_id: '1'}}]\n  - text: ok\n")
    code, out, _ = cli("check", str(tmp_path))
    assert code == 2
    assert ("run 1: errored, fake_crashed  get_order still has the stub that init wrote. Write it in fakes.py, or "
            "replace it with a one-line fake in the test file.") in out
    stub_line = next(i for i, x in enumerate((tmp_path / "fakes.py").read_text().splitlines(), 1) if "NotImplementedError" in x)
    assert f'fakes.py", line {stub_line}, in get_order' in out
    assert "checks not run: errored" in out


def test_init_script_example_parses_once_uncommented(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps([CHAT_TOOLS[4], CHAT_TOOLS[1]]))  # ping has no required fields
    assert cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path))[0] == 0
    y = tmp_path / "example.botcage.yaml"
    text = y.read_text()
    assert "#   - tool_calls: [{name: ping, args: {}}]" in text
    text = text.replace("expect: {}", "expect: {called: [ping]}").replace("# script:", "script:")
    text = text.replace("#   - tool_calls", "  - tool_calls").replace('#   - text: "Done."', '  - text: "Done."')
    y.write_text(text)
    assert cli("validate", str(tmp_path))[0] == 0


def test_init_anthropic_default_provider_and_bad_tools(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps([{"name": "a", "input_schema": {"type": "object"}}]))
    code, text, _ = cli("init", "--tools", str(tmp_path / "tools.json"), "--out", str(tmp_path / "o"))
    assert code == 0 and "(anthropic_messages)" in text
    (tmp_path / "bad.json").write_text("[]")
    assert cli("init", "--tools", str(tmp_path / "bad.json"), "--out", str(tmp_path / "p"))[0] == 3


# ---- pytest plugin ------------------------------------------------------------------------------------------


def _plugin_project(pytester, verdict_script):
    pytester.makefile(".json", tools=json.dumps(CHAT_TOOLS[:2]))
    pytester.makepyfile(fakes="def issue_refund(world, order_id, amount):\n"
                              "    return world.append('refunds', {'order_id': order_id, 'amount': amount})\n")
    pytester.makepyfile(test_plain="def test_ok():\n    assert True\n")
    bots = pytester.mkdir("bots")
    for name, script in verdict_script.items():
        (bots / f"{name}.botcage.yaml").write_text(json.dumps({
            "name": name, "tools": "../tools.json", "world": {"orders": [], "refunds": []},
            "fakes": {"get_order": {"read": "orders", "by": "order_id"}, "issue_refund": {"python": "../fakes.py:issue_refund"}},
            "turns": [{"user": "hi"}], "expect": {"world": {"refunds": {"count": 1}}}, "script": script}))
    return bots


REFUND_STEP = {"tool_calls": [{"name": "issue_refund", "args": {"order_id": "1", "amount": 1}}]}


def test_plugin_inert_without_flag(pytester):
    _plugin_project(pytester, {"good": [REFUND_STEP, {"text": "x"}]})
    res = pytester.runpytest()
    res.assert_outcomes(passed=1)


def test_plugin_pass_fail_error(pytester):
    _plugin_project(pytester, {
        "good": [REFUND_STEP, {"text": "x"}],
        "bad": [{"text": "x"}],
        "broken": [{"http_error": 400}],
    })
    res = pytester.runpytest("--botcage", "bots", "test_plain.py")
    res.assert_outcomes(passed=2, failed=1, errors=1)
    res.stdout.fnmatch_lines(["*errored, provider_error  HTTP 400 from the scripted model*", "*world.refunds: expected 1 row, got 0*"])


def test_plugin_repeat_and_backend(pytester):
    _plugin_project(pytester, {"good": [REFUND_STEP, {"text": "x"}]})
    res = pytester.runpytest("--botcage", "bots", "--botcage-repeat", "3",
                             "--botcage-model-backend", "scripted", "-rA", "-o", "junit_family=xunit1",
                             "--junitxml", "j.xml")
    res.assert_outcomes(passed=2)
    junit = (pytester.path / "j.xml").read_text()
    assert 'name="botcage.mode" value="prompt, app code not run"' in junit
    assert 'name="botcage.model_source" value="scripted"' in junit


def test_plugin_invalid_file_is_collection_error(pytester):
    bots = _plugin_project(pytester, {"good": [REFUND_STEP, {"text": "x"}]})
    (bots / "bad.botcage.yaml").write_text("name: bad\nnope: 1\n")
    res = pytester.runpytest("--botcage", "bots")
    res.assert_outcomes(errors=1)  # pytest stops on collection errors, as it does for broken test modules
    res.stdout.fnmatch_lines(["*nope: unknown key*"])


def test_plugin_missing_key_is_collection_error(pytester, monkeypatch):
    bots = _plugin_project(pytester, {"good": [REFUND_STEP, {"text": "x"}]})
    data = json.loads((bots / "good.botcage.yaml").read_text())
    del data["script"]
    data["model"] = "m"
    (bots / "good.botcage.yaml").write_text(json.dumps(data))
    res = pytester.runpytest("--botcage", "bots")
    res.assert_outcomes(errors=1)
    res.stdout.fnmatch_lines(["*OPENAI_API_KEY is not set*"])


# ---- the README example (SPEC §14): both claims hold ----------------------------------------------------------


def test_example_mock_version_passes():
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(EXAMPLE / "test_with_mocks.py")],
                         capture_output=True, text=True, cwd=EXAMPLE)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "1 passed" in res.stdout


def test_example_botcage_catches_double_refund(monkeypatch):
    monkeypatch.chdir(ROOT)
    code, out, _ = cli("check", "examples/double_refund/")
    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "botcage 0.2.0 · mode: prompt, app code not run"
    assert "      model: scripted (not called)" in lines
    assert "        FAIL world.refunds: expected 1 row, got 2" in lines
    assert lines[-1] == "No model was called. These results check your tests, not your bot."


def test_example_matches_readme_console_block(monkeypatch):
    readme = (ROOT / "README.md").read_text()
    block = readme.split("$ uvx botcage check double_refund.botcage.yaml\n", 1)[1].split("```", 1)[0]
    monkeypatch.chdir(EXAMPLE)
    _, out, _ = cli("check", "double_refund.botcage.yaml")
    assert out == block


# ---- values, world and matching helpers ---------------------------------------------------------------------


def test_value_equality():
    assert jeq(40, 40.0) and not jeq(True, 1) and not jeq("123", 123) and not jeq(None, 0)
    assert jeq({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]})
    assert not jeq({"a": None}, {}) and not jeq([1, 2], [2, 1])
    assert loose_eq("123", 123) and loose_eq("1.5e2", 150) and not loose_eq("0x10", 16) and not loose_eq("01", 1)
    assert loose_eq(12345678901234567890, "12345678901234567890")
    assert not loose_eq(12345678901234567890, "12345678901234567891")


def test_world_api():
    w = World({"orders": [{"id": "1", "s": "a"}], "refunds": [{"id": "refunds_1"}]}, {}, "2026-01-01T00:00:00Z")
    assert w.now == "2026-01-01T00:00:00Z"
    row = w.get("orders", "1")
    row["s"] = "changed"
    assert w.get("orders", "1")["s"] == "a"  # copies, never the stored row
    assert w.new_id("refunds") == "refunds_2"  # skips a value already present
    assert w.append("refunds", {"x": 1})["id"] == "refunds_3"
    assert w.append("audit", {"x": 1})["id"] == "audit_1"  # new tables are allowed
    with pytest.raises(WorldMisuse):
        w.find("audit")  # but can't be read: only declared tables
    with pytest.raises(ToolError, match='not found: orders 1'):
        w.get("orders", 1)
    with pytest.raises(ToolError, match="duplicate key"):
        w.append("orders", {"id": "1"})
    with pytest.raises(ToolError, match="invalid key"):
        w.append("orders", {"id": None})
    assert w.update("orders", "1", id="1", s="b") == {"id": "1", "s": "b"}
    with pytest.raises(WorldMisuse):
        w.update("orders", "1", id="2")
    assert w.find("orders", s="b") == [{"id": "1", "s": "b"}]
    w.delete("orders", "1")
    with pytest.raises(ToolError):
        w.delete("orders", "1")


def test_matching_helpers():
    assert max_matching(2, 2, lambda i, j: (i, j) in {(0, 0), (0, 1), (1, 0)}) == 2
    assert in_order(["a", "b", "a"], [["b", "a"], ["a"]])
    assert not in_order(["a", "a"], [["a"]])
    assert strict_order(["a", "b"], [["b", "a"]]) and not strict_order(["a", "b"], [["a"], ["b"], ["c"]])
