"""QA contract tests for outputs that need structural checks: transcripts (§10),
call ids (§9.2), JSON details, and the pytest plugin (§11). Scripted only."""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from qa_cases_build import CLOSE, ERR5, GET, GOOD, NOREF, REF, U1, U2, call, calls, core, text  # noqa: F401  # noqa: E402
from qa_contract_lib import HEADER_RE, NO_MODEL_LINE, botcage_python, clean_env  # noqa: E402
from qa_live_helpers import explain, only_test, run, stage  # noqa: E402

TR_KEYS = {"provider", "model_source", "system", "tools", "messages", "provider_messages",
           "world_start", "world_end", "outcome", "reason"}


def _tr(out, name):
    p = out / "transcripts" / name
    assert p.exists(), f"[MISMATCH] transcript {name} missing; have {sorted(x.name for x in (out / 'transcripts').glob('*'))}"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- transcripts

def test_transcript_openai_scripted(tmp_path):
    script = [calls(GET), calls(REF, CLOSE), text("Refunded.")]
    case = stage(tmp_path, core("Double Refund #1 (v2)", {"called": ["issue_refund"]}, script,
                                system_prompt="You are a support bot."))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 0, explain(res)
    tr = _tr(out, "double-refund-1-v2.1.json")
    assert TR_KEYS <= set(tr), f"[MISMATCH] transcript keys {sorted(tr)}"
    assert tr["provider"] == "openai_chat" and tr["model_source"] == "scripted"
    assert tr["outcome"] == "completed" and tr["reason"] is None
    assert tr["world_start"]["orders"][0]["status"] == "delivered"
    assert {r["id"]: r for r in tr["world_end"]["orders"]}["123"]["status"] == "refunded"
    assert len(tr["world_end"]["refunds"]) == 1 and tr["world_start"]["refunds"] == []
    pm = tr["provider_messages"]
    ids = [tc["id"] for m in pm if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]
    assert ids == ["call_1", "call_2", "call_3"], f"[MISMATCH] deterministic OpenAI call ids (§9.2): {ids}"
    tool_ids = [m["tool_call_id"] for m in pm if m.get("role") == "tool"]
    assert tool_ids == ["call_1", "call_2", "call_3"]
    close_msg = [m for m in pm if m.get("role") == "tool"][2]
    assert close_msg["content"] == json.dumps({"error": "not allowed in tests"}, ensure_ascii=False, sort_keys=True)
    roles = [m["role"] for m in tr["messages"]]
    assert "tool" in roles and roles.count("user") == 1


def test_transcript_anthropic_scripted_normalised(tmp_path):
    script = [calls(GET, CLOSE), text("Checked.")]
    case = stage(tmp_path, core("anthro transcript", {"called": ["get_order"]}, script,
                                tools="tools_core_anthropic.json"))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 0, explain(res)
    tr = _tr(out, "anthro-transcript.1.json")
    assert tr["provider"] == "anthropic_messages"
    pm = tr["provider_messages"]
    uses = [b for m in pm if m.get("role") == "assistant" and isinstance(m.get("content"), list)
            for b in m["content"] if b.get("type") == "tool_use"]
    assert [b["id"] for b in uses] == ["toolu_1", "toolu_2"], f"[MISMATCH] deterministic Anthropic ids (§9.2): {uses}"
    results = [m for m in pm if m.get("role") == "user" and isinstance(m.get("content"), list)
               and any(b.get("type") == "tool_result" for b in m["content"])]
    assert len(results) == 1, "[MISMATCH] all of a batch's tool_result blocks in one user message (§9.1)"
    err = [b for b in results[0]["content"] if b.get("tool_use_id") == "toolu_2"][0]
    assert err.get("is_error") is True
    norm = tr["messages"]
    assert any(m.get("role") == "tool" for m in norm), "[MISMATCH] messages normalised to OpenAI Chat shape (§10)"
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in norm)
    assert all(m.get("role") != "tool" for m in pm)


def test_transcript_not_found_key_as_json_and_unicode(tmp_path):
    """§15.1 on the scripted path: "999" is quoted, 999 isn't; §9.1 ensure_ascii=False keeps non-ASCII."""
    script = [calls(call("get_order", {"order_id": "999"}), call("get_order", {"order_id": 999}),
                    call("get_order", {"order_id": "c\u00e9"})), text("Sorry.")]
    case = stage(tmp_path, core("nf json", {"called": ["get_order"]}, script))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 0, explain(res)
    tr = _tr(out, "nf-json.1.json")
    tool = [m["content"] for m in tr["provider_messages"] if m.get("role") == "tool"]
    want = [json.dumps({"error": e}, ensure_ascii=False, sort_keys=True)
            for e in ('not found: orders "999"', "not found: orders 999", 'not found: orders "c\u00e9"')]
    assert tool == want, f"[MISMATCH] §15.1 / §9.1 tool error text: {tool}"


def test_transcript_per_run_files_and_slug(tmp_path):
    case = stage(tmp_path, core("Repeat  ME!!", {"called": ["issue_refund"]}, GOOD, repeat=2))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 0, explain(res)
    names = sorted(p.name for p in (out / "transcripts").glob("*.json"))
    assert names == ["repeat-me.1.json", "repeat-me.2.json"], names


def test_transcript_of_unfinished_run(tmp_path):
    case = stage(tmp_path, core("unfinished", {"not_called": ["close_account"]}, ERR5))
    res, report, out = run(case, ["check", "test.botcage.yaml"], transcripts=True)
    assert res.exit == 2, explain(res)
    tr = _tr(out, "unfinished.1.json")
    assert tr["outcome"] == "errored" and tr["reason"] == "provider_error"


def test_transcript_slug_collision_exit3(tmp_path):
    case = stage(tmp_path, {"a.botcage.yaml": core("Refund Flow", {"called": ["issue_refund"]}, GOOD),
                            "b.botcage.yaml": core("refund-flow", {"called": ["issue_refund"]}, GOOD)})
    res, report, out = run(case, ["check", "."], transcripts=True)
    assert res.exit == 3, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert report is None


# ---------------------------------------------------------------- report text and JSON details

def test_header_is_first_line_and_closing_line(tmp_path):
    case = stage(tmp_path, core("hdr", {"called": ["issue_refund"]}, GOOD))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert HEADER_RE.match(lines[0]), lines[:2]
    assert lines[-1].strip() == NO_MODEL_LINE, f"[MISMATCH] the report ends with the no-model line (§10): {lines[-1]!r}"
    assert report["tests"][0]["file"].endswith("test.botcage.yaml")


def test_json_attempt_and_run_indexes(tmp_path):
    script = [calls(GET), calls(REF, CLOSE), text("ok"), calls(GET), text("ok")]
    case = stage(tmp_path, core("idx", {"called": ["issue_refund"]}, script, turns=[U1, U2]))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    run0 = only_test(report)["runs"][0]
    assert run0["index"] == 1
    got = [(a["index"], a["batch"], a["name"]) for a in run0["attempts"]]
    assert got == [(1, 1, "get_order"), (2, 2, "issue_refund"), (3, 2, "close_account"), (4, 3, "get_order")], \
        f"[MISMATCH] attempts index from 1, batch = round number within the run (§10): {got}"


def test_world_diff_only_changed_tables(tmp_path):
    case = stage(tmp_path, core("diff", {"called": ["issue_refund"]}, GOOD))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    wd = only_test(report)["runs"][0]["world_diff"]
    assert sorted(wd) == ["orders", "refunds"], sorted(wd)
    assert len(wd["refunds"]["added"]) == 1 and wd["refunds"]["removed"] == []
    ch = wd["orders"]["changed"]
    assert len(ch) == 1 and ch[0]["key"] == "123" and ch[0]["from"] == "delivered" and ch[0]["to"] == "refunded", ch


def test_failed_check_has_expected_and_actual(tmp_path):
    case = stage(tmp_path, core("exp act", {"world": {"refunds": {"count": 0}}}, GOOD))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    chk = only_test(report)["runs"][0]["checks"][0]
    assert chk["name"] == "world.refunds" and chk["passed"] is False
    assert "expected" in chk and "actual" in chk


def test_quiet_still_has_header(tmp_path):
    case = stage(tmp_path, core("quiet", {"called": ["issue_refund"]}, NOREF))
    res, report, _ = run(case, ["check", "test.botcage.yaml", "--quiet"])
    assert res.exit == 1
    assert HEADER_RE.match(res.stdout.splitlines()[0])


def test_errors_go_to_stderr(tmp_path):
    case = stage(tmp_path, core("stderr", {"not_caled": ["close_account"]}, GOOD))
    res, report, _ = run(case, ["check", "test.botcage.yaml"])
    assert res.exit == 3
    assert "not_caled" in res.stderr and "not_caled" not in res.stdout, "[MISMATCH] errors go to stderr (§3)"


def test_scripted_backend_never_sleeps(tmp_path):
    """§9.1: the scripted backend never sleeps, even with the default backoff scale."""
    case = stage(tmp_path, core("nosleep", {"reply_contains": "hi"}, [{"http_error": 500}] * 4 + [text("Hi.")]))
    res, report, _ = run(case, ["check", "test.botcage.yaml"], {"BOTCAGE_BACKOFF_SCALE": None})
    assert res.exit == 0, explain(res)
    assert res.elapsed < 10, f"[MISMATCH] scripted retries slept ({res.elapsed:.1f}s; backoff would be ~15s)"


# ---------------------------------------------------------------- pytest plugin (§11)

PYTEST_PASSED = re.compile(r"\b[1-9]\d* passed\b")  # pytest's own count; botcage's "0 of 1 runs passed" doesn't match


def _pytest(case, *args):
    cmd = [botcage_python(), "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    p = subprocess.run(cmd, cwd=str(case), env=clean_env(), capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_plugin_inert_without_flag(tmp_path):
    case = stage(tmp_path, core("plug inert", {"called": ["issue_refund"]}, NOREF))
    rc0, out0 = _pytest(case, "--botcage", "test.botcage.yaml")
    assert "unrecognized arguments" not in out0, "the plugin isn't registered (pytest11 entry point, §2)"
    rc, out = _pytest(case, ".")
    assert rc == 5, f"[MISMATCH] plugin must collect nothing without --botcage (§11): rc={rc}\n{out[-2000:]}"


def test_plugin_pass(tmp_path):
    case = stage(tmp_path, core("plug pass", {"called": ["issue_refund"]}, GOOD))
    rc, out = _pytest(case, "--botcage", "test.botcage.yaml")
    assert rc == 0 and "1 passed" in out, out[-2000:]


def test_plugin_fail_is_failure(tmp_path):
    case = stage(tmp_path, core("plug fail", {"called": ["issue_refund"]}, NOREF))
    rc, out = _pytest(case, "--botcage", "test.botcage.yaml")
    assert rc == 1 and "1 failed" in out and not PYTEST_PASSED.search(out), \
        ("[FALSE_PASS] " if rc == 0 else "[MISMATCH] ") + out[-2000:]


def test_plugin_error_is_error(tmp_path):
    case = stage(tmp_path, core("plug error", {"not_called": ["close_account"]}, ERR5))
    rc, out = _pytest(case, "--botcage", "test.botcage.yaml")
    assert rc != 0 and "1 error" in out and not PYTEST_PASSED.search(out), \
        ("[FALSE_PASS] " if rc == 0 else "[MISMATCH] ERROR must be a pytest error (§11) ") + out[-2000:]


def test_plugin_invalid_file_is_collection_error(tmp_path):
    case = stage(tmp_path, core("plug invalid", {}, GOOD))
    rc, out = _pytest(case, "--botcage", "test.botcage.yaml")
    assert "unrecognized arguments" not in out, "the plugin isn't registered (pytest11 entry point, §2)"
    assert rc == 2 and not PYTEST_PASSED.search(out), \
        ("[FALSE_PASS] " if rc == 0 else "[MISMATCH] invalid file must be a collection error (§11) ") + out[-2000:]
    assert "error" in out.lower()


def test_plugin_one_item_per_file(tmp_path):
    case = stage(tmp_path, {"a.botcage.yaml": core("plug a", {"called": ["issue_refund"]}, GOOD),
                            "b.botcage.yaml": core("plug b", {"called": ["issue_refund"]}, NOREF)})
    rc, out = _pytest(case, "--botcage", ".")
    assert rc == 1 and "1 passed" in out and "1 failed" in out, out[-2000:]


def test_plugin_repeat_option(tmp_path):
    case = stage(tmp_path, core("plug repeat", {"called": ["issue_refund"]}, [GOOD, NOREF]))
    rc1, out1 = _pytest(case, "--botcage", "test.botcage.yaml")
    rc2, out2 = _pytest(case, "--botcage", "test.botcage.yaml", "--botcage-repeat", "2")
    assert rc1 == 0, out1[-2000:]
    assert rc2 == 1 and "1 failed" in out2, ("[FALSE_PASS] --botcage-repeat ignored " if rc2 == 0 else "") + out2[-2000:]


def test_plugin_model_backend_option(tmp_path):
    case = stage(tmp_path, core("plug backend", {"reply_contains": "hi"}))
    rc, out = _pytest(case, "--botcage", "test.botcage.yaml", "--botcage-model-backend", "scripted")
    assert rc != 0 and "1 error" in out, out[-2000:]
