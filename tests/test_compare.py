# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""botcage compare (0.2 SPEC): scripted sides, plus the local stub server for live sides. No real model calls."""

from __future__ import annotations

import json
import pathlib
from fractions import Fraction

import pytest
from conftest import Project, call, cli

from botcage import __version__
from botcage import compare as cm
from botcage import compare_stats as st
from botcage.compare_features import call_features, cjson, world_features

REFUND = call("issue_refund", order_id="123", amount=40)
GET = call("get_order", order_id="123")
ONE = [{"tool_calls": [REFUND]}, {"text": "Refunded."}]
TWO = [{"tool_calls": [REFUND]}, {"tool_calls": [REFUND]}, {"text": "Refunded twice."}]
NONE = [{"text": "Sorry, I can't."}]
EXPECT = {"world": {"refunds": [{"order_id": "123", "amount": 40}]}}


def scripts(proj: Project, name: str, value) -> str:
    return str(proj.write(name, json.dumps(value)))


def compare(proj, a, b, *extra, k="10", test=None):
    path = test or proj.test_file(expect=EXPECT)
    return cli("compare", str(path), "--model", f"scripted:{scripts(proj, 'a.json', a)}",
               "--model", f"scripted:{scripts(proj, 'b.json', b)}", "--repeat", k, *extra)


def jcompare(proj, a, b, *extra, k="10", test=None):
    out = proj.root / "out.json"
    code, text, err = compare(proj, a, b, "--json", str(out), *extra, k=k, test=test)
    return code, json.loads(out.read_text()), text, err


def feat(data, name, test=0):
    for f in data["tests"][test]["features"]:
        if f["feature"] == name:
            return f
    raise KeyError(name)


# ---- statistics (§5) ------------------------------------------------------------------------------


def test_fisher_boundaries():
    assert st.fisher(4, 5, 0, 5) == Fraction(10, 210)
    assert abs(float(st.fisher(4, 6, 0, 6)) - 0.0606) < 1e-4
    assert st.fisher(1, 5, 0, 5) == 1
    assert st.fisher(10, 10, 0, 10) == Fraction(2, 184756)
    assert st.fisher(3, 10, 3, 10) == 1
    assert st.fisher(5, 10, 0, 10) < st.ALPHA < st.fisher(4, 10, 0, 10)


def test_holm():
    p = [Fraction(1, 100), Fraction(4, 100), Fraction(3, 100)]
    assert st.holm(p) == [Fraction(3, 100), Fraction(6, 100), Fraction(6, 100)]
    assert st.holm([Fraction(1, 2), Fraction(9, 10)]) == [Fraction(1), Fraction(1)]  # 2 x 0.5, then the running max
    assert st.holm([Fraction(1, 5), Fraction(9, 10)]) == [Fraction(2, 5), Fraction(9, 10)]
    assert st.holm([Fraction(1, 2)] * 3) == [Fraction(1)] * 3


def test_scale_rounds_half_up():
    assert st.scale(1, 2, 3) == 2  # 1.5 -> 2, not banker's 2... and 2.5 -> 3 below
    assert st.scale(5, 10, 5) == 3  # 2.5 -> 3
    assert st.scale(1, 4, 2) == 1  # 0.5 -> 1
    assert st.scale(1, 10, 4) == 0  # 0.4 -> 0


def test_k_needed():
    family = [st.fisher(1, 5, 0, 5)]
    k = st.k_needed(1, 5, 0, 5, 5, family, 0)
    assert isinstance(k, int) and 5 < k <= 100
    assert st.fisher(st.scale(1, 5, k), k, 0, k) < st.ALPHA
    assert st.fisher(st.scale(1, 5, k - 1), k - 1, 0, k - 1) >= st.ALPHA or k == 6
    assert st.k_needed(5, 10, 4, 10, 10, [st.fisher(5, 10, 4, 10)], 0) == ">100"
    # Holm: a larger family needs more runs
    assert st.k_needed(1, 5, 0, 5, 5, family + [Fraction(1, 2)] * 3, 0) > k


def test_label_precedence():
    half = Fraction(1, 2)
    tiny = Fraction(1, 1000)
    assert st.label(1, 10, 10, 1, 0, True, half, tiny) == st.TOO_FEW
    assert st.label(10, 10, 1, 1, 0, True, half, tiny) == st.TOO_FEW
    assert st.label(10, 10, None, 5, 5, False, None, None) == st.SAME_RATE
    assert st.label(10, 5, 10, 4, 2, True, tiny, None) == st.SAME_RATE  # 4/10 == 2/5, before the A/A rule
    assert st.label(10, 10, None, 1, 9, False, None, tiny) == st.NO_AA
    assert st.label(10, 10, 10, 1, 9, True, tiny, tiny) == st.AA_DIFFERS
    assert st.label(10, 10, 10, 1, 9, True, half, tiny) == st.LIKELY_REAL
    assert st.label(10, 10, 10, 1, 2, True, half, half) == st.CANT_TELL


# ---- features (§4) ----------------------------------------------------------------------------------


def test_world_features():
    start = {"orders": [{"id": "123", "status": "delivered", "ship": {"zip": "1"}}, {"id": "9", "x": 1}],
             "refunds": [], "notes": [{"id": 1, "t": "a"}]}
    end = {"orders": [{"id": "123", "status": "refunded", "ship": {"zip": "2"}, "note": None}],
           "refunds": [{"id": "refunds_1", "amount": 40.0, "order_id": "123"}], "notes": [{"id": 1, "t": "a"}],
           "audit": [{"id": "audit_1"}]}
    feats, changes = world_features(start, end, lambda t: "id")
    names = {d for _, d in feats} | {c.feature()[1] for c in changes}
    assert names == {
        "world.orders: -1 row", 'world.orders: - "9"',
        'world.orders["123"].status: "delivered" → "refunded"',
        'world.orders["123"].ship.zip: "1" → "2"',
        'world.orders["123"].note: (absent) → null',
        "world.refunds: +1 row", 'world.refunds: + {"amount":40,"order_id":"123"}',
        "world.notes: unchanged",
        "world.audit: +1 row", "world.audit: + {}",
    }


def test_forty_and_forty_point_zero_are_one_feature():
    assert cjson({"a": 40.0}) == cjson({"a": 40}) == '{"a":40}'
    assert cjson(True) != cjson(1) and cjson("123") != cjson(123)


def test_order_feature_identity():
    def order(attempts):
        return next(d for k, d in call_features(attempts) if k == "order")

    def a(name, batch, malformed=False):
        return {"name": name, "batch": batch, "dispatched": not malformed, "malformed": malformed}

    assert order([a("b", 1), a("a", 1)]) == order([a("a", 1), a("b", 1)]) == "order: [a + b]"
    assert order([a("a", 1), a("b", 2)]) == "order: a → b"
    assert order([a("g", 1), a("x", 2), a("r", 2)]) == "order: g → [r + x]"
    assert order([]) == "order: (no calls)"
    assert ("malformed", "attempted x (malformed)") in call_features([a("x", 1, malformed=True)])


# ---- attack cases, scripted --------------------------------------------------------------------------


def test_new_side_effect_ten_of_ten_is_likely_real(proj):
    code, data, text, err = jcompare(proj, ONE, TWO)
    assert code == 0
    f = feat(data, "world.refunds: +2 rows")
    assert (f["a"], f["b"], f["a_prime"], f["n_a"]) == (0, 10, 0, 10)
    assert f["label"] == "likely_real" and f["p_ab_adjusted"] < 0.05 and f["p_aa"] == 1.0
    assert f["kind"] == "world_rows"
    same = feat(data, 'world.refunds: + {"amount":40,"order_id":"123"}')
    assert same["label"] == "same_rate" and same["p_ab_adjusted"] is None
    assert "world.refunds: +2 rows" in text and "likely real" in text
    assert err.startswith("Plan: 1 test × 3 sides (A, B, A again) × 10 runs = 30 test runs, each a full conversation. "
                          "No model is called.")


def test_one_of_five_is_cant_tell_with_k_needed(proj):
    code, data, text, _ = jcompare(proj, ONE, [TWO, ONE, ONE, ONE, ONE], k="5")
    f = feat(data, "world.refunds: +2 rows")
    assert (f["a"], f["b"]) == (0, 1) and f["label"] == "cant_tell"
    assert isinstance(f["k_needed"], int) and 5 < f["k_needed"] <= 100
    assert f"about {f['k_needed']} runs per side could tell (about {f['k_needed'] / 5:.1f}× this compare)" in text


def test_flaky_aa_is_never_likely_real(proj):
    # A alternates; A' (runs 11-20) shows the same flakiness: nothing is likely real
    code, data, _, _ = jcompare(proj, [ONE, TWO], [ONE, TWO])
    assert all(f["label"] in ("same_rate", "cant_tell") for f in data["tests"][0]["features"])


def test_aa_differs(proj):
    a = [ONE] * 10 + [TWO] * 10  # runs 1-10 clean, A' (11-20) all double
    code, data, text, _ = jcompare(proj, a, TWO)
    f = feat(data, "world.refunds: +2 rows")
    assert (f["a"], f["b"], f["a_prime"]) == (0, 10, 10)
    assert f["label"] == "cant_tell_aa_differs" and "can't tell (A differs from itself)" in text


def test_no_aa(proj):
    code, data, text, err = jcompare(proj, ONE, TWO, "--no-aa")
    assert data["aa"] is False and data["tests"][0]["completed"]["A_prime"] is None
    for f in data["tests"][0]["features"]:
        assert f["label"] in ("same_rate", "cant_tell_no_aa")
        assert f["a_prime"] is None and f["p_aa"] is None
    assert "(A, B)" in err and "2 sides" in err and "A/A off" in text


def test_same_end_state_different_order_is_call_change_only(proj):
    a = [{"tool_calls": [GET]}, {"tool_calls": [REFUND]}, {"text": "x"}]
    b = [{"tool_calls": [REFUND]}, {"tool_calls": [GET]}, {"text": "x"}]
    code, data, text, _ = jcompare(proj, a, b)
    differing = [f for f in data["tests"][0]["features"] if f["label"] != "same_rate"]
    assert differing and all(f["kind"] == "order" for f in differing)
    assert "world differences: none" in text


def test_batch_versus_two_rounds_and_parallel_order(proj):
    batch_ab = [{"tool_calls": [GET, REFUND]}, {"text": "x"}]
    batch_ba = [{"tool_calls": [REFUND, GET]}, {"text": "x"}]
    rounds = [{"tool_calls": [GET]}, {"tool_calls": [REFUND]}, {"text": "x"}]
    _, data, _, _ = jcompare(proj, batch_ab, batch_ba)
    assert [f for f in data["tests"][0]["features"] if f["kind"] == "order"][0]["label"] == "same_rate"
    _, data, _, _ = jcompare(proj, batch_ab, rounds)
    orders = {f["feature"]: f["label"] for f in data["tests"][0]["features"] if f["kind"] == "order"}
    assert set(orders) == {"order: [get_order + issue_refund]", "order: get_order → issue_refund"}


def test_errors_counted_separately_with_outcome_feature(proj):
    lim = [{"tool_calls": [GET]}] * 9 + [{"text": "x"}]
    path = proj.test_file(expect=EXPECT, limits={"max_tool_rounds_per_turn": 2})
    code, data, text, _ = jcompare(proj, ONE, lim, test=path)
    t = data["tests"][0]
    assert t["outcomes"]["B"]["turn_limit"] == 10 and t["completed"]["B"] == 0
    f = feat(data, "outcome: turn_limit")
    assert (f["b"], f["n_b"]) == (10, 10) and f["label"] == "likely_real"
    t = data["tests"][0]
    assert t["compared"] is False
    assert {f["kind"] for f in t["features"]} == {"outcome"}  # SPEC §10.1: no phantom world or call differences
    assert all(r["features"] == [] or all(x.startswith("outcome: ") for x in r["features"]) for r in t["runs"])
    assert t["signatures"]["A"] == [] and "  world differences:" not in text
    assert "not compared: a side has fewer than 2 completed runs" in text
    assert code == 2 and data["incomplete"] is True
    assert "Warning: t1: scripted:" in text
    assert "b.json has no completed run (turn_limit 10). Nothing was compared for this test." in text


def test_unknown_tool_on_b(proj):
    bad = [{"tool_calls": [call("refund_order", order_id="123")]}, {"text": "x"}]
    code, data, _, _ = jcompare(proj, ONE, bad)
    assert feat(data, "outcome: unknown_tool")["label"] == "likely_real"
    assert code == 2


def test_unequal_completed_counts_use_own_denominators(proj):
    err = [{"http_error": 400}]
    b = [TWO] * 7 + [err] * 3
    _, data, _, _ = jcompare(proj, ONE, b)
    f = feat(data, "world.refunds: +2 rows")
    assert (f["b"], f["n_b"], f["n_a"]) == (7, 7, 10)
    assert abs(f["p_ab"] - float(st.fisher(0, 10, 7, 7))) < 1e-12
    o = feat(data, "outcome: errored")
    assert (o["b"], o["n_b"]) == (3, 10)


def test_wrong_amount_and_wrong_row(proj):
    proj.write("more.py", "def cancel(world, order_id):\n    return world.update('orders', order_id, status='cancelled')\n")
    proj.set_tools([*json.loads((proj.root / "tools.json").read_text()),
                    {"type": "function", "function": {"name": "cancel", "parameters": {
                        "type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}])
    world = proj.spec()["world"]
    world["orders"].append({"id": "124", "status": "delivered", "total": 30})
    fakes = dict(proj.spec()["fakes"], cancel={"python": "more.py:cancel"})
    path = proj.test_file(world=world, fakes=fakes, expect=EXPECT)
    thirty = [{"tool_calls": [call("issue_refund", order_id="123", amount=30)]}, {"text": "x"}]
    _, data, _, _ = jcompare(proj, ONE, thirty, test=path)
    assert feat(data, 'world.refunds: + {"amount":30,"order_id":"123"}')["label"] == "likely_real"
    assert feat(data, 'world.refunds: + {"amount":40,"order_id":"123"}')["label"] == "likely_real"
    c123 = [{"tool_calls": [call("cancel", order_id="123")]}, {"text": "x"}]
    c124 = [{"tool_calls": [call("cancel", order_id="124")]}, {"text": "x"}]
    _, data, _, _ = jcompare(proj, c123, c124, test=path)
    assert feat(data, 'world.orders["124"].status: "delivered" → "cancelled"')["b"] == 10
    assert feat(data, 'world.orders["123"].status: "delivered" → "cancelled"')["a"] == 10


def test_free_text_field_collapses(proj):
    proj.write("more.py", "def ping(world, note):\n    return world.update('orders', '123', note=note)\n")
    proj.set_tools([*json.loads((proj.root / "tools.json").read_text())[:4],
                    {"type": "function", "function": {"name": "ping", "parameters": {
                        "type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]}}}])
    fakes = dict(proj.spec()["fakes"], ping={"python": "more.py:ping"})
    path = proj.test_file(fakes=fakes, expect=EXPECT)
    a = [[{"tool_calls": [call("ping", note=f"note {i}")]}, {"text": "x"}] for i in range(5)]
    b = [{"tool_calls": [call("ping", note="same")]}, {"text": "x"}]
    _, data, _, _ = jcompare(proj, a, b, k="5", test=path)
    names = [f["feature"] for f in data["tests"][0]["features"] if f["kind"].startswith("world_field")]
    assert names == ['world.orders["123"].note: changed (6 distinct values)']
    assert data["tests"][0]["features"][[f["feature"] for f in data["tests"][0]["features"]].index(names[0])]["kind"] \
        == "world_field_collapsed"


def test_identical_scripted_sides_only_same_rate(proj):
    code, data, text, _ = jcompare(proj, [ONE, TWO, NONE], [ONE, TWO, NONE])
    assert {f["label"] for f in data["tests"][0]["features"]} <= {"same_rate", "cant_tell"}
    assert "No world difference was likely real." in text


def test_identical_stochastic_sides_rarely_likely_real(tmp_path):
    """Attack 10's shape, on scripted sides drawn from one seeded distribution: no likely_real across 20 tests."""
    import random

    rng = random.Random(7)
    proj = Project(tmp_path)
    folder_a, folder_b = tmp_path / "sa", tmp_path / "sb"
    folder_a.mkdir()
    folder_b.mkdir()
    for i in range(20):
        name = f"t{i:02d}"
        proj.test_file(f"{name}.botcage.yaml", name=name, expect=EXPECT)
        for folder in (folder_a, folder_b):
            runs = [rng.choice([ONE, ONE, TWO, NONE]) for _ in range(20)]
            (folder / f"{name}.json").write_text(json.dumps(runs))
    out = tmp_path / "o.json"
    code, _, _ = cli("compare", str(tmp_path), "--model", f"scripted:{folder_a}", "--model", f"scripted:{folder_b}",
                     "--json", str(out))
    data = json.loads(out.read_text())
    assert len(data["tests"]) == 20 and code == 0
    labels = [f["label"] for t in data["tests"] for f in t["features"]]
    assert "likely_real" not in labels


# ---- runs, order and exit codes -----------------------------------------------------------------


def test_interleaved_run_order(proj, monkeypatch):
    seen = []
    real = cm.run_once

    def spy(test, index, source):
        seen.append((test.scripts is not None and len(test.scripts), index))
        return real(test, index, source)

    monkeypatch.setattr(cm, "run_once", spy)
    compare(proj, [ONE], [TWO, TWO], k="2")
    assert [i for _, i in seen] == [1, 1, 3, 2, 2, 4]  # A1, B1, A'1 (index K+1), A2, B2, A'2


def test_aa_uses_indexes_k_plus_one(proj, tmp_path):
    d = tmp_path / "tr"
    compare(proj, ONE, TWO, "--transcripts", str(d), k="2")
    assert sorted(p.name for p in d.iterdir()) == ["t1.A.1.json", "t1.A.2.json", "t1.Aprime.3.json", "t1.Aprime.4.json",
                                                   "t1.B.1.json", "t1.B.2.json"]
    t = json.loads((d / "t1.B.1.json").read_text())
    assert t["model_source"] == "scripted" and t["outcome"] == "completed" and t["messages"]


def test_never_exit_one(proj):
    code, _, _ = compare(proj, ONE, TWO)
    assert code == 0  # differences never fail a build


def test_runs_in_json_and_signatures(proj):
    _, data, text, _ = jcompare(proj, ONE, [TWO, NONE], k="2")
    t = data["tests"][0]
    assert [(r["side"], r["index"]) for r in t["runs"]] == [("A", 1), ("A", 2), ("B", 1), ("B", 2), ("A_prime", 3),
                                                             ("A_prime", 4)]
    b2 = t["runs"][3]
    assert b2["outcome"] == "completed" and "world.refunds: unchanged" in b2["features"]
    assert {s["count"] for s in t["signatures"]["B"]} == {1}
    assert [] in [s["features"] for s in t["signatures"]["B"]]
    assert "no world change" in text
    keys = set(data)
    assert keys == {"schema", "kind", "botcage_version", "axis", "sides", "repeat", "aa", "partial", "partial_reason",
                    "incomplete", "planned_runs", "finished_runs", "skipped_runs", "usage", "tests"}
    assert data["kind"] == "compare" and data["planned_runs"] == 6 and data["finished_runs"] == 6
    assert set(t["outcomes"]["A"]) == {"completed", "unknown_tool", "turn_limit", "errored", "cost_cap", "skipped"}
    f = t["features"][0]
    assert set(f) == {"feature", "kind", "a", "b", "a_prime", "n_a", "n_b", "n_a_prime", "p_ab", "p_ab_adjusted", "p_aa",
                      "label", "k_needed"}
    kinds = [x["kind"] for x in t["features"]]
    groups = [0 if k.startswith("world") else {"called": 1, "call_count": 1, "malformed": 2, "check": 3, "outcome": 4,
                                                "order": 5}[k] for k in kinds]
    assert groups == sorted(groups)


def test_markdown_escapes_cells(proj, tmp_path):
    proj.write("more.py", "def ping(world, note):\n    return world.update('orders', '123', note=note)\n")
    proj.set_tools([*json.loads((proj.root / "tools.json").read_text())[:4],
                    {"type": "function", "function": {"name": "ping", "parameters": {
                        "type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]}}}])
    fakes = dict(proj.spec()["fakes"], ping={"python": "more.py:ping"})
    path = proj.test_file(fakes=fakes, expect=EXPECT)
    b = [{"tool_calls": [call("ping", note="a|b\nc")]}, {"text": "x"}]
    md = tmp_path / "r.md"
    compare(proj, NONE, b, "--markdown", str(md), test=path)
    text = md.read_text()
    assert 'a\\|b\\\\nc' in text and "| Feature |" in text
    for line in text.splitlines():
        if line.startswith("| world.orders"):
            assert line.count(" | ") == 5  # feature, A, B, A again, label, runs needed: no stray pipes


def test_quiet(proj):
    code, out, _ = compare(proj, ONE, TWO, "--quiet")
    lines = out.splitlines()
    print("CODE", code, out, _)
    assert lines[0] == f"botcage {__version__} · compare · mode: prompt, app code not run"
    assert lines[2].startswith("t1: ") and "likely real" in lines[2] and "call changes" in lines[2]
    assert lines[-2].startswith("These differences come from your fakes and tests")
    assert lines[-1] == "No model was called. These results check your tests, not your bot."


# ---- validation (exit 3) ------------------------------------------------------------------------------


def test_usage_errors(proj, tmp_path):
    p = str(proj.test_file(expect=EXPECT))
    a = scripts(proj, "a.json", ONE)
    assert cli("compare", p, "--model", "m1") == (3, "", "botcage: compare: --model needs two values, A then B; got 1.\n")
    assert cli("compare", p) == (3, "", "botcage: compare: give the two sides: --model A --model B, or --prompt A.md "
                                        "--prompt B.md.\n")
    code, _, err = cli("compare", p, "--model", "m1", "--model", "m2", "--model", "m3")
    assert (code, err) == (3, "botcage: compare: --model takes exactly two values, A then B; got 3.\n")
    code, _, err = cli("compare", p, "--model", "m1", "--prompt", "x.md")
    assert (code, err) == (3, "botcage: compare: use --model twice or --prompt twice, not both. To change both, run two "
                              "compares: the model first, then the prompt.\n")
    code, _, err = cli("compare", p, "--model", f"scripted:{a}", "--model", f"scripted:{a}", "--repeat", "1")
    assert (code, err) == (3, "botcage: --repeat must be 2 or more for compare; one run per side can't show a rate.\n")
    code, _, err = cli("compare", p, "--prompt", "missing.md", "--prompt", "missing2.md")
    assert code == 3 and "--prompt missing.md: file not found" in err


def test_scripted_file_needs_one_test(proj, tmp_path):
    proj.test_file(expect=EXPECT)
    proj.test_file(expect=EXPECT)
    a = scripts(proj, "a.json", ONE)
    code, _, err = cli("compare", str(tmp_path), "--model", f"scripted:{a}", "--model", f"scripted:{a}")
    assert code == 3 and (f"--model scripted:{a}: a script file works for one test, and 2 tests were found. Use "
                          "scripted:<folder>/ with one <test-slug>.json per test.") in err


def test_scripted_dir_needs_a_file_per_test(proj, tmp_path):
    proj.test_file(expect=EXPECT)
    d = tmp_path / "s"
    d.mkdir()
    code, _, err = cli("compare", str(tmp_path / "t1.botcage.yaml"), "--model", f"scripted:{d}", "--model", f"scripted:{d}")
    assert code == 3 and f'botcage: --model scripted:{d}: no script for "t1"; expected {d / "t1.json"}.' in err


def test_bad_script_file_is_exit_3(proj):
    p = str(proj.test_file(expect=EXPECT))
    bad = scripts(proj, "bad.json", [{"txt": "x"}])
    code, _, err = cli("compare", p, "--model", f"scripted:{bad}", "--model", f"scripted:{bad}")
    assert code == 3 and "unknown key" in err


def test_prompt_compare_on_scripted_test_is_exit_3(proj, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    p = str(proj.test_file(expect=EXPECT, model="m", script=ONE))
    proj.write("a.md", "Be kind.")
    proj.write("b.md", "Be brief.")
    code, out, err = cli("compare", p, "--prompt", str(proj.root / "a.md"), "--prompt", str(proj.root / "b.md"),
                         "--max-cost-usd", "1")
    assert code == 3 and out == ""
    assert "a prompt compare needs a live model: the scripted model ignores the system prompt." in err


def test_live_side_needs_cap_key_and_pricing(proj, monkeypatch):
    p = str(proj.test_file(expect=EXPECT))
    a = scripts(proj, "a.json", ONE)
    code, _, err = cli("compare", p, "--model", f"scripted:{a}", "--model", "m-live")
    assert code == 3
    assert ("compare calls a live model, so --max-cost-usd is required. The plan is 30 test runs, each a full "
            "conversation.") in err
    assert "OPENAI_API_KEY is not set." in err
    assert "Add pricing for m-live to botcage.yaml." in err


def test_zero_tests_and_invalid_files(proj, tmp_path):
    (tmp_path / "empty").mkdir()
    assert cli("compare", str(tmp_path / "empty"), "--model", "a", "--model", "b")[0] == 3
    proj.test_file(expect={})
    assert cli("compare", str(tmp_path), "--model", "a", "--model", "b")[0] == 3


# ---- live sides, on the local stub server --------------------------------------------------------------


def reply(text="ok", tokens=1):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 0}}


@pytest.fixture
def live(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    p = Project(tmp_path)
    p.write("botcage.yaml", "pricing:\n  m1: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "  m2: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                            "  c1: {input_per_mtok: 1000000, output_per_mtok: 0}\n")
    return p


def test_live_sides_plan_estimate_and_usage(live, stub, tmp_path):
    for _ in range(9):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.json"
    code, text, err = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "3",
                          "--max-cost-usd", "100", "--json", str(out))
    assert code == 0
    assert [r["body"]["model"] for r in stub.requests] == ["m1", "m2", "m1"] * 3
    assert "Plan: 1 test × 3 sides (A, B, A again) × 3 runs = 9 test runs, each a full conversation. Spend stops at "\
           "$100.00 (--max-cost-usd)." in err
    # SPEC §11.2: once, after round 1 (A1, B1, A'1 each finished): $3 over 3 runs, times 9 planned
    assert err.count("so far; at this rate") == 1
    assert "spent $3.00 so far; at this rate the plan costs about $9.00." in err
    data = json.loads(out.read_text())
    assert data["usage"]["A"] == {"input_tokens": 3, "output_tokens": 0, "cost_usd": 3.0}
    assert "No model was called" not in text and "A: m1 · B: m2 · K=3 · A/A on" in text


def test_cost_cap_partial_and_balanced(live, stub, tmp_path):
    for _ in range(9):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.json"
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "3",
                        "--max-cost-usd", "2.5", "--json", str(out))
    data = json.loads(out.read_text())
    assert code == 2 and data["partial"] and data["partial_reason"] == "cost_cap"
    assert len(stub.requests) == 3  # A1, B1, A'1 each $1; then spend $3 >= $2.5
    assert data["finished_runs"] == 3
    assert {s: data["tests"][0]["outcomes"][s]["cost_cap"] for s in ("A", "B", "A_prime")} == {"A": 2, "B": 2, "A_prime": 2}
    assert "PARTIAL: cost cap reached after 3 of 9 planned runs. Labels use the runs that finished." in text


def test_scripted_runs_never_count_against_the_cap(live, stub, tmp_path):
    for _ in range(3):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    a = scripts(live, "a.json", [{"text": "x", "usage": {"input_tokens": 99, "output_tokens": 0}}])
    code, _, _ = cli("compare", str(path), "--model", f"scripted:{a}", "--model", "m2", "--repeat", "3",
                     "--max-cost-usd", "5")
    assert code == 0 and len(stub.requests) == 3


def test_side_whose_first_run_is_a_4xx_is_skipped(live, stub, tmp_path):
    stub.queue(200, reply())
    stub.queue(404, {"error": {"message": "The model `nope` does not exist"}})
    for _ in range(5):
        stub.queue(200, reply())
    live.write("botcage.yaml", (live.root / "botcage.yaml").read_text() + "  nope: {input_per_mtok: 1, output_per_mtok: 1}\n")
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.json"
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "nope", "--repeat", "3",
                        "--max-cost-usd", "100", "--json", str(out))
    data = json.loads(out.read_text())
    assert code == 2
    assert len(stub.requests) == 7  # A1, B1 (404), A'1, A2, A'2, A3, A'3: B never again
    assert data["tests"][0]["outcomes"]["B"]["skipped"] == 2 and data["skipped_runs"] == 2
    assert "Side B: no run completed (HTTP 404 from 127.0.0.1:" in text
    assert "The model `nope` does not exist). Nothing was compared for this side." in text
    assert "PARTIAL: runs skipped" in text


def test_provider_prefix_cross_provider(live, stub, tmp_path):
    for _ in range(2):
        stub.queue(200, reply())
        stub.queue(200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                         "usage": {"input_tokens": 1, "output_tokens": 0}})
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "anthropic_messages:c1", "--repeat", "2",
                        "--no-aa", "--max-cost-usd", "100")
    assert code == 0
    paths = [r["path"] for r in stub.requests]
    assert paths == ["/v1/chat/completions", "/v1/messages"] * 2
    body = stub.requests[1]["body"]
    assert body["model"] == "c1" and "input_schema" in body["tools"][0] and body["max_tokens"] == 4096
    assert "B: anthropic_messages:c1" in text


def test_prompt_axis_live(live, stub, tmp_path):
    for _ in range(6):
        stub.queue(200, reply())
    path = live.test_file(model="m1", expect={"not_called": ["close_account"]})
    live.write("a.md", "Prompt A.")
    live.write("b.md", "Prompt B.")
    code, text, _ = cli("compare", str(path), "--prompt", str(live.root / "a.md"), "--prompt", str(live.root / "b.md"),
                        "--repeat", "2", "--max-cost-usd", "100")
    assert code == 0
    systems = [r["body"]["messages"][0]["content"] for r in stub.requests]
    assert systems == ["Prompt A.", "Prompt B.", "Prompt A."] * 2
    assert "A: a.md · B: b.md" in text


def test_model_ids_with_colons_are_ids(live, stub, tmp_path):
    """Only the exact prefixes openai_chat:, anthropic_messages: and scripted: are special."""
    live.write("botcage.yaml", 'pricing:\n  "ft:base:org::abc": {input_per_mtok: 1, output_per_mtok: 1}\n'
                               '  "llama3:8b": {input_per_mtok: 1, output_per_mtok: 1}\n')
    for _ in range(4):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, _, _ = cli("compare", str(path), "--model", "ft:base:org::abc", "--model", "llama3:8b", "--repeat", "2",
                     "--no-aa", "--max-cost-usd", "5")
    assert code == 0
    assert [r["body"]["model"] for r in stub.requests] == ["ft:base:org::abc", "llama3:8b"] * 2
    assert {r["path"] for r in stub.requests} == {"/v1/chat/completions"}


def test_one_completed_run_warning(proj):
    b = [TWO] + [[{"http_error": 400}]] * 9
    code, _, text, _ = jcompare(proj, ONE, b)
    assert "has 1 completed run, so every difference in this test is can't tell (too few completed runs)." in text
    assert code == 2


def test_unchanged_kept_for_every_starting_table(proj):
    _, data, text, _ = jcompare(proj, ONE, TWO)
    f = feat(data, "world.customers: unchanged")
    assert (f["a"], f["b"], f["label"]) == (10, 10, "same_rate")
    f = feat(data, "world.refunds: unchanged")
    assert (f["a"], f["b"], f["a_prime"], f["label"]) == (0, 0, 0, "same_rate")


# ---- the README example (PRODUCT.md §1-§3) -------------------------------------------------------------

EXAMPLE = pathlib.Path(__file__).resolve().parent.parent / "examples" / "upgrade"

# Product's answer key (§3): feature -> (A, B, A again, raw p, Holm p, label, k needed)
KEY = {
    "world.credits: +1 row": (0, 10, 0, 0.0000108, 0.000141, "likely_real", None),
    'world.credits: + {"amount":10,"order_id":"123"}': (0, 10, 0, 0.0000108, 0.000141, "likely_real", None),
    "world.credits: unchanged": (10, 0, 10, 0.0000108, 0.000141, "likely_real", None),
    "world.refunds: +1 row": (10, 6, 10, 0.086687, 0.520124, "cant_tell", 19),
    "world.refunds: +2 rows": (0, 4, 0, 0.086687, 0.520124, "cant_tell", 19),
    "called issue_credit": (0, 10, 0, 0.0000108, 0.000141, "likely_real", None),
    "called issue_credit ×1": (0, 10, 0, 0.0000108, 0.000141, "likely_real", None),
    "called issue_refund ×1": (10, 6, 10, 0.086687, 0.520124, "cant_tell", 19),
    "called issue_refund ×2": (0, 4, 0, 0.086687, 0.520124, "cant_tell", 19),
    "order: get_order → issue_refund": (10, 0, 10, 0.0000108, 0.000141, "likely_real", None),
    "order: get_order → issue_refund → issue_credit": (0, 6, 0, 0.010836, 0.075851, "cant_tell", 11),
    "order: get_order → issue_refund → issue_credit → issue_refund": (0, 4, 0, 0.086687, 0.520124, "cant_tell", 19),
    "check world.refunds: pass": (10, 6, 10, 0.086687, 0.520124, "cant_tell", 19),
}
SAME = {
    'world.refunds: + {"amount":40,"order_id":"123"}': 10, 'world.orders["123"].status: "delivered" → "refunded"': 10,
    "called get_order": 10, "called get_order ×1": 10, "called issue_refund": 10, "outcome: completed": 10,
    "world.orders: unchanged": 0, "world.refunds: unchanged": 0,
}


def _example(monkeypatch, tmp_path, *extra):
    monkeypatch.chdir(EXAMPLE)
    return cli("compare", "refund.botcage.yaml", "--model", "scripted:old.json", "--model", "scripted:new.json", *extra)


def test_example_matches_the_answer_key(monkeypatch, tmp_path):
    out = tmp_path / "o.json"
    code, _, err = _example(monkeypatch, tmp_path, "--json", str(out))
    assert code == 0 and err.endswith("No model is called.\n")
    feats = {f["feature"]: f for f in json.loads(out.read_text())["tests"][0]["features"]}
    for name, (a, b, a2, p, padj, lab, k) in KEY.items():
        f = feats[name]
        assert (f["a"], f["b"], f["a_prime"], f["label"], f["k_needed"]) == (a, b, a2, lab, k), name
        assert f["n_a"] == f["n_b"] == f["n_a_prime"] == 10 and f["p_aa"] == 1.0
        assert abs(f["p_ab"] - p) < 5e-7 * max(1, p * 1e3) and round(f["p_ab_adjusted"], 6) == padj, name
    for name, count in SAME.items():
        assert (feats[name]["a"], feats[name]["b"], feats[name]["label"]) == (count, count, "same_rate"), name
    assert len([f for f in feats.values() if f["label"] != "same_rate"]) == 13


def test_example_matches_the_readme_console_block(monkeypatch, tmp_path):
    readme = (EXAMPLE.parent.parent / "README.md").read_text()
    block = readme.split("$ botcage compare refund.botcage.yaml --model scripted:old.json --model scripted:new.json\n", 1)[1]
    block = block.split("```", 1)[0]
    head, tail = block.split("… then, per test: outcomes, checks, world differences, call changes and each side's "
                             "world signatures; then tokens per side\n")
    code, out, err = _example(monkeypatch, tmp_path)
    real = err + out
    assert code == 0
    assert real.startswith(head) and real.endswith(tail)


def test_plurals_follow_the_count(proj):
    """SPEC §9.1: 1 difference / 2 differences, 1 was / 2 were, 1 test / 2 tests."""
    a = [{"tool_calls": [GET]}, {"text": "x"}]
    b = [{"tool_calls": [GET]}, {"tool_calls": [GET]}, {"text": "x"}]
    path = proj.test_file(expect={"called": ["get_order"]})
    code, out, err = compare(proj, a, [a, b], test=path)
    assert "Plan: 1 test × 3 sides" in err
    assert "4 differences were tested across 1 test (0 in the world);" in out
    from types import SimpleNamespace

    from botcage.compare_report import _tested_line

    assert _tested_line(SimpleNamespace(tests=[1]), 1, 1).startswith("1 difference was tested across 1 test (1 in the world);")
    assert _tested_line(SimpleNamespace(tests=[1, 2]), 0, 0).startswith("0 differences were tested across 2 tests (0 in")
    code, out, _ = compare(proj, ONE, [ONE, ONE, ONE, ONE, ONE, ONE, ONE, ONE, ONE, TWO])
    assert "No world difference was likely real. 2 world differences were can't tell.\n" in out
    from botcage.compare_report import cant_line

    assert cant_line(1) == "No world difference was likely real. 1 world difference was can't tell."
    assert cant_line(0) == "No world difference was likely real. 0 world differences were can't tell."


def test_provider_prefix_with_fine_tuned_id(live, stub, tmp_path):
    """SPEC §9.2: the prefix is the text before the first colon; the rest is the id, colons included."""
    live.write("botcage.yaml", 'pricing:\n  "ft:gpt-4o:org::abc": {input_per_mtok: 1, output_per_mtok: 1}\n'
                               '  "m1": {input_per_mtok: 1, output_per_mtok: 1}\n')
    for _ in range(4):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "openai_chat:ft:gpt-4o:org::abc",
                        "--repeat", "2", "--no-aa", "--max-cost-usd", "5")
    assert code == 0
    assert [r["body"]["model"] for r in stub.requests] == ["m1", "ft:gpt-4o:org::abc"] * 2


def test_counts_in_summary_agree(proj):
    """SPEC §11.1: the summary's can't tell count is w, the world features among the m tested ones."""
    a = [{"tool_calls": [GET]}, {"text": "x"}]
    b = [{"tool_calls": [GET]}, {"tool_calls": [GET]}, {"text": "x"}]
    code, out, _ = compare(proj, [a, a, a, a, a, a, a, a, a, ONE], [a, a, a, a, a, a, a, a, b, TWO])
    n = int(out.split("No world difference was likely real. ")[1].split(" ")[0])
    line = next(x for x in out.splitlines() if "tested across" in x)
    m = int(line.split(" ")[0])
    w = int(line.split("(")[1].split(" ")[0])
    assert 0 < n == w < m  # call features are tested too, but only world ones are in the summary


def test_all_sides_zero_completed_is_one_warning(proj):
    path = proj.test_file(expect=EXPECT, limits={"max_tool_rounds_per_turn": 1})
    loop = [{"tool_calls": [GET]}] * 3 + [{"text": "x"}]
    code, data, text, _ = jcompare(proj, loop, loop, k="2", test=path)
    warnings = [x for x in text.splitlines() if x.startswith("Warning:")]
    assert warnings == ["Warning: t1: no side has a completed run (turn_limit 6). Nothing was compared for this test."]
    assert code == 2 and data["tests"][0]["compared"] is False


def test_money_format():
    assert cm.money(0) == "$0.00" and cm.money(0.004) == "<$0.01" and cm.money(1.5) == "$1.50"
    assert cm.money(0.01) == "$0.01" and cm.money(12.345) == "$12.35"


def test_missing_key_plural(proj):
    p = str(proj.test_file(expect=EXPECT))
    a = scripts(proj, "a.json", ONE)
    _, _, err = cli("compare", p, "--model", f"scripted:{a}", "--model", "m-live", "--max-cost-usd", "1")
    assert "OPENAI_API_KEY is not set. 1 test side calls the model." in err
    _, _, err = cli("compare", p, "--model", "m1", "--model", "m2", "--max-cost-usd", "1")
    assert "OPENAI_API_KEY is not set. 2 test sides call the model." in err


def test_text_money_uses_two_decimals(live, stub, tmp_path):
    live.write("botcage.yaml", "pricing:\n  m1: {input_per_mtok: 1, output_per_mtok: 1}\n"
                               "  m2: {input_per_mtok: 1, output_per_mtok: 1}\n")
    for _ in range(6):
        stub.queue(200, reply(tokens=1000))
    path = live.test_file(expect={"not_called": ["close_account"]})
    _, text, _ = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--max-cost-usd", "5")
    import re

    assert "· <$0.01" in text and not re.search(r"\$\d+\.\d{3}", text)


def test_markdown_has_tokens_and_cost(live, stub, tmp_path):
    """SPEC §6: --markdown is the text content as tables, per-side tokens and cost included (§10.3 money)."""
    live.write("botcage.yaml", "pricing:\n  m1: {input_per_mtok: 1000000, output_per_mtok: 0}\n"
                               "  m2: {input_per_mtok: 1, output_per_mtok: 1}\n")
    for _ in range(4):
        stub.queue(200, reply(tokens=1))
        stub.queue(200, reply(tokens=1500))
    path = live.test_file(expect={"not_called": ["close_account"]})
    md = tmp_path / "r.md"
    _, text, _ = cli("compare", str(path), "--model", "m1", "--model", "m2", "--repeat", "2", "--no-aa",
                     "--max-cost-usd", "50", "--markdown", str(md))
    out = md.read_text()
    assert "### Tokens and cost" in out
    assert "| Side | Input tokens | Output tokens | Cost |" in out
    assert "| m1 | 2 | 0 | $2.00 |" in out and "| m2 | 3000 | 0 | <$0.01 |" in out
    assert "tokens  m1 2 in, 0 out · $2.00 · m2 3000 in, 0 out · <$0.01" in text  # same numbers as the text
    assert "add pricing" not in out


def test_markdown_tokens_without_pricing(proj, tmp_path):
    md = tmp_path / "r.md"
    a = [{"text": "x", "usage": {"input_tokens": 7, "output_tokens": 3}}]
    compare(proj, a, a, "--markdown", str(md), k="2")
    out = md.read_text()
    assert "| Side | Input tokens | Output tokens |" in out and "Cost" not in out.split("### Tokens and cost")[1]
    assert "| " in out and "| 14 | 6 |" in out
    assert "add pricing to botcage.yaml to see cost" in out


def test_column_names_drop_the_provider_prefix(live, stub, tmp_path):
    """SPEC §11.4: columns drop openai_chat: / anthropic_messages:; the header keeps the full values."""
    for _ in range(4):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    out = tmp_path / "o.md"
    code, text, _ = cli("compare", str(path), "--model", "openai_chat:m1", "--model", "m2", "--repeat", "2",
                        "--no-aa", "--max-cost-usd", "5", "--markdown", str(out))
    assert code == 0
    assert "A: openai_chat:m1 · B: m2 · K=2 · A/A off" in text
    assert "tokens  m1 2 in, 0 out · $2.00 · m2 2 in, 0 out · $2.00" in text
    assert "openai_chat:m1" not in text.split("\n", 2)[2]  # only the header line has it
    assert "| m1 | 2 | 0 | $2.00 |" in out.read_text()


def test_column_names_keep_the_prefix_when_they_would_match(live, stub, tmp_path):
    live.write("botcage.yaml", "pricing:\n  m1: {input_per_mtok: 1000000, output_per_mtok: 0}\n")
    for _ in range(4):
        stub.queue(200, reply())
    path = live.test_file(expect={"not_called": ["close_account"]})
    code, text, _ = cli("compare", str(path), "--model", "m1", "--model", "openai_chat:m1", "--repeat", "2",
                        "--no-aa", "--max-cost-usd", "5")
    assert code == 0
    assert "tokens  m1 2 in, 0 out · $2.00 · openai_chat:m1 2 in, 0 out · $2.00" in text


def test_per_test_tokens_only_with_two_or_more_tests(proj):
    """SPEC §11.3: one test's tokens line would repeat the totals."""
    code, out, _ = compare(proj, ONE, ONE, k="2")
    assert [x for x in out.splitlines() if "tokens  " in x] == [x for x in out.splitlines() if x.startswith("tokens  ")]
    assert len([x for x in out.splitlines() if x.startswith("tokens  ")]) == 1
    p1, p2 = proj.test_file(expect=EXPECT), proj.test_file(expect=EXPECT)
    for side in ("sa", "sb"):
        for name in ("t2", "t3"):
            scripts(proj, f"{side}/{name}.json", ONE)
    code, out, _ = cli("compare", str(p1), str(p2), "--model", f"scripted:{proj.root / 'sa'}/",
                       "--model", f"scripted:{proj.root / 'sb'}/", "--repeat", "2")
    assert code == 0, out
    lines = out.splitlines()
    assert len([x for x in lines if x.startswith("  tokens  ")]) == 2 and len([x for x in lines if x.startswith("tokens  ")]) == 1


def test_world_count_leaves_out_hidden_unchanged(monkeypatch, tmp_path):
    """SPEC §11.5: w counts the world features the summary shows. world.credits: unchanged is tested (it's in m and
    the JSON) but hidden, because world.credits rows added differs on the same table."""
    out = tmp_path / "o.json"
    code, text, _ = _example(monkeypatch, tmp_path, "--json", str(out))
    feats = {f["feature"]: f for f in json.loads(out.read_text())["tests"][0]["features"]}
    hidden = feats["world.credits: unchanged"]
    assert hidden["label"] == "likely_real" and hidden["p_ab_adjusted"] is not None
    assert "world.credits: unchanged" not in text
    assert "13 differences were tested across 1 test (4 in the world);" in text
    real = [x for x in text.splitlines() if x.startswith("  likely real  ")]
    assert len(real) == 2  # + the 2 can't tell features in world.refunds rows added: 4
