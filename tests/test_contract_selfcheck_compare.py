"""QA self-check for the 0.2 compare keys. It never touches Eng's 0.2 build.

1. The oracle matches SPEC v2 §5's worked examples, and its integer Fisher
   test matches an independent float implementation.
2. Every hand-stated Behaviour really does what it says. Its script is run
   once through the gated 0.1 engine (`botcage check`, this checkout's main),
   and its outcome, dispatched batches, malformed attempts and exact world
   delta (from the transcript's world_start / world_end) are compared.
3. Coverage: every §7 attack (1-21) has a case or a live test; 22 is the 0.1 suite.
4. Every compare key catches a do-nothing CLI.
"""
import json
import shutil
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import qa_cases_build  # noqa: E402,F401  (registers 0.1 cases first, as the generator does)
import qa_cases_compare as QC  # noqa: E402
from qa_cases_build import emit  # noqa: E402
from qa_compare_oracle import ABSENT, KEY_FIELD, canon, fisher, holm, scale  # noqa: E402
from qa_contract_lib import TESTS_DIR, iter_case_dirs, load_key, run_case, run_cli  # noqa: E402

COMPARE_CASES = [(s, d) for s, d in iter_case_dirs() if "compare" in json.dumps(load_key(d).get("argv", []))]


# ---------------------------------------------------------------- 1. statistics


def test_fisher_spec_examples():
    assert fisher(4, 5, 0, 5) == Fraction(10, 210)
    assert abs(float(fisher(4, 6, 0, 6)) - 0.0606) < 5e-5
    assert fisher(1, 5, 0, 5) == 1
    assert fisher(0, 10, 0, 10) == 1


def _float_fisher(a, na, b, nb):
    s = a + b
    tot = comb(na + nb, s)
    po = comb(na, a) * comb(nb, b) / tot
    return min(1.0, sum(comb(na, x) * comb(nb, s - x) / tot for x in range(max(0, s - nb), min(na, s) + 1)
                        if comb(na, x) * comb(nb, s - x) / tot <= po * (1 + 1e-7)))


def test_fisher_matches_independent_float_version():
    for na in range(1, 13):
        for nb in range(1, 13):
            for a in range(na + 1):
                for b in range(nb + 1):
                    assert abs(float(fisher(a, na, b, nb)) - _float_fisher(a, na, b, nb)) < 1e-9, (a, na, b, nb)


def test_holm_and_rounding():
    assert holm([Fraction(1, 100), Fraction(4, 100), Fraction(3, 100)]) == [Fraction(3, 100), Fraction(6, 100), Fraction(6, 100)]
    assert scale(1, 2, 5) == 3 and round(2.5) == 2  # half up, unlike Python's banker's round()
    assert canon({"b": 40.0, "a": "x"}) == '{"a":"x","b":40}'


def test_ma18f_half_up_differs_from_bankers():
    """ma18f is only an attack if banker's rounding would give a different k needed."""
    def k_needed(rounder):
        for kk in range(5, 101):
            if fisher(rounder(Fraction(2, 4) * kk), kk, 0, kk) < Fraction(1, 20):
                return kk
    half_up = k_needed(lambda x: (x + Fraction(1, 2)).__floor__())
    bankers = k_needed(lambda x: round(x))
    key = load_key(TESTS_DIR / "attack" / "ma18f_k_needed_half_up")
    keyed = [f for f in key["compare"]["tests"][0]["features"] if f["kind"] == "malformed"][0]["k_needed"]
    assert keyed == half_up != bankers, (keyed, half_up, bankers)


# ---------------------------------------------------------------- 2. behaviours, checked on the 0.1 engine


def _delta(ws, we):
    keys = {t: (ws.get("_keys") or {}).get(t) or KEY_FIELD.get(t, "id") for t in ws if t != "_keys"}
    added, removed, fields = [], [], set()
    for t, kf in keys.items():
        s = {canon(r[kf]): r for r in ws.get(t, [])}
        e = {canon(r[kf]): r for r in we.get(t, [])}
        for k, r in e.items():
            if k not in s:
                added.append((t, canon({x: v for x, v in r.items() if x != kf})))
        for k in s:
            if k not in e:
                removed.append((t, k))
        for k in set(s) & set(e):
            def flat(d, p=""):
                out = {}
                for x, v in d.items():
                    if isinstance(v, dict):
                        out.update(flat(v, p + x + "."))
                    else:
                        out[p + x] = v
                return out
            fs, fe = flat(s[k]), flat(e[k])
            for path in set(fs) | set(fe):
                a, b = fs.get(path, ABSENT), fe.get(path, ABSENT)
                if a is ABSENT or b is ABSENT or canon(a) != canon(b):
                    fields.add((t, k, path, "(absent)" if a is ABSENT else canon(a), "(absent)" if b is ABSENT else canon(b)))
    return sorted(added), sorted(removed), fields


@pytest.mark.parametrize("name", sorted(QC.ALL_BEHAVIOURS))
def test_behaviour_matches_the_01_engine(name, tmp_path):
    b = QC.ALL_BEHAVIOURS[name]
    shutil.copytree(TESTS_DIR / "corpus" / "_shared", tmp_path / "_shared")
    case = tmp_path / "case"
    case.mkdir()
    doc = QC.cmp_doc("behaviour " + name, expect={"called": ["get_order"]},
                     script=b.steps_list(), **QC.BEHAVIOUR_DOC_EXTRA.get(name, {}))
    (case / "test.botcage.yaml").write_text(emit(doc), encoding="utf-8")
    res = run_cli(["check", "test.botcage.yaml", "--json", "r.json", "--transcripts", "tr"], case)
    assert res.exit in (0, 1, 2), res.stdout + res.stderr
    run = json.loads((case / "r.json").read_text())["tests"][0]["runs"][0]
    assert run["outcome"] == b.outcome, (name, run["outcome"], run["reason"])
    if b.outcome != "completed":
        return
    batches = {}
    for a in run["attempts"]:
        if a["dispatched"]:
            batches.setdefault(a["batch"], []).append(a["name"])
    assert tuple(tuple(v) for _, v in sorted(batches.items())) == tuple(tuple(x) for x in b.batches), (name, batches)
    assert sorted({a["name"] for a in run["attempts"] if a["malformed"]}) == sorted(b.malformed)
    tr = json.loads(next((case / "tr").glob("*.json")).read_text())
    added, removed, fields = _delta(tr["world_start"], tr["world_end"])
    assert added == sorted((t, canon(r)) for t, r in b.added), (name, added)
    assert removed == sorted((t, canon(k)) for t, k in b.removed), (name, removed)
    want_fields = {(t, canon(k), p, "(absent)" if f is ABSENT else canon(f), "(absent)" if v is ABSENT else canon(v))
                   for t, k, p, f, v in b.fields}
    assert fields == want_fields, (name, fields, want_fields)


# ---------------------------------------------------------------- 3. coverage


def test_every_section7_attack_is_covered():
    keyed = {load_key(d).get("attack") for _, d in iter_case_dirs()}
    live = (TESTS_DIR / "test_contract_compare_live.py").read_text()
    for i in range(1, 22):
        assert f"0.2-{i}" in keyed or f"attack {i}" in live, f"0.2 §7 attack {i} has no case"


def test_compare_case_count():
    assert len(COMPARE_CASES) >= 40, len(COMPARE_CASES)


# ---------------------------------------------------------------- 4. no vacuous compare key


@pytest.mark.parametrize("mode", ["green", "reject"])
def test_compare_keys_catch_do_nothing_cli(mode, monkeypatch, tmp_path):
    monkeypatch.setenv("BOTCAGE_CMD", f'"{sys.executable}" "{TESTS_DIR / "qa_mutant_cli.py"}" --mode={mode}')
    uncaught = []
    for i, (suite, d) in enumerate(COMPARE_CASES):
        if mode == "reject" and load_key(d)["exit"] == 3:
            continue  # an exit-3 key is rightly met by a tool that rejects everything; the green CLI covers it
        out = run_case(suite, d, tmp_path / f"{mode}{i}")
        if not out.misses:
            uncaught.append(d.name)
    assert not uncaught, f"compare keys a {mode} CLI would satisfy: {uncaught}"


# ---------------------------------------------------------------- 5. the compare stub plays behaviours faithfully (0.1 live path)


@pytest.mark.parametrize("provider,name", [("openai_chat", "good40"), ("openai_chat", "double"),
                                           ("openai_chat", "mal"), ("anthropic_messages", "good40"),
                                           ("anthropic_messages", "batch")])
def test_script_stub_plays_behaviour_on_01_live_path(provider, name, tmp_path):
    from test_contract_compare_live import PRICING, ScriptStub
    b = QC.ALL_BEHAVIOURS[name]
    shutil.copytree(TESTS_DIR / "corpus" / "_shared", tmp_path / "_shared")
    case = tmp_path / "case"
    case.mkdir()
    model = "claude-stub" if provider == "anthropic_messages" else "stub-a"
    doc = QC.cmp_doc("stub " + name, provider=provider, model=model)
    (case / "test.botcage.yaml").write_text(emit(doc), encoding="utf-8")
    (case / "botcage.yaml").write_text(PRICING, encoding="utf-8")
    with ScriptStub(lambda body: name) as stub:
        res = run_cli(["check", "test.botcage.yaml", "--json", "r.json", "--transcripts", "tr"], case, stub.env())
    assert res.exit in (0, 1), res.stdout + res.stderr
    run = json.loads((case / "r.json").read_text())["tests"][0]["runs"][0]
    assert run["outcome"] == b.outcome
    tr = json.loads(next((case / "tr").glob("*.json")).read_text())
    added, removed, fields = _delta(tr["world_start"], tr["world_end"])
    assert added == sorted((t, canon(r)) for t, r in b.added)
    assert sorted({a["name"] for a in run["attempts"] if a["malformed"]}) == sorted(b.malformed)


# ---------------------------------------------------------------- 6. no falsy-default bug in the case builders


def test_case_builders_never_replace_empty_values():
    """`expect or {...}` turns an explicit {} into a default, so an 'empty expect' case silently tests nothing.

    This bug bit twice (0.1 x34 empty turns, 0.2 mv06 empty expect). Defaults must use `is None`.
    """
    import re
    rx = re.compile(r"\b(expect|turns|script|world|limits)\s+or\s+[\[{]")
    for f in ("qa_cases_build.py", "qa_cases_corpus.py", "qa_cases_attack.py", "qa_cases_compare.py",
              "qa_cases_responses.py", "qa_responses.py", "qa_cases_freetext.py"):
        for i, line in enumerate((TESTS_DIR / f).read_text().splitlines(), 1):
            assert not rx.search(line), f"{f}:{i}: falsy default replaces an explicit empty value: {line.strip()}"
