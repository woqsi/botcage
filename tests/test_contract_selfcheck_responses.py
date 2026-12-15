"""QA self-check for the 0.3 `openai_responses` keys. Needs no botcage.

1. Every scripted openai_responses case is replayed through QA's reading of SPEC §3
   (`qa_responses.oracle_parse`, retries per 0.1 §9.1, malformed per 0.1 §7.3), and the
   key's run outcome, reason and dispatched calls must agree with it.
2. The oracle itself matches the SPEC's own table, case by case.
3. Coverage: every 0.3 §9 attack (1-19) has a keyed case or a stub/live test.
4. Attack 18's named exception: x35 now keys openai_responses as valid.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from qa_cases_build import CORE_TOOLS  # noqa: E402
from qa_contract_lib import TESTS_DIR, iter_case_dirs, load_key  # noqa: E402
from qa_responses import body, fc, msg, oracle_parse, rs  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

REQUIRED = {t["name"]: (t.get("parameters") or {}).get("required", []) for t in CORE_TOOLS}


def _yload(p):
    y = YAML(typ="safe", pure=True)
    y.version = (1, 2)
    return y.load(p.read_text(encoding="utf-8"))


def _malformed(name, args):
    if isinstance(args, dict):
        return any(r not in args for r in REQUIRED.get(name, []))
    s = args.strip()
    if not s:
        return bool(REQUIRED.get(name))

    def bad_const(_):
        raise ValueError("non-finite")
    try:
        v = json.loads(s, parse_constant=bad_const)
    except ValueError:
        return True
    return not isinstance(v, dict) or any(r not in v for r in REQUIRED.get(name, []))


def simulate(script):
    """-> (outcome, reason, [(name, dispatched)])."""
    attempts, i, tries = [], 0, 0
    while True:
        if i >= len(script):
            return "errored", "script_exhausted", attempts
        st = script[i]
        i += 1
        if "raw" in st:
            p = oracle_parse(st["raw"])
            calls = [(c["name"], c["arguments"]) for c in p["calls"]]
            kind = p["kind"]
        elif "http_error" in st:
            calls, kind = [], "retry" if st["http_error"] in (429,) or st["http_error"] >= 500 else "provider_error"
        else:
            calls = [(c["name"], c.get("args_raw", c.get("args", {}))) for c in st.get("tool_calls", [])]
            kind = "ok"
        if kind == "retry":
            tries += 1
            if tries == 5:
                return "errored", "provider_error", attempts
            continue
        tries = 0
        if kind != "ok":
            attempts += [(n, False) for n, _ in calls]
            return "errored", kind, attempts
        if not calls:
            return ("completed", None, attempts) if i == len(script) else ("errored", "script_mismatch", attempts)
        attempts += [(n, not _malformed(n, a)) for n, a in calls]


RESP_CASES = []
for suite, d in iter_case_dirs():
    p = d / "test.botcage.yaml"
    if p.exists():
        try:
            doc = _yload(p)
        except Exception:
            continue
        if isinstance(doc, dict) and doc.get("provider") == "openai_responses" and isinstance(doc.get("script"), list) \
                and load_key(d)["exit"] != 3 and "tests" in load_key(d):
            RESP_CASES.append((suite, d, doc))


def test_there_are_responses_cases():
    assert len(RESP_CASES) >= 30, len(RESP_CASES)


@pytest.mark.parametrize("suite,case_dir,doc", RESP_CASES, ids=[d.name for _, d, _ in RESP_CASES])
def test_key_agrees_with_qa_reading_of_section3(suite, case_dir, doc):
    key = load_key(case_dir)
    rk = key["tests"][0]["runs"][0]
    outcome, reason, attempts = simulate(doc["script"])
    assert (rk.get("outcome", "completed"), rk.get("reason")) == (outcome, reason), (outcome, reason)
    if "dispatched" in rk:
        assert rk["dispatched"] == [n for n, ok in attempts if ok]
    for ak, (name, ok) in zip(rk.get("attempts", []), attempts):
        assert ak["name"] == name and ak.get("dispatched", ok) == ok, (ak, name, ok)


@pytest.mark.parametrize("b,kind", [
    (body([msg("hi")]), "ok"),
    (body([rs(1)], status="incomplete", incomplete="max_output_tokens"), "truncated"),
    (body([], status="incomplete", incomplete="content_filter"), "provider_error"),
    (body([], status="incomplete", incomplete="max_messages"), "provider_error"),
    (body([], status="incomplete", incomplete="steered"), "provider_error"),
    (body([], status="failed", error={"code": "server_error", "message": "x"}), "retry"),
    (body([], status="failed", error={"code": "rate_limit_exceeded", "message": "x"}), "retry"),
    (body([], status="failed", error={"code": "invalid_prompt", "message": "x"}), "provider_error"),
    (body([], status="cancelled"), "provider_error"),
    (body([], status="queued"), "provider_error"),
    (body([], status="in_progress"), "provider_error"),
    ({"choices": []}, "provider_error"),
])
def test_oracle_matches_section3_table(b, kind):
    assert oracle_parse(b)["kind"] == kind


def test_oracle_text_and_calls():
    p = oracle_parse(body([rs(1), msg("a", ("refusal", "b")), fc("c1", "get_order", "{}"), msg("c", mid="m2")]))
    assert p["text"] == "a\nb\nc" and [c["call_id"] for c in p["calls"]] == ["c1"]


def test_every_section9_attack_is_covered():
    keyed = {load_key(d).get("attack") for _, d in iter_case_dirs()}
    stub = (TESTS_DIR / "test_contract_responses.py").read_text() + (TESTS_DIR / "live_attack_03.py").read_text()
    for i in range(1, 20):
        assert f"0.3-{i}" in keyed or _in_attack_lists(stub, i), f"0.3 §9 attack {i} has no case"


def _in_attack_lists(text, i):
    for m in re.finditer(r"attacks? ([\d, and]+)", text):
        if str(i) in re.findall(r"\d+", m.group(1)):
            return True
    return False


def test_x35_moves_to_valid():
    key = load_key(TESTS_DIR / "attack" / "x35_provider_responses")
    assert key["exit"] == 0 and key["tests"][0]["verdict"] == "PASS" and key.get("attack") == "0.3-18"
