"""QA self-check for the 0.4 keys. It never touches Eng's 0.4 build.

1. QA's reading of 0.4 §2 (the oracle's free-text rule) on hand-checked examples.
2. Every free-text Behaviour really adds the rows it says, checked on the gated engine
   installed in this checkout (0.3.0 `main`): the declarative `append` fake writes exactly
   the arguments, so absent, null and "" survive as stated.
3. Coverage: every 0.4 §4 attack (1-14) has a keyed case or a test.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import qa_cases_build  # noqa: E402,F401
import qa_cases_freetext as FT  # noqa: E402
from qa_cases_build import emit  # noqa: E402
from qa_cases_compare import cmp_doc  # noqa: E402
from qa_compare_oracle import ABSENT, Behaviour, canon, canon_ft, collapse_row, free_text_fields, is_prose  # noqa: E402
from qa_contract_lib import TESTS_DIR, iter_case_dirs, load_key, run_cli  # noqa: E402
from test_contract_selfcheck_compare import _delta  # noqa: E402

# ---------------------------------------------------------------- 1. the rule


@pytest.mark.parametrize("v,prose", [("two words", True), ("a\tb", True), ("x y", True), ("damaged", False),
                                     ("wrong_item", False), ("a@b.com", False), ("", False), (None, False),
                                     (40, False), (True, False), (" ", True)])
def test_is_prose(v, prose):
    assert is_prose(v) is prose


def _b(reason, side_tag=""):
    return Behaviour(f"x{side_tag}{reason!r}", (), added=(("refunds", {"order_id": "1", "reason": reason}),))


def test_boundary_is_per_side_more_than_three():
    three = {"A": [_b(f"p {i}") for i in range(3)], "B": [_b(f"q {i}") for i in range(3)]}
    assert free_text_fields(three) == {}, "3 per side (6 in all) is not free text"
    four = {"A": [_b("p 0")] * 4, "B": [_b(f"q {i}") for i in range(4)]}
    assert free_text_fields(four) == {"refunds": {"reason": "auto"}}
    codes = {"A": [_b(c) for c in ("a", "b", "c", "d", "e")]}
    assert free_text_fields(codes) == {}, "one-word codes never count"


def test_explicit_table_turns_auto_off_and_wins():
    four = {"A": [_b(f"p {i}") for i in range(5)]}
    assert free_text_fields(four, {"refunds": []}) == {}
    assert free_text_fields(four, {"refunds": ["reason"]}) == {"refunds": {"reason": "explicit"}}


def test_collapse_per_value_and_display():
    auto = {"refunds": {"reason": "auto"}}
    exp = {"refunds": {"reason": "explicit"}}
    assert canon_ft(collapse_row("refunds", {"amount": 40, "reason": "two words"}, auto)) == \
        '{"amount":40,"reason":<free text>}'
    assert collapse_row("refunds", {"reason": "damaged"}, auto) == {"reason": "damaged"}
    assert collapse_row("refunds", {"reason": "damaged"}, exp) != {"reason": "damaged"}
    for keep in ("", None):
        assert collapse_row("refunds", {"reason": keep}, exp) == {"reason": keep}
    assert canon({"amount": 40.0}) == '{"amount":40}'


# ---------------------------------------------------------------- 2. behaviours on the gated engine


@pytest.mark.parametrize("name", sorted(FT.FT_BEHAVIOURS))
def test_ft_behaviour_matches_the_engine(name, tmp_path):
    b = FT.FT_BEHAVIOURS[name]
    shutil.copytree(TESTS_DIR / "corpus" / "_shared", tmp_path / "_shared")
    case = tmp_path / "case"
    case.mkdir()
    first = b.batches[0][0]
    doc = cmp_doc("ft " + re.sub(r"[^a-z0-9]+", " ", name.lower()), {"called": [first]}, script=b.steps_list(),
                  **FT.ft_extra())
    (case / "test.botcage.yaml").write_text(emit(doc), encoding="utf-8")
    res = run_cli(["check", "test.botcage.yaml", "--json", "r.json", "--transcripts", "tr"], case)
    assert res.exit == 0, res.stdout + res.stderr
    tr = json.loads(next((case / "tr").glob("*.json")).read_text())
    added, removed, fields = _delta(tr["world_start"], tr["world_end"])
    assert added == sorted((t, canon(r)) for t, r in b.added), (name, added)
    assert not removed and not fields
    for t, row in b.added:
        if "reason" not in row:
            assert all("reason" not in r for r in tr["world_end"][t]), "an absent field must stay absent"


# ---------------------------------------------------------------- 3. coverage


def test_every_04_attack_is_covered():
    keyed = {load_key(d).get("attack") for _, d in iter_case_dirs()}
    text = (TESTS_DIR / "test_contract_jobs.py").read_text() + (TESTS_DIR / "live_attack_04.py").read_text()
    for i in range(1, 15):
        assert f"0.4-{i}" in keyed or re.search(rf"attacks? [\d, and]*\b{i}\b", text), f"0.4 §4 attack {i} has no case"


def test_absent_is_not_none():
    assert ABSENT is not None
