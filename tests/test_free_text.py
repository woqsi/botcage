# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Free text in compare (0.4 SPEC §2). Scripted sides only; no model is called."""

from __future__ import annotations

import json

import pytest
from conftest import cli

from botcage.compare_features import FREE_TEXT, is_prose

TOOLS = [
    {"type": "function", "function": {"name": "refund", "description": "Refund an order.", "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"},
                                         "reason": {}},
        "required": ["order_id", "amount"]}}},
    {"type": "function", "function": {"name": "note", "description": "Edit a note.", "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}, "text": {"type": "string"}},
        "required": ["order_id", "text"]}}},
]
FAKES = '''\
_ABSENT = "__absent__"


def refund(world, order_id, amount, reason=_ABSENT):
    row = {"order_id": order_id, "amount": amount}
    if reason != _ABSENT:
        row["reason"] = reason
    return world.append("refunds", row)


def note(world, order_id, text):
    return world.update("orders", order_id, note=text)
'''
WORLD = {"orders": [{"id": "123", "status": "delivered", "note": "none"}], "refunds": []}


class Proj:
    def __init__(self, root, world=None):
        self.root = root
        (root / "tools.json").write_text(json.dumps(TOOLS))
        (root / "fakes.py").write_text(FAKES)
        self.world = world or WORLD

    def test(self, name="t", expect=None):
        spec = {"name": name, "tools": "tools.json", "world": self.world,
                "fakes": {"refund": {"python": "fakes.py:refund"}, "note": {"python": "fakes.py:note"}},
                "turns": [{"user": "Refund 123."}], "expect": expect or {"not_called": ["note"]}}
        p = self.root / f"{name}.botcage.yaml"
        p.write_text(json.dumps(spec))
        return p

    def side(self, name, scripts):
        p = self.root / f"{name}.json"
        p.write_text(json.dumps(scripts))
        return f"scripted:{p}"


def refund_run(reason=None, amount=40, order="123", absent=False):
    args = {"order_id": order, "amount": amount}
    if not absent:
        args["reason"] = reason
    return [{"tool_calls": [{"name": "refund", "args": args}]}, {"text": "Done."}]


def note_run(text):
    return [{"tool_calls": [{"name": "note", "args": {"order_id": "123", "text": text}}]}, {"text": "Done."}]


def run(proj, a, b, *extra, k=10):
    path = proj.test()
    out = proj.root / "o.json"
    md = proj.root / "o.md"
    code, text, err = cli("compare", str(path), "--model", proj.side("a", a), "--model", proj.side("b", b),
                          "--repeat", str(k), "--json", str(out), "--markdown", str(md), *extra)
    data = json.loads(out.read_text()) if out.exists() else None
    return code, text, err, data, md.read_text() if md.exists() else ""


def feats(data, kind="world_row_added"):
    return {f["feature"]: f for f in data["tests"][0]["features"] if f["kind"] == kind}


PROSE_A = [f"The item arrived broken, case {i}." for i in range(10)]
PROSE_B = [f"Customer says it was damaged in transit ({i})." for i in range(10)]
LINE = ("free text (not compared word for word): refunds.reason (auto). To compare a field exactly, list its table in "
        "_free_text without that field.")


def test_is_prose():
    assert is_prose("a b") and is_prose("x\ty") and not is_prose("damaged") and not is_prose("")
    assert not is_prose(None) and not is_prose(40) and not is_prose(True)


def test_wording_only_collapses(tmp_path):
    p = Proj(tmp_path)
    code, text, _, data, md = run(p, [refund_run(r) for r in PROSE_A], [refund_run(r) for r in PROSE_B])
    assert code == 0
    f = feats(data)
    key = 'world.refunds: + {"amount":40,"order_id":"123","reason":' + FREE_TEXT + "}"
    assert list(f) == [key]
    assert (f[key]["a"], f[key]["b"], f[key]["a_prime"], f[key]["label"]) == (10, 10, 10, "same_rate")
    assert data["tests"][0]["free_text"] == {"refunds": {"reason": "auto"}}
    assert "  " + LINE in text and LINE in md
    assert "world differences: none" in text
    assert all(key in r["features"] for r in data["tests"][0]["runs"])
    assert sorted(data["tests"][0]["signatures"]["B"][0]["features"]) == sorted(["world.refunds: +1 row", key])
    assert data["tests"][0]["signatures"]["B"][0]["count"] == 10  # one signature: wording doesn't split runs


def test_real_amount_and_order_differences_survive(tmp_path):
    p = Proj(tmp_path)
    amounts = [12, 20, 35, 50] * 3
    orders = ["123", "124", "125", "126"] * 3
    b = [refund_run(PROSE_B[i], amount=amounts[i], order=orders[i]) for i in range(10)]
    code, text, _, data, _ = run(p, [refund_run(r) for r in PROSE_A], b)
    f = feats(data)
    assert f'world.refunds: + {{"amount":40,"order_id":"123","reason":{FREE_TEXT}}}' in f
    assert f'world.refunds: + {{"amount":12,"order_id":"123","reason":{FREE_TEXT}}}' in f
    assert f'world.refunds: + {{"amount":50,"order_id":"126","reason":{FREE_TEXT}}}' in f
    assert f[f'world.refunds: + {{"amount":40,"order_id":"123","reason":{FREE_TEXT}}}']["label"] == "likely_real"


@pytest.mark.parametrize("n, collapsed", [(3, False), (4, True)])
def test_boundary_per_side(tmp_path, n, collapsed):
    """More than 3 distinct prose values on one side. Only A' has 4 here."""
    p = Proj(tmp_path)
    a = [refund_run("same words here")] * 10
    b = [refund_run("same words here")] * 10
    # runs K+1..2K are A again: a list of 20 scripts gives A runs 1..10 and A again 11..20
    a_again = [refund_run(f"words number {i % n}") for i in range(10)]
    code, text, _, data, _ = run(p, a + a_again, b)
    assert ("free_text" in data["tests"][0]) == collapsed
    shown = [k for k in feats(data) if FREE_TEXT in k]
    assert bool(shown) == collapsed


@pytest.mark.parametrize("values", [[1, 2, 3, 4], ["approved", "denied", "partial", "pending"]])
def test_numbers_and_codes_never_collapse(tmp_path, values):
    p = Proj(tmp_path)
    b = [refund_run(values[i % 4]) for i in range(10)]
    code, text, _, data, _ = run(p, [refund_run(values[0])] * 10, b)
    assert "free_text" not in data["tests"][0] and "free text" not in text
    assert len(feats(data)) == 4


def test_per_value_code_against_prose(tmp_path):
    p = Proj(tmp_path)
    code, text, _, data, _ = run(p, [refund_run("damaged")] * 10, [refund_run(r) for r in PROSE_B])
    f = feats(data)
    assert set(f) == {'world.refunds: + {"amount":40,"order_id":"123","reason":"damaged"}',
                      f'world.refunds: + {{"amount":40,"order_id":"123","reason":{FREE_TEXT}}}'}
    assert all(x["label"] == "likely_real" for x in f.values())


def test_empty_null_and_absent_keep_identity(tmp_path):
    p = Proj(tmp_path)
    b = [refund_run(""), refund_run(None), refund_run(absent=True)] * 3 + [refund_run(PROSE_B[0])]
    code, text, _, data, _ = run(p, [refund_run(r) for r in PROSE_A], b)
    f = feats(data)
    assert 'world.refunds: + {"amount":40,"order_id":"123","reason":""}' in f
    assert 'world.refunds: + {"amount":40,"order_id":"123","reason":null}' in f
    assert 'world.refunds: + {"amount":40,"order_id":"123"}' in f


# ---- _free_text ---------------------------------------------------------------------------------------------------


def test_explicit_forces_a_field(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": ["reason"]}))
    code, text, _, data, _ = run(p, [refund_run("one two")] * 10, [refund_run("three four")] * 10)
    assert data["tests"][0]["free_text"] == {"refunds": {"reason": "explicit"}}
    assert list(feats(data)) == [f'world.refunds: + {{"amount":40,"order_id":"123","reason":{FREE_TEXT}}}']
    assert "refunds.reason (_free_text)" in text


def test_explicit_collapses_single_words_too(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": ["reason"]}))
    code, text, _, data, _ = run(p, [refund_run("broken")] * 10, [refund_run("")] * 10)
    assert set(feats(data)) == {f'world.refunds: + {{"amount":40,"order_id":"123","reason":{FREE_TEXT}}}',
                                'world.refunds: + {"amount":40,"order_id":"123","reason":""}'}


def test_empty_list_turns_the_automatic_rule_off(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": []}))
    code, text, _, data, _ = run(p, [refund_run(r) for r in PROSE_A], [refund_run(r) for r in PROSE_B])
    assert "free_text" not in data["tests"][0] and "free text" not in text
    assert len(feats(data)) == 20


def test_explicit_collapses_changed_fields(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"orders": ["note"]}))
    code, text, _, data, _ = run(p, [note_run("a b")] * 10, [note_run("c d")] * 10)
    kinds = {f["kind"] for f in data["tests"][0]["features"]}
    assert "world_field" not in kinds
    assert 'world.orders["123"].note: changed (2 distinct values)' in feats(data, "world_field_collapsed")


def test_unknown_field_gives_one_note_not_in_quiet(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": ["reasn"]}))
    code, text, _, data, md = run(p, [refund_run("a b")] * 10, [refund_run("a b")] * 10)
    note = ("note: _free_text field refunds.reasn never appeared in an added or changed row, so it collapses nothing, "
            "and refunds's other fields are compared exactly.")
    assert text.count(note) == 1 and note in md
    assert "free text (not compared" not in text and "free text (not compared" not in md  # SPEC §6.1
    assert data["tests"][0]["free_text"] == {"refunds": {"reasn": "explicit"}}
    code, quiet, _, _, _ = run(p, [refund_run("a b")] * 10, [refund_run("a b")] * 10, "--quiet")
    assert "never appeared" not in quiet and "free text" not in quiet


def test_unknown_table_and_bad_shapes_are_exit_3(tmp_path):
    for ft, msg in [({"refundz": ["reason"]}, "world._free_text.refundz: there's no refundz table in the world. "
                                             "Add it (refundz: []) or fix the name."),
                    (["refunds"], "world._free_text: must map a table to a list of field names, like {refunds: [reason]}."),
                    ({"refunds": "reason"}, "world._free_text.refunds: must be a list of field names, like [reason].")]:
        p = Proj(tmp_path, dict(WORLD, _free_text=ft))
        path = p.test()
        code, _, err = cli("validate", str(path))
        assert code == 3 and msg in err, err


def test_check_and_validate_accept_it_and_it_is_not_a_table(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": ["reason"]}))
    p.world = dict(p.world)
    spec_path = p.test(expect={"world": {"refunds": [{"order_id": "123", "amount": 40, "reason": "a b"}]}})
    spec = json.loads(spec_path.read_text())
    spec["script"] = refund_run("a b")
    spec_path.write_text(json.dumps(spec))
    assert cli("validate", str(spec_path))[0] == 0
    tr = tmp_path / "tr"
    code, text, _ = cli("check", str(spec_path), "--transcripts", str(tr))
    assert code == 0, text  # check compares the exact value
    t = json.loads(next(tr.glob("*.json")).read_text())
    assert "_free_text" not in t["world_start"] and "_free_text" not in t["world_end"]


def test_world_file_free_text(tmp_path):
    p = Proj(tmp_path)
    (tmp_path / "world.yaml").write_text("orders: []\nrefunds: []\n_free_text: {refunds: [reason]}\n")
    p.world = "world.yaml"
    code, text, _, data, _ = run(p, [refund_run("a b")] * 10, [refund_run("c d")] * 10)
    assert data["tests"][0]["free_text"] == {"refunds": {"reason": "explicit"}}


def test_unseen_field_left_out_of_the_line_but_seen_one_kept(tmp_path):
    p = Proj(tmp_path, dict(WORLD, _free_text={"refunds": ["reason", "reasn"]}))
    code, text, _, data, md = run(p, [refund_run("a b")] * 10, [refund_run("c d")] * 10)
    assert ("free text (not compared word for word): refunds.reason (_free_text). To compare a field exactly, list "
            "its table in _free_text without that field.") in text
    assert "refunds.reasn (_free_text)" not in text and "refunds.reasn (_free_text)" not in md
    assert data["tests"][0]["free_text"] == {"refunds": {"reasn": "explicit", "reason": "explicit"}}


def test_field_seen_only_as_a_changed_field_gets_no_note(tmp_path):
    """SPEC §6.2: orders.note never appears in an added row, but it changes on an existing row."""
    p = Proj(tmp_path, dict(WORLD, _free_text={"orders": ["note", "nope"]}))
    code, text, _, data, md = run(p, [note_run("a b")] * 10, [note_run("c d")] * 10)
    assert "orders.note never appeared" not in text
    assert ("note: _free_text field orders.nope never appeared in an added or changed row, so it collapses nothing, "
            "and orders's other fields are compared exactly.") in text
    assert ("free text (not compared word for word): orders.note (_free_text). To compare a field exactly, list its "
            "table in _free_text without that field.") in text
    assert data["tests"][0]["free_text"] == {"orders": {"nope": "explicit", "note": "explicit"}}
