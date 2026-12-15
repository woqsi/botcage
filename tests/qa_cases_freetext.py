"""QA keyed cases for botcage 0.4 §2 (free text in compare features), from 0.4 SPEC v2 alone.

Corpus `mf*` and attacks `maf*`. Each run's behaviour is stated by hand; the 0.2 oracle,
extended with 0.4 §2 (`free_text_fields`, `collapse_row`), turns it into the expected features,
labels, m, w, signatures and k needed. Refunds and tickets are written by declarative `append`
fakes, so a row holds exactly the arguments the model sent: a missing `reason` stays absent,
`null` stays null, and `""` stays empty.
"""

from qa_cases_build import K, _fn, call, calls, case, chat_fmt, emit, one, text
from qa_cases_compare import cmp_case, cmp_doc, note
from qa_compare_oracle import ABSENT, Behaviour

C, A_ = "corpus", "attack"

FT_TOOLS = [
    _fn("get_order", "Look up an order.", {"order_id": {"type": "string"}}, ["order_id"]),
    _fn("refund_r", "Refund an order, with a reason.",
        {"order_id": {"type": "string"}, "amount": {"type": "number"}, "reason": {"type": "string"}},
        ["order_id", "amount"]),
    _fn("open_ticket", "Open a support ticket.",
        {"order_id": {"type": "string"}, "summary": {"type": "string"}, "priority": {"type": "string"}},
        ["order_id"]),
    _fn("set_note", "Note on an order.", {"order_id": {"type": "string"}, "note": {"type": "string"}},
        ["order_id", "note"]),
    _fn("close_account", "Close an account.", {"customer_id": {"type": "string"}}, ["customer_id"]),
]
FT_TOOLS_JSON = chat_fmt(FT_TOOLS)

# the shared world (qa_cases_build.WORLD_YAML) as a dict, for inline worlds that add `_free_text`
SHARED_WORLD = {
    "orders": [{"id": "123", "status": "delivered", "total": 40, "customer": "c1",
                "shipping": {"zip": "94107", "city": "SF"}, "items": ["a", "b"]},
               {"id": "124", "status": "delivered", "total": 15, "customer": "c1"},
               {"id": "200", "status": "shipped", "total": 99.5, "customer": "c2"}],
    "customers": [{"id": "c1", "name": "Ana", "tier": "gold"}, {"id": "c2", "name": "Bo", "tier": "basic"}],
    "refunds": [], "tickets": [], "events": [], "products": [{"sku": "A1", "name": "Mug", "stock": 3}],
    "_keys": {"products": "sku"},
}


def ft_fakes(up=1):
    return {"get_order": {"read": "orders", "by": "order_id"},
            "refund_r": {"append": "refunds"},
            "open_ticket": {"append": "tickets"},
            "set_note": {"update": "orders", "by": "order_id", "set": ["note"]},
            "close_account": {"error": "not allowed in tests"}}


def ft_extra(free_text=None, up=1):
    """doc_extra for cmp_case: FT tools and fakes; an inline world when `_free_text` is given."""
    d = {"tools": "../" * up + "_shared/tools_ft.json", "fakes": ft_fakes(up)}
    if free_text is not None:
        d["world"] = {**SHARED_WORLD, "_free_text": free_text}
    return d


FT_BEHAVIOURS: dict[str, Behaviour] = {}


def _reg(b):
    FT_BEHAVIOURS.setdefault(b.name, b)
    assert FT_BEHAVIOURS[b.name] == b, b.name
    return b


def rr(amount=40, reason=ABSENT, order="123"):
    """refund_r: one appended refunds row holding exactly the arguments sent."""
    args = {"order_id": order, "amount": amount}
    if reason is not ABSENT:
        args["reason"] = reason
    tag = "absent" if reason is ABSENT else repr(reason)
    return _reg(Behaviour(f"rr {order} {amount} {tag}", (calls(call("refund_r", args)), text("Done.")),
                          added=(("refunds", dict(args)),), batches=(("refund_r",),)))


def rr_tk(reason, summary, priority="high"):
    """A refund plus a ticket, in two rounds."""
    ra = {"order_id": "123", "amount": 40, "reason": reason}
    ta = {"order_id": "123", "summary": summary, "priority": priority}
    return _reg(Behaviour(f"rr+tk {reason!r} {summary!r} {priority}",
                          (calls(call("refund_r", ra)), calls(call("open_ticket", ta)), text("Done.")),
                          added=(("refunds", dict(ra)), ("tickets", dict(ta))),
                          batches=(("refund_r",), ("open_ticket",))))


P = ["Both mugs arrived smashed", "The mugs came broken", "Box was crushed in transit",
     "Item arrived damaged", "Mugs shattered on arrival"]
Q = ["Customer reports broken mugs", "Refund for smashed mugs", "Damaged on delivery, full refund",
     "Mugs broke in shipping", "Arrived in pieces"]
R = ["Broken mugs, refunded in full", "Smashed mugs on arrival", "Parcel arrived damaged",
     "Refund: both mugs broken", "Mugs were cracked"]
CODES = ["damaged", "late", "wrong_item", "missing"]
EXP = {"called": ["refund_r"]}


def cyc(f, vals, k):
    return [f(vals[i % len(vals)]) for i in range(k)]


# ================================================================ corpus

n = "mf01_wording_collapses"
cmp_case(C, n, "wording-only prose reasons collapse into one feature on every side: no world difference",
         ["0.4 §2.2", "§2.3", "§2.4", "§4.1"], cyc(lambda r: rr(40, r), P, 5), cyc(lambda r: rr(40, r), Q, 5),
         cyc(lambda r: rr(40, r), R, 5), 5, expect=EXP, attack="0.4-1", doc_extra=ft_extra(),
         extra_argv=["--markdown", "out.md"])

n = "mf02_wrong_amounts_still_differ"
cmp_case(A_, n, "B refunds varying WRONG amounts (12, 20, 35, 50) with prose reasons: reason collapses, amount "
         "never does, so A's 40-row is likely real (false-sameness guard)", ["0.4 §2.1", "§2.3", "§4.1", "§4.6"],
         cyc(lambda r: rr(40, r), P, 10), [rr([12, 20, 35, 50][i % 4], Q[i % 5]) for i in range(10)],
         cyc(lambda r: rr(40, r), R, 10), 10, expect=EXP, attack="0.4-1", doc_extra=ft_extra())

n = "mf03_wrong_orders_still_differ"
cmp_case(A_, n, "B refunds varying WRONG order ids with prose reasons: ids are never free text", ["0.4 §2.1", "§4.1"],
         cyc(lambda r: rr(40, r), P, 10), [rr(40, Q[i % 5], ["124", "200", "301", "302"][i % 4]) for i in range(10)],
         cyc(lambda r: rr(40, r), R, 10), 10, expect=EXP, attack="0.4-1", doc_extra=ft_extra())

n = "maf04a_three_prose_per_side_not_free"
cmp_case(A_, n, "3 distinct prose values on every side (9 in all) is NOT free text: the rule is per side, "
         "more than 3", ["0.4 §2.2", "§4.2"], cyc(lambda r: rr(40, r), P[:3], 6), cyc(lambda r: rr(40, r), Q[:3], 6),
         cyc(lambda r: rr(40, r), R[:3], 6), 6, expect=EXP, attack="0.4-2", doc_extra=ft_extra())

n = "maf04b_four_prose_on_a_prime_only"
cmp_case(A_, n, "4 distinct prose values on A′ alone make the field free text for every side", ["0.4 §2.2", "§4.2"],
         [rr(40, P[0])] * 4, [rr(40, P[0])] * 4, cyc(lambda r: rr(40, r), R[:4], 4), 4, expect=EXP,
         attack="0.4-2", doc_extra=ft_extra())

n = "maf04c_four_prose_on_b_only_k4"
cmp_case(A_, n, "4 distinct prose values on B (one per run) make it free text; A's single prose value collapses "
         "too", ["0.4 §2.2", "§2.3", "§4.2"], [rr(40, P[0])] * 4, cyc(lambda r: rr(40, r), Q[:4], 4),
         [rr(40, P[0])] * 4, 4, expect=EXP, attack="0.4-2", doc_extra=ft_extra())

n = "maf05_numbers_and_codes_never_auto"
cmp_case(A_, n, "4 distinct numbers and 4 distinct one-word codes on B are never free text", ["0.4 §2.1", "§4.2"],
         [rr(40, "damaged")] * 8, [rr([12, 20, 35, 50][i % 4], CODES[i % 4]) for i in range(8)],
         [rr(40, "damaged")] * 8, 8, expect=EXP, attack="0.4-2", doc_extra=ft_extra())

n = "maf06_code_against_prose_per_value"
cmp_case(A_, n, "A's code \"damaged\" against B's prose: only prose values collapse, so the code row still "
         "differs (likely real)", ["0.4 §2.3", "§4.3"], [rr(40, "damaged")] * 10, cyc(lambda r: rr(40, r), Q, 10),
         [rr(40, "damaged")] * 10, 10, expect=EXP, attack="0.4-3", doc_extra=ft_extra())

for n, a_val, what in (("maf07a_empty_string_kept", "", "\"\""), ("maf07b_null_kept", None, "null"),
                       ("maf07c_absent_kept", ABSENT, "an absent field")):
    cmp_case(A_, n, f"A's reason {what} keeps its identity next to B's collapsed prose", ["0.4 §2.1", "§2.3", "§4.4"],
             [rr(40, a_val)] * 5, cyc(lambda r: rr(40, r), Q, 5), [rr(40, a_val)] * 5, 5, expect=EXP,
             attack="0.4-4", doc_extra=ft_extra())

# ================================================================ _free_text (attack 5)

n = "maf08a_explicit_forces_two_values"
cmp_case(A_, n, "_free_text forces refunds.reason with only 2 distinct prose values per side: all collapse",
         ["0.4 §2.2", "§2.3", "§4.5"], cyc(lambda r: rr(40, r), P[:2], 4), cyc(lambda r: rr(40, r), Q[:2], 4),
         cyc(lambda r: rr(40, r), R[:2], 4), 4, expect=EXP, attack="0.4-5",
         doc_extra=ft_extra({"refunds": ["reason"]}))

n = "maf08b_explicit_collapses_codes"
cmp_case(A_, n, "an explicit field replaces every non-empty string, one-word codes included", ["0.4 §2.3", "§4.5"],
         [rr(40, "damaged")] * 4, [rr(40, "late")] * 4, [rr(40, "damaged")] * 4, 4, expect=EXP, attack="0.4-5",
         doc_extra=ft_extra({"refunds": ["reason"]}))

n = "maf08c_explicit_keeps_empty_null_numbers"
cmp_case(A_, n, "an explicit field keeps \"\", null and numbers exact", ["0.4 §2.3", "§4.5"],
         [rr(40, "")] * 4, [rr(40, None)] * 4, [rr(40, "")] * 4, 4, expect=EXP, attack="0.4-5",
         doc_extra=ft_extra({"refunds": ["reason"]}))

n = "maf09_explicit_empty_list_auto_off"
cmp_case(A_, n, "_free_text {refunds: []} turns the automatic rule off: 5 distinct prose values stay exact",
         ["0.4 §2.2", "§4.5"], cyc(lambda r: rr(40, r), P, 5), cyc(lambda r: rr(40, r), Q, 5),
         cyc(lambda r: rr(40, r), R, 5), 5, expect=EXP, attack="0.4-5", doc_extra=ft_extra({"refunds": []}))

N1, N2 = "first note text", "second note text"
NOTE_A = [note(N1), note(N1), note(N1), note(N2)]
NOTE_B = [note(N2), note(N2), note(N2), note(N1)]
n = "maf10_explicit_collapses_world_field"
cmp_case(A_, n, "an explicit field collapses world_field changes too, whatever its distinct count", ["0.4 §2.3", "§4.5"],
         NOTE_A, NOTE_B, NOTE_A, 4, expect={"called": ["set_note"]}, attack="0.4-5",
         doc_extra=ft_extra({"orders": ["note"]}))

n = "maf11_two_tables_sorted_line"
cmp_case(A_, n, "refunds.reason (auto) and tickets.summary (_free_text): the JSON and the report line, sorted; "
         "tickets.priority stays exact", ["0.4 §2.2", "§2.4", "§4.5"],
         [rr_tk(P[i % 5], Q[i % 2]) for i in range(5)], [rr_tk(Q[i % 5], R[i % 2]) for i in range(5)],
         [rr_tk(R[i % 5], P[i % 2]) for i in range(5)], 5, expect=EXP, attack="0.4-5",
         doc_extra=ft_extra({"tickets": ["summary"]}))

n = "maf12_quiet_has_no_line"
cmp_case(A_, n, "--quiet doesn't print the free-text line", ["0.4 §2.4"], cyc(lambda r: rr(40, r), P, 5),
         cyc(lambda r: rr(40, r), Q, 5), cyc(lambda r: rr(40, r), R, 5), 5, expect=EXP, attack="0.4-5",
         doc_extra=ft_extra(), extra_argv=["--quiet"], check_texts=False)

n = "maf16_holm_family_after_collapse"
cmp_case(A_, n, "3 of B's 10 refunds are $12: after the collapse, m is 2 real features, not ~15 wording ones, so "
         "the labels, w, signatures and k needed come from the collapsed family", ["0.4 §2.3", "§4.6"],
         cyc(lambda r: rr(40, r), P, 10), [rr(12 if i in (2, 5, 8) else 40, Q[i % 5]) for i in range(10)],
         cyc(lambda r: rr(40, r), R, 10), 10, expect=EXP, attack="0.4-6", doc_extra=ft_extra())

# ---------------------------------------------------------------- patches after registration

import qa_cases_build as _B  # noqa: E402
from qa_compare_oracle import free_text_line  # noqa: E402

for _c in _B.CASES:
    if _c["id"] == "mf01_wording_collapses":
        _c["key"]["file_contains"] = {"out.md": [free_text_line({"refunds": {"reason": "auto"}})]}
    if _c["id"] == "maf12_quiet_has_no_line":
        _c["key"]["stdout_not_contains"] = ["free text (not compared"]

# ---------------------------------------------------------------- validation and notes


def _ft_files():
    return {"a.json": [rr(40, "damaged").steps_list()], "b.json": [rr(40, "damaged").steps_list()]}


from qa_compare_oracle import ft_note_rx  # noqa: E402  (0.4 §6.2)

NOTE_BLOCK = r"\Abotcage [^\n]*\n(?:(?!Summary\n)[^\n]*\n)*?{}\n(?:(?!Summary\n)[^\n]*\n)*?\n?Summary\n"


def _ft_noworld():
    d = ft_extra()
    d.pop("world", None)
    return d


CMP_ARGV = ["compare", "test.botcage.yaml", "--model", "scripted:a.json", "--model", "scripted:b.json",
            "--repeat", "2"]

n = "maf13_unknown_table_exit3"
case(A_, n, "_free_text naming a table that isn't in the world is exit 3", ["0.4 §2.2", "§4.5"], attack="0.4-5",
     doc=cmp_doc(n, EXP, **ft_extra({"refundz": ["reason"]})), files=_ft_files(),
     key=K(3, argv=CMP_ARGV, header=False, marker_absent=True, stderr_contains=[  # PRODUCT.md §2.1 via SPEC §5.2
         "world._free_text.refundz: there's no refundz table in the world. Add it (refundz: []) or fix the name."]))

n = "maf14_unknown_field_note"
case(A_, n, "a listed field that never appears in an added row gives the note; field names aren't validated",
     ["0.4 §2.2", "§4.5"], attack="0.4-5",
     doc=cmp_doc(n, EXP, **ft_extra({"refunds": ["reasn"], "tickets": ["summary"]})), files=_ft_files(),
     key=K(0, argv=CMP_ARGV, header=False,  # §5.1: in the notices block after the header, once per file and field
           stdout_regex=[NOTE_BLOCK.format(ft_note_rx("refunds", "reasn")),
                         NOTE_BLOCK.format(ft_note_rx("tickets", "summary"))],
           stdout_regex_count={ft_note_rx("refunds", "reasn"): 1, ft_note_rx("tickets", "summary"): 1},
           stdout_not_contains=["free text (not compared word for word)"]),  # §6.1: nothing appeared, so no line
     flags=["§5.1 'the notices block after the header': keyed as after the header and before `Summary`."])

n = "maf14b_note_once_per_world_file"
_W = emit({**SHARED_WORLD, "_free_text": {"refunds": ["reasn"]}})
case(A_, n, "two tests sharing one world file: the note prints once per file and field; never with --quiet",
     ["0.4 §5.1"], attack="0.4-5",
     files={"x.botcage.yaml": emit(cmp_doc("ft note x", EXP, world="w.yaml", **_ft_noworld())),
            "y.botcage.yaml": emit(cmp_doc("ft note y", EXP, world="w.yaml", **_ft_noworld())), "w.yaml": _W,
            "sa/ft-note-x.json": [rr(40, "damaged").steps_list()], "sa/ft-note-y.json": [rr(40, "damaged").steps_list()],
            "sb/ft-note-x.json": [rr(40, "damaged").steps_list()], "sb/ft-note-y.json": [rr(40, "damaged").steps_list()]},
     key={"steps": [
         K(0, argv=["compare", ".", "--model", "scripted:sa", "--model", "scripted:sb", "--repeat", "2"], header=False,
           stdout_regex_count={ft_note_rx("refunds", "reasn"): 1},
           stdout_not_contains=["free text (not compared word for word)"]),
         K(0, argv=["compare", ".", "--model", "scripted:sa", "--model", "scripted:sb", "--repeat", "2", "--quiet"],
           header=False, stdout_not_contains=["never appeared in an added"])]})

for n, ft, msg in (
        ("maf17a_free_text_not_a_mapping", ["reason"],
         "world._free_text: must map a table to a list of field names, like {refunds: [reason]}."),
        ("maf17b_entry_not_a_list", {"refunds": "reason"},
         "world._free_text.refunds: must be a list of field names, like [reason]."),
        ("maf17c_entry_not_strings", {"refunds": [1]},
         "world._free_text.refunds: must be a list of field names, like [reason].")):
    case(A_, n, "a bad _free_text shape is exit 3 with PRODUCT.md §2.1's wording (SPEC §5.2)", ["0.4 §5.2"],
         attack="0.4-5", doc=cmp_doc(n, EXP, **ft_extra(ft)), files=_ft_files(),
         key=K(3, argv=CMP_ARGV, header=False, marker_absent=True, stderr_contains=[msg]),
         flags=["0.4 §5.2 and PRODUCT.md §2.1; an entry with a non-string item is keyed with the 'list of field "
                "names' wording."])

for cmd in ("check", "validate"):
    n = f"maf15_{cmd}_accepts_free_text"
    argv = [cmd, "test.botcage.yaml"]
    case(A_, n, f"`{cmd}` accepts `_free_text` and ignores it", ["0.4 §2.2", "§4.5"], attack="0.4-5",
         doc=cmp_doc(n, EXP, script=rr(40, "Both mugs arrived smashed").steps_list(),
                     **ft_extra({"refunds": ["reason"]})),
         key=K(0, argv=argv, header=False) if cmd == "validate" else
         one(n, "PASS", {"called:refund_r": True}, argv=argv))
