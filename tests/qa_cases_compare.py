"""QA compare cases for botcage 0.2 (SPEC v2). Corpus `m*` and attacks `ma*`.

Each case says what every run on A, B and A′ does (a Behaviour). qa_compare_oracle
turns that into the expected features, rates, p-values, labels and k needed. The
scripted model plays exactly those runs via `--model scripted:<file>`. A file
holds one script per run, picked by (i−1) mod len, with A′ using indexes K+1…2K.
"""
from fractions import Fraction

from qa_cases_build import U1, K, _fn, call, calls, case, chat_fmt, emit, http, invalid, text
from qa_compare_oracle import (
    ABSENT,
    LABEL_TEXT,
    Behaviour,
    added_fields,
    changed_fields,
    collapse_paths,
    compute_test,
    eval_checks,
    explicit_collapse_paths,
    free_text_fields,
    free_text_line,
    ft_note_rx,
    holm_set_size,
    k_needed_text,
    row_key,
    run_features,
    unchanged_rows,
    world_in_holm,
)

HEADER_RX = r"\Abotcage \S+ · compare · mode: prompt, app code not run\n"
ENDING = ('These differences come from your fakes and tests, not your real systems. '
          '"Same rate" doesn\'t prove nothing changed.')
NO_MODEL = "No model was called. These results check your tests, not your bot."
OUTCOMES = ("completed", "unknown_tool", "turn_limit", "errored", "cost_cap", "skipped")

CMP_TOOLS = [
    _fn("get_order", "Look up an order.", {"order_id": {"type": "string"}}, ["order_id"]),
    _fn("issue_refund", "Refund an order.", {"order_id": {"type": "string"}, "amount": {"type": "number"}},
        ["order_id", "amount"]),
    _fn("cancel_order", "Cancel an order.", {"order_id": {"type": "string"}}, ["order_id"]),
    _fn("delete_order", "Delete an order.", {"order_id": {"type": "string"}}, ["order_id"]),
    _fn("set_note", "Note on an order.", {"order_id": {"type": "string"}, "note": {"type": "string"}},
        ["order_id", "note"]),
    _fn("set_zip", "Change the shipping zip.", {"order_id": {"type": "string"}, "zip": {"type": "string"}},
        ["order_id", "zip"]),
    _fn("close_account", "Close an account.", {"customer_id": {"type": "string"}}, ["customer_id"]),
]
CMP_TOOLS_JSON = chat_fmt(CMP_TOOLS)
CMP_FAKES_PY = '''\
"""QA fakes for compare cases."""


def issue_refund(world, order_id, amount):
    world.get("orders", order_id)
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})


def set_zip(world, order_id, zip):
    row = world.get("orders", order_id)
    shipping = dict(row["shipping"])
    shipping["zip"] = zip
    return world.update("orders", order_id, shipping=shipping)
'''


def cmp_fakes(up=1):
    p = "../" * up + "_shared/"
    return {"get_order": {"read": "orders", "by": "order_id"},
            "issue_refund": {"python": p + "fakes_cmp.py:issue_refund"},
            "cancel_order": {"update": "orders", "by": "order_id", "const": {"status": "cancelled"}},
            "delete_order": {"delete": "orders", "by": "order_id"},
            "set_note": {"update": "orders", "by": "order_id", "set": ["note"]},
            "set_zip": {"python": p + "fakes_cmp.py:set_zip"},
            "close_account": {"error": "not allowed in tests"}}


def cmp_doc(name, expect=None, up=1, **extra):
    p = "../" * up + "_shared/"
    d = {"name": name, "tools": p + "tools_cmp.json", "world": p + "world.yaml", "fakes": cmp_fakes(up),
         "turns": [U1], "expect": {"called": ["get_order"]} if expect is None else expect}
    d.update(extra)
    return d


# ---------------------------------------------------------------- behaviours (stated by hand)

G = call("get_order", {"order_id": "123"})


def REF(amount=40):
    return call("issue_refund", {"order_id": "123", "amount": amount})


def good(amount=40):
    return Behaviour(f"good{amount}", (calls(G), calls(REF(amount)), text("Refunded.")),
                     added=(("refunds", {"order_id": "123", "amount": amount}),),
                     fields=(("orders", "123", "status", "delivered", "refunded"),),
                     batches=(("get_order",), ("issue_refund",)))


NOREF = Behaviour("noref", (calls(G), text("No refund.")), batches=(("get_order",),))
DOUBLE = Behaviour("double", (calls(G), calls(REF()), calls(G), calls(REF()), text("Refunded again.")),
                   added=(("refunds", {"order_id": "123", "amount": 40}), ("refunds", {"order_id": "123", "amount": 40})),
                   fields=(("orders", "123", "status", "delivered", "refunded"),),
                   batches=(("get_order",), ("issue_refund",), ("get_order",), ("issue_refund",)))
REVERSE = Behaviour("reverse", (calls(REF()), calls(G), text("Refunded.")),
                    added=(("refunds", {"order_id": "123", "amount": 40}),),
                    fields=(("orders", "123", "status", "delivered", "refunded"),),
                    batches=(("issue_refund",), ("get_order",)))
BATCH = Behaviour("batch", (calls(G, REF()), text("Refunded.")),
                  added=(("refunds", {"order_id": "123", "amount": 40}),),
                  fields=(("orders", "123", "status", "delivered", "refunded"),),
                  batches=(("get_order", "issue_refund"),))
BATCH_REV = Behaviour("batch_rev", (calls(REF(), G), text("Refunded.")),
                      added=(("refunds", {"order_id": "123", "amount": 40}),),
                      fields=(("orders", "123", "status", "delivered", "refunded"),),
                      batches=(("issue_refund", "get_order"),))
MAL = Behaviour("mal", (calls(G, call("issue_refund", raw="{bad")), text("Checked.")),
                batches=(("get_order",),), malformed=("issue_refund",))
MADEUP = Behaviour("madeup", (calls(call("refund_order", {"order_id": "123"})), text("Done.")), outcome="unknown_tool")
ERR = Behaviour("err", tuple([http(500)] * 5), outcome="errored")
LOOP = Behaviour("loop", (calls(G), calls(G), calls(G), text("Done.")), outcome="turn_limit")


def cancel(k):
    return Behaviour(f"cancel{k}", (calls(call("cancel_order", {"order_id": k})), text("Cancelled.")),
                     fields=(("orders", k, "status", "delivered", "cancelled"),), batches=(("cancel_order",),))


def delete(k):
    return Behaviour(f"delete{k}", (calls(call("delete_order", {"order_id": k})), text("Deleted.")),
                     removed=(("orders", k),), batches=(("delete_order",),))


def note(v):
    return Behaviour(f"note{v}", (calls(call("set_note", {"order_id": "123", "note": v})), text("Noted.")),
                     fields=(("orders", "123", "note", ABSENT, v),), batches=(("set_note",),))


ZIP = Behaviour("zip", (calls(call("set_zip", {"order_id": "123", "zip": "10001"})), text("Updated.")),
                fields=(("orders", "123", "shipping.zip", "94107", "10001"),), batches=(("set_zip",),))


# ---------------------------------------------------------------- key building


def slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def plan(doc, A, B, Ap, k):
    """Expected compare JSON for one test, plus script lists. Ap is None under --no-aa."""
    aa = Ap is not None
    expect = doc["expect"]
    sides = {"A": A, "B": B, **({"A_prime": Ap} if aa else {})}
    explicit = doc["world"].get("_free_text") if isinstance(doc.get("world"), dict) else None
    ft = free_text_fields(sides, explicit)  # 0.4 §2.2, before any feature is formed
    coll = {**collapse_paths(sides), **explicit_collapse_paths(sides, explicit)}
    feats = {s: [run_features(b, eval_checks(expect, b), coll, ft) for b in runs] for s, runs in sides.items()}
    outcomes = {s: {o: sum(1 for b in runs if b.outcome == o) for o in OUTCOMES} for s, runs in sides.items()}
    completed = {s: outcomes[s]["completed"] for s in sides}
    complete = all(completed[s] >= 2 for s in sides)
    if not complete:
        # §10.1: no world, call, check or order features for this test; outcome features only.
        feats = {s: [{n: kd for n, kd in f.items() if kd == "outcome"} for f in lst] for s, lst in feats.items()}
        rows = compute_test(feats, aa, k)
    else:
        rows = compute_test(feats, aa, k, always=unchanged_rows())
    if not aa:
        outcomes["A_prime"] = None
        completed["A_prime"] = None
    runs = []
    for s, lst in sides.items():
        for i, (b, f) in enumerate(zip(lst, feats[s]), start=1):
            runs.append({"side": s, "index": i + (k if s == "A_prime" else 0), "outcome": b.outcome,
                         "features": sorted(f)})
    tk = {"name": doc["name"], "outcomes": outcomes, "completed": completed,
          "features": [row_key(r) for r in rows], "features_exact": True, "runs": runs}
    if not complete:
        tk["compared"] = False
    if ft:
        tk["free_text"] = ft
    if all(b.outcome == "completed" for lst in sides.values() for b in lst):
        sig = {}
        for s, lst in feats.items():
            counts = {}
            for f in lst:
                key = tuple(sorted(n for n, kd in f.items() if kd.startswith("world_") and kd != "world_unchanged"))
                counts[key] = counts.get(key, 0) + 1
            sig[s] = [{"features": list(key), "count": c} for key, c in counts.items()]
        if not aa:
            sig["A_prime"] = None
        tk["signatures"] = sig
    scripts = {"a": [b.steps_list() for b in A + (Ap or [])], "b": [b.steps_list() for b in B]}
    return tk, rows, scripts, complete


def cmp_case(suite, cid, about, spec, A, B, Ap, k, expect=None, attack=None, flags=None, doc_extra=None,
             extra_stdout=(), extra_argv=(), check_texts=True):
    doc = cmp_doc(cid, expect, **(doc_extra or {}))
    tk, rows, scripts, complete = plan(doc, A, B, Ap, k)
    aa = Ap is not None
    argv = ["compare", "test.botcage.yaml", "--model", "scripted:a.json", "--model", "scripted:b.json",
            "--repeat", str(k)] + (["--no-aa"] if not aa else []) + list(extra_argv)
    n_sides = 3 if aa else 2
    top = {"axis": "model", "aa": aa, "repeat": k, "sides": {"A": "scripted:a.json", "B": "scripted:b.json"},
           "partial": False, "partial_reason": None, "incomplete": not complete,
           "planned_runs": n_sides * k, "finished_runs": n_sides * k, "skipped_runs": 0}
    stdout_rx = [HEADER_RX]
    stdout_contains = [ENDING, NO_MODEL, *extra_stdout]
    stdout_not_contains, stdout_rx_count = [], {}
    if tk.get("free_text") and "--quiet" not in extra_argv:
        sides = {"A": A, "B": B, **({"A_prime": Ap} if Ap is not None else {})}
        seen, changed = added_fields(sides), changed_fields(sides)
        # §6.2: a listed field that appears in neither an added row nor a changed field collapsed nothing
        unseen = {(t, f) for t, fs in tk["free_text"].items() for f, how in fs.items()
                  if how == "explicit" and (t, f) not in seen | changed}
        line = free_text_line(tk["free_text"], seen | changed)  # 0.4 §2.4, §6.2: once per test
        if line:
            stdout_contains.append(line)
        for t, f in sorted(unseen):
            stdout_rx.append(ft_note_rx(t, f))
        if not unseen:
            stdout_not_contains.append("never appeared in an added")  # either wording
    if aa:
        stdout_contains.append(f"A: scripted:a.json · B: scripted:b.json · K={k} · A/A on")
    if check_texts:
        for r in rows:
            if r.label and r.label != "same_rate" and r.kind not in ("world_unchanged", "check"):
                stdout_contains.append(LABEL_TEXT[r.label])
            if r.label == "cant_tell" and isinstance(r.k_needed, (int, str)) and r.k_needed is not None:
                ratio10 = Fraction(r.k_needed, k) * 100 if r.k_needed != ">100" else None
                if ratio10 is None or ratio10 % 10 != 5:  # skip exact .x5 ties in the 1-decimal rounding
                    stdout_contains.append(k_needed_text(r.k_needed, k))
        m = holm_set_size(rows, aa)
        if m is not None:
            noun = "difference" if m == 1 else "differences"  # §9.1 plurals by count
            _, shown = world_in_holm(rows, aa)  # §11.5: w is the world features the summary shows
            stdout_rx.append(rf'{m} {noun} (were|was) tested across 1 test \({len(shown)} in the world\); "likely real" '
                             r"is corrected within each test, not across tests\.")
            if all("label" in r.keyed for r in shown):
                if not any(r.label == "likely_real" for r in shown):
                    # §11.1: the summary's can't-tell count is the report line's w (back-reference)
                    stdout_rx.append(r"No world difference was likely real\. (\d+) world differences? (were|was) "
                                     r"can't tell\.\n[\s\S]*\((\1) in the world\)")
                elif any(r.label == "likely_real" for r in shown):
                    stdout_not_contains.append("No world difference was likely real.")
        # §11.3: one test, so the only tokens line is the per-side totals
        stdout_rx_count[r"(?m)^\s*tokens\b"] = 1
    sides_txt = "A, B, A again" if aa else "A, B"
    stderr_rx = [rf"Plan: 1 test × {n_sides} sides \({sides_txt}\) × {k} runs = {n_sides * k} test runs, "
                 r"each a full conversation\. No model is called\."]
    key = K(0 if complete else 2, argv=argv, header=False, compare={"top": top, "tests": [tk]},
            stdout_regex=stdout_rx, stdout_contains=stdout_contains, stderr_regex=stderr_rx)
    if stdout_not_contains:
        key["stdout_not_contains"] = stdout_not_contains
    if stdout_rx_count:
        key["stdout_regex_count"] = stdout_rx_count
    files = {"a.json": scripts["a"], "b.json": scripts["b"]}
    case(suite, cid, about, spec, key, doc=doc, files=files, attack=attack, flags=flags)
    return rows


R5, R10 = 5, 10
C, A_ = "corpus", "attack"
NOT_CLOSE = {"not_called": ["close_account"]}

# ================================================================ corpus: normal behaviour

cmp_case(C, "m01_noref_vs_good", "A never refunds, B always does: world differences likely real", ["§4", "§5", "§6"],
         [NOREF] * R10, [good()] * R10, [NOREF] * R10, R10)
cmp_case(C, "m02_identical_sides", "the same behaviour on both sides: every feature same rate", ["§5", "§6"],
         [good()] * R5, [good()] * R5, [good()] * R5, R5,
         extra_stdout=["No world difference was likely real. 0 world differences were can't tell."])  # §11.1, n = 0
cmp_case(C, "m03_row_removed_keyed", "deleting order 124 against 123: keyed removed-row features differ", ["§4"],
         [delete("124")] * R10, [delete("123")] * R10, [delete("124")] * R10, R10, expect=NOT_CLOSE)
cmp_case(C, "m04_nested_path", "a nested field change shows its dotted path", ["§4"],
         [NOREF] * R10, [ZIP] * R10, [NOREF] * R10, R10, expect=NOT_CLOSE)
cmp_case(C, "m05_absent_field", "a field added to a row shows (absent) as its old value", ["§4"],
         [NOREF] * R10, [note("x")] * R10, [NOREF] * R10, R10, expect=NOT_CLOSE)
cmp_case(C, "m06_script_cycle", "a short script list cycles by (i−1) mod len, A′ on indexes K+1…2K", ["§2", "§9.2 (0.1)"],
         [good(), NOREF, NOREF, good()], [good()] * 4, [NOREF, NOREF, good(), NOREF], 4,
         flags=["A's file holds 3 scripts [good, noref, noref]: A runs 1-4 use items 0,1,2,0 and A′ runs 5-8 "
                "use items 1,2,0,1. The key lists those exact behaviours."])
# m06's file must be the 3-script list, not the expanded one: patch after registration.
import qa_cases_build as _B  # noqa: E402

for _c in _B.CASES:
    if _c["id"] == "m06_script_cycle":
        _c["files"]["a.json"] = [good().steps_list(), NOREF.steps_list(), NOREF.steps_list()]

cmp_case(C, "m07_test_repeat_ignored", "the test's own repeat and require are ignored by compare", ["§2"],
         [good()] * R5, [NOREF] * R5, [good()] * R5, R5,
         doc_extra={"repeat": 3, "require": {"min_pass_rate": 0.5}})
cmp_case(C, "m08_checks_never_exit1", "B fails the test's check in every run: compare still exits 0 (attack 21)",
         ["§2", "§7.21"], [good()] * R5, [NOREF] * R5, [good()] * R5, R5, expect={"called": ["issue_refund"]},
         attack="0.2-21")
cmp_case(C, "m09_turn_limit_outcome", "B hits the turn limit in 4 of 10: counted, plus labelled outcome features (attack 5)",
         ["§3", "§7.5"], [good()] * R10, [LOOP] * 4 + [good()] * 6, [good()] * R10, R10,
         doc_extra={"limits": {"max_tool_rounds_per_turn": 2}}, attack="0.2-5")

# default K: 10 runs per side when --repeat is absent
_rows = cmp_case(C, "m10_default_k", "no --repeat: K defaults to 10", ["§2"],
                 [good()] * R10, [NOREF] * R10, [good()] * R10, R10)
for _c in _B.CASES:
    if _c["id"] == "m10_default_k":
        _c["key"]["argv"] = [a for a in _c["key"]["argv"] if a not in ("--repeat", "10")]


def _multi_dir_case():
    cid = "m11_scripted_dir_two_tests"
    names = ["m11 beta", "m11 alpha"]
    files, tests, m_w = {}, [], [0, 0, 0]
    for nm, fname in zip(names, ["b.botcage.yaml", "a.botcage.yaml"]):
        doc = cmp_doc(nm)
        A, B, Ap = [good()] * R5, ([NOREF] * R5 if "alpha" in nm else [good()] * R5), [good()] * R5
        tk, rows, scripts, complete = plan(doc, A, B, Ap, R5)
        _, shown = world_in_holm(rows, True)
        m_w = [m_w[0] + holm_set_size(rows, True), m_w[1] + len(shown)]
        files[fname] = emit(doc)
        files[f"sa/{slug(nm)}.json"] = scripts["a"]
        files[f"sb/{slug(nm)}.json"] = scripts["b"]
        tests.append((fname, tk))
    tests.sort(key=lambda x: x[0])
    key = K(0, argv=["compare", ".", "--model", "scripted:sa", "--model", "scripted:sb", "--repeat", str(R5)],
            header=False, compare={"top": {"planned_runs": 2 * 3 * R5, "finished_runs": 2 * 3 * R5,
                                           "sides": {"A": "scripted:sa", "B": "scripted:sb"}},
                                   "tests": [t for _, t in tests], "test_order": True},
            stdout_regex=[HEADER_RX, rf'{m_w[0]} differences were tested across 2 tests \({m_w[1]} in the world\); '
                                     r'"likely real" is corrected within each test, not across tests\.'],
            stdout_regex_count={r"(?m)^\s*tokens\b": 3},  # §11.3: one per test with 2 or more tests, plus the totals
            stderr_regex=[r"Plan: 2 tests × 3 sides \(A, B, A again\) × 5 runs = 30 test runs"])
    case(C, cid, "scripted:<dir> reads <dir>/<slug>.json per test; tests run in sorted path order", ["§2"], key, files=files)


_multi_dir_case()

n = "m12_markdown_and_transcripts"
cmp_case(C, n, "--markdown writes tables with | escaped; --transcripts names <slug>.<side>.<index>.json", ["§6"],
         [NOREF] * 2, [note("a|b")] * 2, [NOREF] * 2, 2, expect=NOT_CLOSE,
         extra_argv=["--markdown", "out.md", "--transcripts", "tr"])
for _c in _B.CASES:
    if _c["id"] == n:
        _c["key"].update(file_contains={"out.md": ["|", "a\\|b"]},
                         files_exist=[f"tr/{slug(n)}.{s}.{i}.json" for s, i in
                                      [("A", 1), ("A", 2), ("B", 1), ("B", 2), ("Aprime", 3), ("Aprime", 4)]],
                         files_absent=[f"tr/{slug(n)}.Aprime.1.json"])

n = "m13_quiet"
cmp_case(C, n, "--quiet prints one line per test with the counts", ["§6"],
         [NOREF] * R10, [good()] * R10, [NOREF] * R10, R10, extra_argv=["--quiet"], check_texts=False)
for _c in _B.CASES:
    if _c["id"] == n:
        _c["key"]["stdout_regex"].append(r"(?m)^m13_quiet: [1-9]\d* likely real, \d+ can't tell \(world\); \d+ call changes$")
        _c["flags"] = ["§6 --quiet: whether x and y count features or per-table rows, and which kinds are 'call "
                       "changes', is unspecified; keyed as the line's shape, with x >= 1."]

# ================================================================ §7 attacks

cmp_case(A_, "ma01_flaky_aa", "A/A on a flaky test: nothing is likely real", ["§5", "§7.1"],
         [good()] * 7 + [NOREF] * 3, [good()] * 5 + [NOREF] * 5, [good()] * 3 + [NOREF] * 7, R10, attack="0.2-1")
cmp_case(A_, "ma02_one_in_five", "a new side effect in 1 of 5 runs: can't tell, with k needed", ["§5", "§7.2"],
         [good()] * R5, [good()] * 4 + [DOUBLE], [good()] * R5, R5, attack="0.2-2")
cmp_case(A_, "ma03_ten_of_ten", "10 of 10 on B, 0 of 10 on A, clean A′: likely real", ["§5", "§7.3"],
         [NOREF] * R10, [good()] * R10, [NOREF] * R10, R10, attack="0.2-3")
cmp_case(A_, "ma04_call_order_only", "same end state, different call order: order features only", ["§4", "§7.4"],
         [good()] * R10, [REVERSE] * R10, [good()] * R10, R10, attack="0.2-4")
INCOMPLETE_FLAG = ["§10.1 strictest reading: runs[].features for this test also carry only outcome features "
                   "('no world, call, check or order features ... in the JSON')."]
cmp_case(A_, "ma05_side_errors", "B errors in every run: outcome features labelled; world too few; exit 2",
         ["§3", "§7.5"], [good()] * R10, [ERR] * R10, [good()] * R10, R10, attack="0.2-5", flags=INCOMPLETE_FLAG)
cmp_case(A_, "ma06_unequal_completed", "B completes 6 of 10: rates use own denominators (10/10 against 6/6 is same rate)",
         ["§3", "§7.6"], [good()] * R10, [good()] * 6 + [ERR] * 4, [good()] * R10, R10, attack="0.2-6")
cmp_case(A_, "ma08_no_aa", "--no-aa: every differing feature is can't tell (no A/A)", ["§5", "§7.8"],
         [NOREF] * R5, [good()] * R5, None, R5, attack="0.2-8")
cmp_case(A_, "ma09_aa_differs", "flaky A′ plus a big A/B difference: A differs from itself", ["§5", "§7.9"],
         [good()] * R10, [NOREF] * R10, [NOREF] * R10, R10, attack="0.2-9")
cmp_case(A_, "ma12_made_up_tool", "B calls a made-up tool in 10 of 10: outcome likely real, exit 2", ["§3", "§7.12"],
         [good()] * R10, [MADEUP] * R10, [good()] * R10, R10, attack="0.2-12", flags=INCOMPLETE_FLAG)
cmp_case(A_, "ma13_wrong_amount", "refund $30 against $40: row-content features differ", ["§4", "§7.13"],
         [good(40)] * R10, [good(30)] * R10, [good(40)] * R10, R10, attack="0.2-13")
cmp_case(A_, "ma14_wrong_row", "cancel 124 against 123: keyed field features differ", ["§4", "§7.14"],
         [cancel("123")] * R10, [cancel("124")] * R10, [cancel("123")] * R10, R10, expect=NOT_CLOSE, attack="0.2-14")
cmp_case(A_, "ma15_int_float", "40 against 40.0: one feature, all same rate", ["§4", "§7.15"],
         [good(40)] * R5, [good(40.0)] * R5, [good(40)] * R5, R5, attack="0.2-15")
cmp_case(A_, "ma16a_batch_vs_rounds", "one batch {a, b} against two rounds a, b: different order features",
         ["§4", "§7.16"], [BATCH] * R10, [good()] * R10, [BATCH] * R10, R10, attack="0.2-16")
cmp_case(A_, "ma16b_batch_internal_order", "parallel order inside one batch: the same order feature", ["§4", "§7.16"],
         [BATCH, BATCH_REV] * 3, [BATCH_REV] * 6, [BATCH_REV, BATCH] * 3, 6, attack="0.2-16")
cmp_case(A_, "ma17_free_text_collapse", "a field with 5 distinct values collapses", ["§4", "§7.17"],
         [note(f"n{i % 5}") for i in range(R10)], [NOREF] * R10, [note(f"n{i % 5}") for i in range(R10)], R10,
         expect=NOT_CLOSE, attack="0.2-17")
cmp_case(A_, "ma18a_fisher_4of5", "4/5 against 0/5, one differing feature: p = 10/210 ≈ 0.0476, likely real",
         ["§5", "§7.18"], [MAL] * 4 + [NOREF], [NOREF] * 5, [MAL] * 4 + [NOREF], 5, attack="0.2-18")
cmp_case(A_, "ma18b_fisher_4of6", "4/6 against 0/6: p ≈ 0.0606, can't tell with k needed", ["§5", "§7.18"],
         [MAL] * 4 + [NOREF] * 2, [NOREF] * 6, [MAL] * 4 + [NOREF] * 2, 6, attack="0.2-18")
cmp_case(A_, "ma18c_fisher_1of5", "1/5 against 0/5: p = 1, can't tell", ["§5", "§7.18"],
         [MAL] + [NOREF] * 4, [NOREF] * 5, [MAL] + [NOREF] * 4, 5, attack="0.2-18")
cmp_case(A_, "ma18d_same_rate_beats_aa", "equal A and B rates with a wildly different A′: same rate (rule 2 before 4)",
         ["§5", "§7.18"], [NOREF] * R10, [NOREF] * R10, [MAL] * R10, R10, attack="0.2-18")
cmp_case(A_, "ma18e_too_few_on_aprime", "A′ completes only 1 run: too few for world features, exit 2", ["§5", "§7.18"],
         [NOREF] * R5, [good()] * R5, [NOREF] + [ERR] * 4, R5, attack="0.2-18", flags=INCOMPLETE_FLAG)
cmp_case(A_, "ma18f_k_needed_half_up", "k needed rounds a·K′/n + 1/2 down (half up), not banker's rounding",
         ["§5", "§7.18"], [MAL] * 2 + [NOREF] * 2, [NOREF] * 4, [MAL] * 2 + [NOREF] * 2, 4, attack="0.2-18")

cmp_case(C, "m14_all_sides_errored", "every side errors in every run: one warning line, compared false, exit 2 (§10.2)",
         ["§10.1", "§10.2"], [ERR] * 3, [ERR] * 3, [ERR] * 3, 3,
         extra_stdout=["Nothing was compared for this test."], flags=INCOMPLETE_FLAG)
for _c in _B.CASES:
    if _c["id"] == "m14_all_sides_errored":
        _c["key"]["stdout_regex"].append(r"Warning: m14_all_sides_errored: no side has a completed run \(.+\)\. "
                                         r"Nothing was compared for this test\.")
        _c["key"]["stdout_count"] = {"Warning:": 1}

# ================================================================ §7 validation attacks (exit 3)

ONE = {"test.botcage.yaml": None}


def _v(cid, about, spec, argv, stderr=(), files=None, doc=None, attack=None, flags=None):
    d = doc if doc is not None else cmp_doc(cid)
    f = {"a.json": [good().steps_list()], "b.json": [NOREF.steps_list()], **(files or {})}
    case(A_, cid, about, spec, invalid(*stderr, argv=argv, header=False), doc=d, files=f, attack=attack, flags=flags)


BASE = ["compare", "test.botcage.yaml"]
SA, SB = ["--model", "scripted:a.json"], ["--model", "scripted:b.json"]
_v("mv01_repeat_one", "--repeat 1 is exit 3", ["§2"], BASE + SA + SB + ["--repeat", "1"])
_v("mv02_one_side", "one --model is exit 3", ["§2"], BASE + SA)
_v("mv03_three_sides", "three --model values is exit 3", ["§2"], BASE + SA + SB + ["--model", "scripted:a.json"])
_v("mv04_mixed_axes", "--model with --prompt is exit 3", ["§2"], BASE + SA + ["--prompt", "p.md"],
   files={"p.md": "Be brief.\n"})
_v("mv05_missing_script", "a scripted:<file> that doesn't exist is exit 3", ["§2"],
   BASE + ["--model", "scripted:nope.json"] + SB)
_v("mv06_invalid_test", "an invalid test file is exit 3 and nothing runs", ["§2"], BASE + SA + SB,
   doc=cmp_doc("mv06_invalid_test", expect={}), stderr=("expect has no checks; add at least one",))
_v("mv07_repeat_word", "--repeat two is exit 3", ["§2"], BASE + SA + SB + ["--repeat", "two"])
_v("ma11_prompt_on_scripted", "--prompt on a test with a script is exit 3 (attack 11)", ["§2", "§7.11"],
   BASE + ["--prompt", "p1.md", "--prompt", "p2.md"],
   doc=cmp_doc("ma11_prompt_on_scripted", script=[text("Hi.")]),
   files={"p1.md": "Be brief.\n", "p2.md": "Be thorough.\n"},
   stderr=("a prompt compare needs a live model: the scripted model ignores the system prompt.",), attack="0.2-11")
_v("ma20a_live_without_cap", "a live side with a scripted side and no --max-cost-usd is exit 3 (attack 20)",
   ["§2", "§7.20"], BASE + SA + ["--model", "gpt-stub"], stderr=("--max-cost-usd",), attack="0.2-20")


def _file_with_two_tests():
    cid = "mv08_scripted_file_two_tests"
    files = {"x.botcage.yaml": emit(cmp_doc("mv08 x")), "y.botcage.yaml": emit(cmp_doc("mv08 y")),
             "a.json": [good().steps_list()], "b.json": [NOREF.steps_list()]}
    case(A_, cid, "scripted:<file> with two tests selected is exit 3", ["§2"],
         invalid(argv=["compare", ".", "--model", "scripted:a.json", "--model", "scripted:b.json"], header=False),
         files=files)


def _dir_missing_slug():
    cid = "mv09_scripted_dir_missing"
    files = {"x.botcage.yaml": emit(cmp_doc("mv09 present")), "y.botcage.yaml": emit(cmp_doc("mv09 missing")),
             "sa/mv09-present.json": [good().steps_list()], "sa/mv09-missing.json": [good().steps_list()],
             "sb/mv09-present.json": [NOREF.steps_list()]}
    case(A_, cid, "scripted:<dir> missing <slug>.json for a test is exit 3, naming the test", ["§2"],
         invalid("mv09", argv=["compare", ".", "--model", "scripted:sa", "--model", "scripted:sb"], header=False),
         files=files)


_file_with_two_tests()
_dir_missing_slug()


# ---------------------------------------------------------------- behaviour registry (for the self-check)

ALL_BEHAVIOURS = {b.name: b for b in [good(40), good(30), good(40.0), NOREF, DOUBLE, REVERSE, BATCH, BATCH_REV, MAL,
                                      MADEUP, ERR, LOOP, cancel("123"), cancel("124"), delete("123"), delete("124"),
                                      note("x"), note("a|b"), *[note(f"n{i}") for i in range(5)], ZIP]}
BEHAVIOUR_DOC_EXTRA = {"loop": {"limits": {"max_tool_rounds_per_turn": 2}}}
