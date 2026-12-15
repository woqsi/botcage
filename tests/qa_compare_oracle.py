"""QA's independent oracle for `botcage compare` (0.2 SPEC v2 §3–§5). Test-only.

Written from the SPEC alone, never from Eng's code. Each case says what every run
does (a Behaviour). The oracle renders the §4 features, then computes:
- rates with their denominators (§3);
- the two-sided Fisher exact p in integer arithmetic (§5);
- Holm within the test, the label precedence, and the k needed.

The generator writes the results into each compare case's key.json.

Where SPEC v2 is ambiguous, the oracle evaluates every reading, and a value is
keyed only when all readings agree. Otherwise it is left out of the key and
flagged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from math import comb

ALPHA = Fraction(1, 20)
TABLES = ["customers", "events", "orders", "products", "refunds", "tickets"]  # the shared world's tables
KEY_FIELD = {"products": "sku"}  # all others use `id`
KIND_GROUP = {"world_rows": 0, "world_row_added": 0, "world_row_removed": 0, "world_field": 0,
              "world_field_collapsed": 0, "world_unchanged": 0, "called": 1, "call_count": 1,
              "malformed": 2, "check": 3, "outcome": 4, "order": 5}
FINISHED_OUTCOMES = ("completed", "unknown_tool", "turn_limit", "errored")


# --------------------------------------------------------------------------- display (§4)

def canon(v) -> str:
    """Canonical JSON: sorted keys, no spaces after separators, integral numbers as integers."""
    def norm(x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, float) and x.is_integer():
            return int(x)
        if isinstance(x, dict):
            return {k: norm(w) for k, w in x.items()}
        if isinstance(x, list):
            return [norm(w) for w in x]
        return x
    return json.dumps(norm(v), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


ABSENT = object()


def _val(v) -> str:
    return "(absent)" if v is ABSENT else canon(v)


@dataclass(frozen=True)
class Behaviour:
    """What one scripted run does, stated by hand from the script and the shared fixtures."""
    name: str
    steps: tuple                      # the scripted model steps (JSON-able)
    outcome: str = "completed"
    added: tuple = ()                 # ((table, row_without_key_field), ...)
    removed: tuple = ()               # ((table, key), ...)
    fields: tuple = ()                # ((table, key, dotted_path, from, to), ...); ABSENT allowed
    batches: tuple = ()               # dispatched call names per model reply: (("get_order",), ...)
    malformed: tuple = ()             # tool names with >= 1 malformed attempt

    def steps_list(self):
        return json.loads(json.dumps(list(self.steps)))


def unchanged_rows(tables=TABLES) -> dict[str, str]:
    return {f"world.{t}: unchanged": "world_unchanged" for t in tables}


def run_features(b: Behaviour, checks: dict[str, bool], collapse: dict[tuple, int],
                 ft: dict | None = None) -> dict[str, str]:
    """{display: kind} for one run. Non-completed runs carry only their outcome feature.

    ft is 0.4 §2's free-text decision for the test ({table: {field: "auto"|"explicit"}}).
    """
    out: dict[str, str] = {f"outcome: {b.outcome}": "outcome"}
    if b.outcome != "completed":
        return out
    touched = set()
    added_n: dict[str, int] = {}
    for t, row in b.added:
        added_n[t] = added_n.get(t, 0) + 1
        out[f"world.{t}: + {canon_ft(collapse_row(t, row, ft or {}))}"] = "world_row_added"
        touched.add(t)
    for t, n in added_n.items():
        out[f"world.{t}: +{n} {'row' if n == 1 else 'rows'}"] = "world_rows"
    removed_n: dict[str, int] = {}
    for t, key in b.removed:
        removed_n[t] = removed_n.get(t, 0) + 1
        out[f"world.{t}: - {canon(key)}"] = "world_row_removed"
        touched.add(t)
    for t, n in removed_n.items():
        out[f"world.{t}: -{n} {'row' if n == 1 else 'rows'}"] = "world_rows"
    for t, key, path, frm, to in b.fields:
        touched.add(t)
        if (t, canon(key), path) in collapse:
            d = collapse[(t, canon(key), path)]
            out[f"world.{t}[{canon(key)}].{path}: changed ({d} distinct values)"] = "world_field_collapsed"
        else:
            out[f"world.{t}[{canon(key)}].{path}: {_val(frm)} → {_val(to)}"] = "world_field"
    for t in TABLES:
        if t not in touched:
            out[f"world.{t}: unchanged"] = "world_unchanged"
    counts: dict[str, int] = {}
    for batch in b.batches:
        for nm in batch:
            counts[nm] = counts.get(nm, 0) + 1
    for nm, c in counts.items():
        out[f"called {nm}"] = "called"
        out[f"called {nm} ×{c}"] = "call_count"
    for nm in b.malformed:
        out[f"attempted {nm} (malformed)"] = "malformed"
    chunks = []
    for batch in b.batches:
        if not batch:
            continue
        s = sorted(batch)
        chunks.append(s[0] if len(s) == 1 else "[" + " + ".join(s) + "]")
    if chunks:
        out["order: " + " → ".join(chunks)] = "order"
    for name, passed in checks.items():
        if passed:
            out[f"check {name}: pass"] = "check"
    return out


def eval_checks(expect: dict, b: Behaviour) -> dict[str, bool]:
    """The 0.1 checks QA uses in compare tests: called / not_called only."""
    names = {nm for batch in b.batches for nm in batch}
    res = {}
    for t in expect.get("called", []):
        res[f"called:{t}"] = t in names
    for t in expect.get("not_called", []):
        res[f"not_called:{t}"] = t not in names and t not in b.malformed
    unknown = set(expect) - {"called", "not_called"}
    assert not unknown, f"oracle can't evaluate checks {unknown}"
    return res


def collapse_paths(runs_by_side: dict[str, list[Behaviour]]) -> dict[tuple, int]:
    """§4: a path with more than 3 distinct `to` values on any one side collapses.

    d is keyed only when the max-per-side count equals the union count, so the
    ambiguity in 'changed (<d> distinct values)' can't matter.
    """
    per_side: dict[tuple, dict[str, set]] = {}
    for side, runs in runs_by_side.items():
        for b in runs:
            if b.outcome != "completed":
                continue
            for t, key, path, _frm, to in b.fields:
                per_side.setdefault((t, canon(key), path), {}).setdefault(side, set()).add(_val(to))
    out = {}
    for k, sides in per_side.items():
        mx = max(len(v) for v in sides.values())
        if mx > 3:
            union = len(set().union(*sides.values()))
            assert union == mx, f"collapse d is ambiguous for {k}: max {mx} vs union {union}"
            out[k] = mx
    return out


# --------------------------------------------------------------------------- 0.4 §2: free text in rows

FREE = "@@QA-FREE-TEXT@@"  # a sentinel no case uses; displayed as the bare token <free text>


def is_prose(v) -> bool:
    """0.4 §2.1: a non-empty string with at least one whitespace character."""
    return isinstance(v, str) and v != "" and any(c.isspace() for c in v)


def free_text_fields(runs_by_side: dict[str, list[Behaviour]], explicit: dict | None = None) -> dict:
    """0.4 §2.2: {table: {field: "auto" | "explicit"}}, decided once per test on completed runs.

    A table listed in `_free_text` uses only its listed fields (auto off there). Elsewhere a field is
    free text when, on any ONE side, the added rows hold more than 3 distinct prose values of it.
    """
    explicit = explicit or {}
    out: dict = {t: {f: "explicit" for f in fs} for t, fs in explicit.items() if fs}
    per: dict[tuple, dict[str, set]] = {}
    for side, runs in runs_by_side.items():
        for b in runs:
            if b.outcome != "completed":
                continue
            for t, row in b.added:
                if t in explicit:
                    continue
                for f, v in row.items():
                    if is_prose(v):
                        per.setdefault((t, f), {}).setdefault(side, set()).add(canon(v))
    for (t, f), sides in per.items():
        if max(len(v) for v in sides.values()) > 3:
            out.setdefault(t, {})[f] = "auto"
    return {t: dict(sorted(fs.items())) for t, fs in sorted(out.items()) if fs}


def collapse_row(t: str, row: dict, ft: dict) -> dict:
    """0.4 §2.3: auto fields replace prose values only; explicit fields replace every non-empty string."""
    rule = ft.get(t, {})
    out = {}
    for f, v in row.items():
        r = rule.get(f)
        if (r == "auto" and is_prose(v)) or (r == "explicit" and isinstance(v, str) and v != ""):
            out[f] = FREE
        else:
            out[f] = v
    return out


def canon_ft(v) -> str:
    return canon(v).replace(json.dumps(FREE), "<free text>")


def explicit_collapse_paths(runs_by_side: dict[str, list[Behaviour]], explicit: dict | None) -> dict[tuple, int]:
    """0.4 §2.3: an explicit field also collapses world_field changes, whatever its distinct count."""
    per_side: dict[tuple, dict[str, set]] = {}
    for side, runs in runs_by_side.items():
        for b in runs:
            if b.outcome != "completed":
                continue
            for t, key, path, _frm, to in b.fields:
                if path.split(".")[0] in (explicit or {}).get(t, []):
                    per_side.setdefault((t, canon(key), path), {}).setdefault(side, set()).add(_val(to))
    out = {}
    for k, sides in per_side.items():
        mx = max(len(v) for v in sides.values())
        union = len(set().union(*sides.values()))
        assert union == mx, f"forced collapse d is ambiguous for {k}: max {mx} vs union {union}"
        out[k] = mx
    return out


FT_LINE_END = "To compare a field exactly, list its table in _free_text without that field."


def free_text_line(ft: dict, appeared: set | None = None) -> str | None:
    """0.4 §2.4's report line, fields sorted by table then field.

    0.4 §6.1: explicit fields that never appeared in an added row are left out (the note covers them).
    `appeared` is the set of (table, field) seen in added rows; None means "don't filter". Returns None
    when nothing is left, so no line prints.
    """
    parts = [f"{t}.{f} ({'auto' if how == 'auto' else '_free_text'})"
             for t in sorted(ft) for f, how in sorted(ft[t].items())
             if appeared is None or how == "auto" or (t, f) in appeared]
    return f"free text (not compared word for word): {', '.join(parts)}. {FT_LINE_END}" if parts else None


def ft_note_rx(table: str, field: str) -> str:
    """0.4 §6.2's note, as a regex: the possessive is `<t>'s` (§6.2's template) or `<t>'` (§6.1's example)."""
    return (re.escape(f"note: _free_text field {table}.{field} never appeared in an added or changed row, so it "
                      f"collapses nothing, and {table}") + "'s?" + re.escape(" other fields are compared exactly."))


def added_fields(runs_by_side: dict[str, list[Behaviour]]) -> set:
    return {(t, f) for runs in runs_by_side.values() for b in runs if b.outcome == "completed"
            for t, row in b.added for f in row}


def changed_fields(runs_by_side: dict[str, list[Behaviour]]) -> set:
    return {(t, path.split(".")[0]) for runs in runs_by_side.values() for b in runs if b.outcome == "completed"
            for t, _k, path, _f, _to in b.fields}


# --------------------------------------------------------------------------- statistics (§5)

def fisher(a: int, na: int, b: int, nb: int) -> Fraction:
    """Two-sided Fisher exact p, with integer weights and no tolerance (§5)."""
    s = a + b
    lo, hi = max(0, s - nb), min(na, s)
    w_obs = comb(na, a) * comb(nb, b)
    tot = sum(comb(na, x) * comb(nb, s - x) for x in range(lo, hi + 1) if comb(na, x) * comb(nb, s - x) <= w_obs)
    return Fraction(tot, comb(na + nb, s))


def holm(ps: list[Fraction]) -> list[Fraction]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [Fraction(0)] * m
    running = Fraction(0)
    for rank, i in enumerate(order, start=1):
        running = max(running, min(Fraction(1), (m - rank + 1) * ps[i]))
        adj[i] = running
    return adj


def scale(x: int, n: int, k: int) -> int:
    """floor(x/n * k + 1/2), exactly (§5 k needed)."""
    return (Fraction(x, n) * k + Fraction(1, 2)).__floor__()


@dataclass
class FeatureRow:
    feature: str
    kind: str
    a: int
    b: int
    a_prime: int | None
    n_a: int
    n_b: int
    n_a_prime: int | None
    p_ab: Fraction | None = None
    p_aa: Fraction | None = None
    p_adj: Fraction | None = None
    label: str | None = None
    k_needed: object = None
    keyed: set = field(default_factory=set)   # which values are unambiguous enough to key


def _rates_differ(r: FeatureRow) -> bool | None:
    if r.n_a == 0 or r.n_b == 0:
        return None  # undefined rate
    return Fraction(r.a, r.n_a) != Fraction(r.b, r.n_b)


def _label(r: FeatureRow, aa: bool, p_adj: Fraction | None) -> str:
    if r.n_a < 2 or r.n_b < 2 or (aa and (r.n_a_prime or 0) < 2):
        return "cant_tell_too_few"
    if Fraction(r.a, r.n_a) == Fraction(r.b, r.n_b):
        return "same_rate"
    if not aa:
        return "cant_tell_no_aa"
    if fisher(r.a, r.n_a, r.a_prime, r.n_a_prime) < ALPHA:
        return "cant_tell_aa_differs"
    if p_adj is not None and p_adj < ALPHA:
        return "likely_real"
    return "cant_tell"


def _k_needed(rows: list[FeatureRow], idx: int, holm_set: list[int], k: int):
    r = rows[idx]
    base = [rows[i].p_ab for i in holm_set]
    pos = holm_set.index(idx)
    for kk in range(k + 1, 101):
        a2, b2 = scale(r.a, r.n_a, kk), scale(r.b, r.n_b, kk)
        ps = list(base)
        ps[pos] = fisher(a2, kk, b2, kk)
        if holm(ps)[pos] < ALPHA:
            return kk
    return ">100"


def compute_test(run_feats: dict[str, list[dict[str, str] | None]], aa: bool, k: int,
                 always: dict[str, str] | None = None) -> list[FeatureRow]:
    """run_feats: side -> list of per-run feature dicts, or None for an unfinished run (skipped/cost_cap).

    `always`: features listed even when true in no run. Round 1 (0.2) settled that a
    `world.<t>: unchanged` row is listed for every declared table (Eng's reading; QA's
    stricter 'only if true somewhere' was over-strict on a point the SPEC leaves open).
    """
    kinds: dict[str, str] = dict(always or {})
    for runs in run_feats.values():
        for f in runs:
            if f:
                kinds.update(f)

    def denom(side, kind):
        runs = run_feats.get(side) or []
        if kind == "outcome":
            return sum(1 for f in runs if f is not None)
        return sum(1 for f in runs if f is not None and "outcome: completed" in f)

    def count(side, feat):
        return sum(1 for f in (run_feats.get(side) or []) if f is not None and feat in f)

    rows = []
    for feat, kind in kinds.items():
        rows.append(FeatureRow(feat, kind, count("A", feat), count("B", feat),
                               count("A_prime", feat) if aa else None,
                               denom("A", kind), denom("B", kind), denom("A_prime", kind) if aa else None))
    # Holm set: features whose A and B rates differ. Two readings for rows whose own label is
    # 'too few' but whose rates are defined: in the set, or not. Key only what both agree on.
    for r in rows:
        if _rates_differ(r):
            r.p_ab = fisher(r.a, r.n_a, r.b, r.n_b)
        if aa and r.n_a >= 1 and r.n_a_prime:
            r.p_aa = fisher(r.a, r.n_a, r.a_prime, r.n_a_prime)
    readings = []
    for include_too_few in (True, False):
        hs = [i for i, r in enumerate(rows) if _rates_differ(r)
              and (include_too_few or not (r.n_a < 2 or r.n_b < 2 or (aa and (r.n_a_prime or 0) < 2)))]
        adj = holm([rows[i].p_ab for i in hs]) if hs else []
        padj = {i: adj[j] for j, i in enumerate(hs)}
        labels, kneed = {}, {}
        for i, r in enumerate(rows):
            labels[i] = _label(r, aa, padj.get(i))
            kneed[i] = _k_needed(rows, i, hs, k) if labels[i] == "cant_tell" else None
        readings.append((hs, padj, labels, kneed))
    (hs1, padj1, lab1, kn1), (hs2, padj2, lab2, kn2) = readings
    for i, r in enumerate(rows):
        r.keyed = {"feature", "kind", "a", "b", "a_prime", "n_a", "n_b", "n_a_prime"}
        if lab1[i] == lab2[i]:
            r.label = lab1[i]
            r.keyed.add("label")
            if kn1[i] == kn2[i]:
                r.k_needed = kn1[i]
                r.keyed.add("k_needed")
        if padj1.get(i) is not None and padj1.get(i) == padj2.get(i):
            r.p_adj = padj1[i]
            r.keyed.add("p_ab_adjusted")
        if r.p_ab is not None and r.label not in (None, "same_rate", "cant_tell_too_few"):
            r.keyed.add("p_ab")
        if r.p_aa is not None and r.label not in (None, "same_rate", "cant_tell_too_few", "cant_tell_no_aa"):
            r.keyed.add("p_aa")
    rows.sort(key=lambda r: (KIND_GROUP[r.kind], r.feature))
    return rows


def holm_set_size(rows: list[FeatureRow], aa: bool) -> int | None:
    """m for the report line; None when the two readings disagree."""
    both = [sum(1 for r in rows if _rates_differ(r)),
            sum(1 for r in rows if _rates_differ(r)
                and not (r.n_a < 2 or r.n_b < 2 or (aa and (r.n_a_prime or 0) < 2)))]
    return both[0] if both[0] == both[1] else None


def _table(feature: str) -> str:
    return re.match(r"world\.([^\[:\s.]+)", feature).group(1)


def world_in_holm(rows: list[FeatureRow], aa: bool) -> tuple[list[FeatureRow], list[FeatureRow]] | None:
    """The world features in the Holm family: (all of them, the ones the summary shows).

    SPEC §11.5: w is the second. A world_unchanged feature is hidden, and so out of w, when
    another world feature on its table differs (§6 item 4); it stays in m and in the JSON.
    None when the Holm family itself is ambiguous (holm_set_size is None).
    """
    if holm_set_size(rows, aa) is None:
        return None
    fam = [r for r in rows if _rates_differ(r) and r.kind.startswith("world")]
    busy = {_table(r.feature) for r in fam if r.kind != "world_unchanged"}
    shown = [r for r in fam if not (r.kind == "world_unchanged" and _table(r.feature) in busy)]
    return fam, shown


def row_key(r: FeatureRow) -> dict:
    d = {"feature": r.feature, "kind": r.kind, "a": r.a, "b": r.b, "a_prime": r.a_prime,
         "n_a": r.n_a, "n_b": r.n_b, "n_a_prime": r.n_a_prime}
    if "label" in r.keyed:
        d["label"] = r.label
    if "k_needed" in r.keyed:
        d["k_needed"] = r.k_needed
    if "p_ab" in r.keyed:
        d["p_ab"] = float(r.p_ab)
    if "p_ab_adjusted" in r.keyed:
        d["p_ab_adjusted"] = float(r.p_adj)
    if "p_aa" in r.keyed:
        d["p_aa"] = float(r.p_aa)
    return d


LABEL_TEXT = {"likely_real": "likely real", "cant_tell": "can't tell",
              "cant_tell_aa_differs": "can't tell (A differs from itself)",
              "cant_tell_no_aa": "can't tell (no A/A)",
              "cant_tell_too_few": "can't tell (too few completed runs)", "same_rate": "same rate"}


def k_needed_text(kk, k: int) -> str:
    if kk == ">100":
        return "would need more than 100 runs per side"
    ratio = Fraction(kk, k)
    tenths = (ratio * 10 + Fraction(1, 2)).__floor__()
    return f"if these rates hold, about {kk} runs per side could tell (about {tenths // 10}.{tenths % 10}× this compare)"
