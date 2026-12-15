# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""compare's outputs (0.2 SPEC §6): text, --quiet, --json, --markdown and --transcripts."""

from __future__ import annotations

import json
import os
import pathlib
from fractions import Fraction

from botcage import __version__
from botcage import compare_stats as st
from botcage.compare import UNFINISHED, Compare, FeatureRow, TestCompare, money, side_usage
from botcage.config import slug
from botcage.engine import TestResult, run_cost
from botcage.report import NO_MODEL_LINE, transcript

ENDING = ('These differences come from your fakes and tests, not your real systems. '
          '"Same rate" doesn\'t prove nothing changed.')
HEADER = f"botcage {__version__} · compare · mode: prompt, app code not run"
ROW_CONTENT_CAP = 5


def _rel(p: pathlib.Path) -> str:
    try:
        return os.path.relpath(p)
    except ValueError:
        return str(p)


STRICT_NOTE = ("note: OpenAI Responses applies strict tool schemas when it can; malformed-argument differences between "
               "Chat and Responses sides may come from that.")


def header_notes(cmp: Compare) -> list[str]:
    """0.3 SPEC §4: the strict note, when exactly one side runs on openai_responses (PRODUCT.md §5 note 4)."""
    for tc in cmp.tests:
        if (tc.tests["A"].provider == "openai_responses") != (tc.tests["B"].provider == "openai_responses"):
            return [STRICT_NOTE]
    return []


def sides_line(cmp: Compare) -> str:
    return (f"A: {cmp.side_label('A', full=True)} · B: {cmp.side_label('B', full=True)} · K={cmp.k} · "
            f"A/A {'on' if cmp.aa else 'off'}")


def notices(cmp: Compare) -> list[str]:
    out: list[str] = []
    if cmp.partial:
        why = "cost cap reached" if cmp.cap_hit else "runs skipped"
        out.append(f"PARTIAL: {why} after {cmp.finished} of {cmp.planned} planned run{'s' if cmp.planned != 1 else ''}. "
                   "Labels use the runs that finished.")
    for s, error in cmp.skipped_sides.items():
        out.append(f"Side {s}: no run completed ({error}). Nothing was compared for this side.")
    for tc in cmp.tests:
        if not any(r.outcome == "completed" for s in cmp.side_keys for r in tc.runs[s]):
            counts_all: dict[str, int] = {}
            for s in cmp.side_keys:
                for r in tc.runs[s]:
                    counts_all[r.outcome] = counts_all.get(r.outcome, 0) + 1
            shown = ", ".join(f"{o} {n}" for o, n in counts_all.items())
            out.append(f"Warning: {tc.test.name}: no side has a completed run ({shown}). Nothing was compared for this test.")
            continue
        for s in cmp.side_keys:
            base = "A" if s == "A_prime" else s
            if base in cmp.skipped_sides:
                continue
            runs = tc.runs[s]
            done = sum(1 for r in runs if r.outcome == "completed")
            if done == 0:
                counts: dict[str, int] = {}
                for r in runs:
                    counts[r.outcome] = counts.get(r.outcome, 0) + 1
                shown = ", ".join(f"{o} {n}" for o, n in counts.items())
                out.append(f"Warning: {tc.test.name}: {cmp.side_label(s, full=True)} has no completed run ({shown}). "
                           "Nothing was compared for this test.")
            elif done == 1:
                out.append(f"Warning: {tc.test.name}: {cmp.side_label(s, full=True)} has 1 completed run, so every difference in "
                           "this test is can't tell (too few completed runs).")
    return out


def k_text(cmp: Compare, tc: TestCompare, row: FeatureRow) -> str:
    if row.label != st.CANT_TELL:
        return ""
    if row.k_needed == ">100":
        return "would need more than 100 runs per side"
    kk = int(row.k_needed)  # type: ignore[arg-type]
    text = f"if these rates hold, about {kk} runs per side could tell (about {kk / cmp.k:.1f}× this compare)"
    cost = _cost_per_run(cmp, tc)
    if cost is not None:
        text += f", about {money(cost * kk * len(cmp.side_keys))}"
    return text


def _cost_per_run(cmp: Compare, tc: TestCompare) -> float | None:
    """The average priced cost of one finished live run of this test, if any live side is priced."""
    total, n = 0.0, 0
    for s in cmp.side_keys:
        if tc.sources[s] != "live":
            continue
        t = tc.tests[s]
        for r in tc.runs[s]:
            if r.outcome in UNFINISHED:
                continue
            c = run_cost(t, r.usage)
            if c is not None:
                total += c
                n += 1
    return total / n if n else None


def _label(row: FeatureRow) -> str:
    return st.LABEL_TEXT[row.label]


def _differs(row: FeatureRow) -> bool:
    return row.label != st.SAME_RATE


def _table_of(row: FeatureRow) -> str | None:
    if not row.is_world:
        return None
    return row.feature.split(":", 1)[0].split("[", 1)[0][len("world."):]


def visible_world_rows(a) -> list[FeatureRow]:
    """World features that differ, leaving out `unchanged` when another feature on its table differs."""
    diff = [r for r in a.rows if r.is_world and _differs(r)]
    busy = {_table_of(r) for r in diff if r.kind != "world_unchanged"}
    return [r for r in diff if not (r.kind == "world_unchanged" and _table_of(r) in busy)]


class Group:
    """One display line: a single feature, or a table's `rows added` / `rows removed` counts."""

    def __init__(self, title: str, rates: str, rows: list[FeatureRow], sub: bool):
        self.title, self.rates, self.rows, self.sub = title, rates, rows, sub

    def differing(self) -> list[FeatureRow]:
        return [r for r in self.rows if _differs(r)]

    def labels(self) -> list[str]:
        return list(dict.fromkeys(r.label for r in self.differing()))

    def shared(self, cmp: Compare, tc: TestCompare) -> tuple[str, str] | None:
        """(label, k text) when every differing sub-row agrees, else None."""
        pairs = {(r.label, k_text(cmp, tc, r)) for r in self.differing()}
        return next(iter(pairs)) if len(pairs) == 1 else None


def _sub_name(row: FeatureRow) -> str:
    return row.feature.split(": ", 1)[1]


def _side_rates(cmp: Compare, row: FeatureRow, skip: frozenset = frozenset()) -> str:
    return " · ".join(f"{cmp.side_label(s)} {row.rate_text(s)}" for s in cmp.side_keys if s not in skip)


def skipped_in(cmp: Compare, tc: TestCompare) -> frozenset:
    """0.3 SPEC §7.2: the sides skipped entirely in this test (every run of theirs is `skipped`)."""
    return frozenset(s for s in cmp.side_keys if tc.runs.get(s) and all(r.outcome == "skipped" for r in tc.runs[s]))


def _rate(row: FeatureRow, s: str):
    n = row.n.get(s, 0)
    return Fraction(row.counts.get(s, 0), n) if n else None


def _outcome_rows(cmp: Compare, tc: TestCompare) -> tuple[list[FeatureRow], frozenset]:
    """Differing outcome rows for the text, leaving out any whose only difference is a skipped side (§7.2)."""
    skip = skipped_in(cmp, tc)
    rows = [r for r in tc.analysis.rows if r.kind == "outcome" and _differs(r)]
    if skip:
        rest = [s for s in cmp.side_keys if s not in skip]
        rows = [r for r in rows if len({_rate(r, s) for s in rest}) > 1]
    return rows, skip


def world_groups(cmp: Compare, a) -> list[Group]:
    rows = visible_world_rows(a)
    tables = list(dict.fromkeys(_table_of(r) for r in rows))
    groups: list[Group] = []
    for t in tables:
        mine = [r for r in rows if _table_of(r) == t]
        for sign, word in (("+", "added"), ("-", "removed")):
            counts = [r for r in a.rows if r.kind == "world_rows" and _table_of(r) == t and _sub_name(r).startswith(sign)]
            if not any(_differs(r) for r in counts):
                continue
            parts = []
            for s in cmp.side_keys:
                sub = [f"{sign}{_sub_name(r)[1:].split(' ')[0]} in {r.rate_text(s)}" for r in counts if r.counts.get(s, 0)]
                parts.append(f"{cmp.side_label(s)} " + (", ".join(sub) if sub else f"0/{a.completed[s]}"))
            groups.append(Group(f"world.{t} rows {word}", " · ".join(parts), counts, True))
        content = [r for r in mine if r.kind in ("world_row_added", "world_row_removed")]
        for r in content[:ROW_CONTENT_CAP]:
            groups.append(Group(r.feature, _side_rates(cmp, r), [r], False))
        if len(content) > ROW_CONTENT_CAP:
            groups.append(Group(f"and {len(content) - ROW_CONTENT_CAP} more", "", [], False))
        for r in mine:
            if r.kind not in ("world_rows", "world_row_added", "world_row_removed"):
                groups.append(Group(r.feature, _side_rates(cmp, r), [r], False))
    return groups


def _group_lines(cmp: Compare, tc: TestCompare, g: Group) -> list[str]:
    if not g.rows:
        return [g.title]
    shared = g.shared(cmp, tc)
    if shared is not None:
        lab, kt = shared
        return [f"{g.title}: {g.rates}  →  {st.LABEL_TEXT[lab]}" + (f" · {kt}" if kt else "")]
    lines = [f"{g.title}: {g.rates}"]
    for r in g.differing():
        kt = k_text(cmp, tc, r)
        lines.append(f"  {_sub_name(r) if g.sub else r.feature}: {_label(r)}" + (f" · {kt}" if kt else ""))
    return lines


def _plain_groups(cmp: Compare, rows: list[FeatureRow], skip: frozenset = frozenset()) -> list[Group]:
    return [Group(r.feature, _side_rates(cmp, r, skip), [r], False) for r in rows]


def _outcomes_line(cmp: Compare, tc: TestCompare) -> str:
    parts = []
    for s in cmp.side_keys:
        o = tc.analysis.outcomes[s]
        bits = [f"{o[k]} {k}" for k in ("completed", "unknown_tool", "turn_limit", "errored", "cost_cap", "skipped")
                if o[k] or k == "completed"]
        parts.append(f"{cmp.side_label(s)} " + ", ".join(bits))
    return "outcomes: " + " · ".join(parts)


def _check_lines(cmp: Compare, tc: TestCompare) -> list[str]:
    a = tc.analysis
    out = []
    by = {r.feature: r for r in a.rows if r.kind == "check"}
    for name in a.checks:
        r = by.get(f"check {name}: pass")
        if r is None:
            out.append(f"{name}: " + " · ".join(f"{cmp.side_label(s)} 0/{a.completed[s]}" for s in cmp.side_keys))
        elif _differs(r):
            out += _group_lines(cmp, tc, Group(name, _side_rates(cmp, r), [r], False))
        else:
            out.append(f"{name}: {_side_rates(cmp, r)}")
    return out


def _signature_text(sig: tuple[str, ...]) -> str:
    return "; ".join(sig) if sig else "no world change"


LABEL_WIDTH = 11


def summary_entries(cmp: Compare) -> tuple[list[tuple[str, str, str, str, list[str]]], int, int, int]:
    """(label, test, title, rates, k texts) per world line, likely real first; plus (can't tell count, m, w)."""
    real: list[tuple[str, str, str, str, list[str]]] = []
    cant: list[tuple[str, str, str, str, list[str]]] = []
    m = 0
    for tc in cmp.tests:
        m += tc.analysis.tested
        for g in world_groups(cmp, tc.analysis):
            if not g.rows:
                continue
            for lab in g.labels():
                subs = [r for r in g.differing() if r.label == lab]
                title = g.title
                if g.shared(cmp, tc) is None and g.sub:
                    title += " (" + ", ".join(_sub_name(r) for r in subs) + ")"
                kts = list(dict.fromkeys(k_text(cmp, tc, r) for r in subs if k_text(cmp, tc, r)))
                (real if lab == st.LIKELY_REAL else cant).append((lab, tc.test.name, title, g.rates, kts))
    # SPEC §11.1 and §11.5: w is the tested world features (a tested feature has an adjusted p) that the summary
    # shows, so an `unchanged` hidden by §6 item 4 is left out (it stays in m and the JSON). The summary's likely real
    # plus can't tell counts add up to w.
    tested_world = [r for tc in cmp.tests for r in visible_world_rows(tc.analysis) if r.p_adj is not None]
    n_cant = sum(1 for r in tested_world if r.label != st.LIKELY_REAL)
    return real + cant, n_cant, m, len(tested_world)


def cant_line(n: int) -> str:
    what = "1 world difference was" if n == 1 else f"{n} world differences were"
    return f"No world difference was likely real. {what} can't tell."


def summary_lines(cmp: Compare) -> list[str]:
    entries, n_cant, m, w = summary_entries(cmp)
    pad = " " * (2 + LABEL_WIDTH + 2)
    out = ["Summary"]
    if any(e[0] == st.LIKELY_REAL for e in entries):
        for lab, test, title, rates, kts in entries:
            out.append(f"  {st.LABEL_TEXT[lab].ljust(LABEL_WIDTH)}  {test} · {title}")
            out.append(f"{pad}{rates}")
            out += [f"{pad}{kt}" for kt in kts]
    else:
        out.append(f"  {cant_line(n_cant)}")
    out.append("")
    out.append(_tested_line(cmp, m, w))
    return out


def _tested_line(cmp: Compare, m: int, w: int) -> str:
    t = len(cmp.tests)
    what = "1 difference was" if m == 1 else f"{m} differences were"
    return (f'{what} tested across {t} test{"s" if t != 1 else ""} ({w} in the world); "likely real" is corrected '
            "within each test, not across tests.")


def _tokens_line(cmp: Compare, usage: dict, priced_hint: bool) -> str:
    parts = []
    for s in cmp.side_keys:
        u = usage[s]
        part = f"{cmp.side_label(s)} {u['input_tokens']} in, {u['output_tokens']} out"
        if "reasoning_tokens" in u:  # openai_responses sides only (0.3 SPEC §3)
            part += f" ({u['reasoning_tokens']} reasoning)"
        if u["cost_usd"] is not None:
            part += f" · {money(u['cost_usd'])}"
        parts.append(part)
    line = "tokens  " + " · ".join(parts)
    if priced_hint and all(usage[s]["cost_usd"] is None for s in cmp.side_keys):
        line += " · add pricing to botcage.yaml to see cost"
    return line


def _call_rows(a) -> list[FeatureRow]:
    return [r for r in a.rows if r.kind in ("called", "call_count", "malformed", "order") and _differs(r)]


def free_text_notes(cmp: Compare) -> list[str]:
    """0.4 SPEC §2.2, §6.2: a listed field in no added or changed row; once per world file and field."""
    listed: dict[tuple[str, str], bool] = {}  # (world, table.field) -> seen in some test
    for tc in cmp.tests:
        a = tc.analysis
        for table, fields in tc.test.free_text.items():
            for f in fields:
                k = (tc.test.world_id, f"{table}.{f}")
                listed[k] = listed.get(k, False) or f"{table}.{f}" not in a.unseen_free_text
    names = sorted(dict.fromkeys(name for (_, name), seen in listed.items() if not seen))
    return [f"note: _free_text field {name} never appeared in an added or changed row, so it collapses nothing, and "
            f"{name.split('.', 1)[0]}'s other fields are compared exactly." for name in names]


def free_text_line(a) -> str | None:
    """0.4 SPEC §2.4: once per test with free-text fields."""
    # explicit fields that collapsed nothing at all are left out: the note covers them (0.4 SPEC §6.1, §6.2)
    parts = [f"{table}.{f} ({'auto' if how == 'auto' else '_free_text'})"
             for table in a.free_text for f, how in a.free_text[table].items()
             if f"{table}.{f}" not in a.unseen_free_text]
    if not parts:
        return None
    return ("free text (not compared word for word): " + ", ".join(parts) + ". To compare a field exactly, list its "
            "table in _free_text without that field.")


def text_report(cmp: Compare, quiet: bool = False) -> str:
    out = [HEADER, sides_line(cmp)] + header_notes(cmp)
    nts = notices(cmp)
    if quiet:
        out += nts
        for tc in cmp.tests:
            a = tc.analysis
            x = y = 0
            for g in world_groups(cmp, a):
                for lab in g.labels():
                    if lab == st.LIKELY_REAL:
                        x += 1
                    else:
                        y += 1
            z = len(_call_rows(a))
            out.append(f"{tc.test.name}: {x} likely real, {y} can't tell (world); {z} call change{'s' if z != 1 else ''}")
        out += _ending(cmp)
        return "\n".join(out) + "\n"
    nts = nts + free_text_notes(cmp)  # not in --quiet (PRODUCT.md §2.1)
    if nts:
        out.append("")
        out += nts
    out.append("")
    out += summary_lines(cmp)
    for tc in cmp.tests:
        a = tc.analysis
        out.append("")
        out.append(f"{tc.test.name}   ({_rel(tc.test.file)})")
        ftl = free_text_line(a)
        if ftl:
            out.append(f"  {ftl}")
        out.append(f"  {_outcomes_line(cmp, tc)}")
        checks = _check_lines(cmp, tc)
        if checks:
            out.append("  checks:")
            out += [f"    {x}" for x in checks]
        if not a.compared:
            out.append("  not compared: a side has fewer than 2 completed runs; only outcomes are shown")
            outs = [x for g in _plain_groups(cmp, *_outcome_rows(cmp, tc)) for x in _group_lines(cmp, tc, g)]
            if outs:
                out.append("  outcome differences:")
                out += [f"    {x}" for x in outs]
            if len(cmp.tests) >= 2:
                out.append(f"  {_tokens_line(cmp, side_usage(cmp, [tc]), False)}")
            continue
        world: list[str] = []
        for g in world_groups(cmp, a):
            world += _group_lines(cmp, tc, g)
        out.append("  world differences:" if world else "  world differences: none")
        out += [f"    {x}" for x in world]
        out.append("")
        calls = [x for g in _plain_groups(cmp, _call_rows(a)) for x in _group_lines(cmp, tc, g)]
        out.append("  call changes:" if calls else "  call changes: none")
        out += [f"    {x}" for x in calls]
        outs = [x for g in _plain_groups(cmp, *_outcome_rows(cmp, tc)) for x in _group_lines(cmp, tc, g)]
        if outs:
            out.append("  outcome differences:")
            out += [f"    {x}" for x in outs]
        out.append("  world signatures:")
        for s in cmp.side_keys:
            sigs = a.signatures[s]
            if not sigs:
                out.append(f"    {cmp.side_label(s)}: no completed runs")
                continue
            for sig, count in sigs:
                out.append(f"    {cmp.side_label(s)}: {count} of {a.completed[s]}: {_signature_text(sig)}")
        if len(cmp.tests) >= 2:  # SPEC §11.3: one test's line would repeat the totals
            out.append(f"  {_tokens_line(cmp, side_usage(cmp, [tc]), False)}")
    out.append("")
    out.append(_tokens_line(cmp, side_usage(cmp), True))
    out.append("")
    out += _ending(cmp)
    return "\n".join(out) + "\n"


def _ending(cmp: Compare) -> list[str]:
    lines = [ENDING]
    if not any(r.model_called for tc in cmp.tests for s in cmp.side_keys for r in tc.runs[s]):
        lines.append(NO_MODEL_LINE)
    return lines


# ---- JSON -----------------------------------------------------------------------------------------


def _f(x) -> float | None:
    return None if x is None else float(x)


def _side_map(cmp: Compare, fn):
    return {s: (fn(s) if s in cmp.side_keys else None) for s in ("A", "B", "A_prime")}


def to_json(cmp: Compare) -> dict:
    tests = []
    for tc in cmp.tests:
        a = tc.analysis
        feats = []
        for r in a.rows:
            feats.append({
                "feature": r.feature, "kind": r.kind,
                "a": r.counts["A"], "b": r.counts["B"], "a_prime": r.counts.get("A_prime") if cmp.aa else None,
                "n_a": r.n["A"], "n_b": r.n["B"], "n_a_prime": r.n.get("A_prime") if cmp.aa else None,
                "p_ab": _f(r.p_ab), "p_ab_adjusted": _f(r.p_adj), "p_aa": _f(r.p_aa),
                "label": r.label, "k_needed": r.k_needed,
            })
        runs = []
        for s in cmp.side_keys:
            for run, f in zip(tc.runs[s], a.run_features[s]):
                runs.append({"side": s, "index": run.index, "outcome": run.outcome, "reason": run.reason,
                             "features": [d for _, d in f]})
        tests.append({
            "name": tc.test.name,
            "file": _rel(tc.test.file),
            "compared": a.compared,
            **({"free_text": a.free_text} if a.free_text else {}),
            "outcomes": _side_map(cmp, lambda s, a=a: dict(a.outcomes[s])),
            "completed": _side_map(cmp, lambda s, a=a: a.completed[s]),
            "features": feats,
            "signatures": _side_map(cmp, lambda s, a=a: [{"features": list(sig), "count": c} for sig, c in a.signatures[s]]),
            "runs": runs,
        })
    return {
        "schema": 1, "kind": "compare", "botcage_version": __version__, "axis": cmp.axis,
        "sides": {"A": cmp.sides["A"].value, "B": cmp.sides["B"].value}, "repeat": cmp.k, "aa": cmp.aa,
        "partial": cmp.partial, "partial_reason": cmp.partial_reason, "incomplete": cmp.incomplete,
        "planned_runs": cmp.planned, "finished_runs": cmp.finished, "skipped_runs": cmp.skipped_runs,
        "usage": side_usage(cmp),
        "tests": tests,
    }


def write_json(cmp: Compare, path: str) -> None:
    _write(path, json.dumps(to_json(cmp), indent=2, ensure_ascii=False) + "\n")


# ---- Markdown -------------------------------------------------------------------------------------


def md_cell(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")


def to_markdown(cmp: Compare) -> str:
    cols = [cmp.side_label(s) for s in cmp.side_keys]
    out = [f"## {md_cell(HEADER)}", "", md_cell(sides_line(cmp)), ""]
    for n in header_notes(cmp):
        out += [md_cell(n), ""]
    nts = notices(cmp) + free_text_notes(cmp)
    for n in nts:
        out.append(f"> {md_cell(n)}")
    if nts:
        out.append("")
    out.append("### Summary")
    out.append("")
    entries, n_cant, m, w = summary_entries(cmp)
    if any(e[0] == st.LIKELY_REAL for e in entries):
        out += ["| Label | Test | World difference | Rates | Runs needed |", "|---|---|---|---|---|"]
        for lab, test, title, rates, kts in entries:
            out.append(f"| {md_cell(st.LABEL_TEXT[lab])} | {md_cell(test)} | {md_cell(title)} | {md_cell(rates)} | "
                       f"{md_cell('; '.join(kts))} |")
    else:
        out.append(md_cell(summary_lines(cmp)[1].strip()))
    out += ["", md_cell(_tested_line(cmp, m, w))]
    head = "| Feature | " + " | ".join(md_cell(c) for c in cols) + " | Label | Runs needed |"
    sep = "|" + "---|" * (len(cols) + 3)
    for tc in cmp.tests:
        a = tc.analysis
        out += ["", f"### {md_cell(tc.test.name)}", "", f"`{md_cell(_rel(tc.test.file))}`", ""]
        ftl = free_text_line(a)
        if ftl:
            out += [md_cell(ftl), ""]
        out.append("| Outcome | " + " | ".join(md_cell(c) for c in cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        for o in ("completed", "unknown_tool", "turn_limit", "errored", "cost_cap", "skipped"):
            if o == "completed" or any(a.outcomes[s][o] for s in cmp.side_keys):
                out.append(f"| {o} | " + " | ".join(str(a.outcomes[s][o]) for s in cmp.side_keys) + " |")
        if not a.compared:
            out += ["", "Not compared: a side has fewer than 2 completed runs; only outcomes are shown."]
        sections = [] if not a.compared else [
            ("World differences", visible_world_rows(a)),
            ("Checks", [r for r in a.rows if r.kind == "check"]),
            ("Call changes", [r for r in a.rows if r.kind in ("called", "call_count", "malformed", "order") and _differs(r)]),
            ("Outcome differences", [r for r in a.rows if r.kind == "outcome" and _differs(r)]),
        ]
        if not a.compared:
            sections = [("Outcome differences", [r for r in a.rows if r.kind == "outcome" and _differs(r)])]
        for title, rows in sections:
            out += ["", f"**{title}**", ""]
            if not rows:
                out.append("none")
                continue
            out += [head, sep]
            skip = skipped_in(cmp, tc)
            for r in rows:
                kt = k_text(cmp, tc, r)
                out.append(f"| {md_cell(r.feature)} | " + " | ".join("skipped" if s in skip else r.rate_text(s)
                                                                    for s in cmp.side_keys)
                           + f" | {md_cell(_label(r))} | {md_cell(kt)} |")
        if a.compared:
            out += ["", "**World signatures**", "", "| Side | Runs | Signature |", "|---|---|---|"]
            for s in cmp.side_keys:
                for sig, count in a.signatures[s]:
                    out.append(f"| {md_cell(cmp.side_label(s))} | {count} of {a.completed[s]} | "
                               f"{md_cell(_signature_text(sig))} |")
        out += ["", "**Tokens**", ""] + _md_tokens(cmp, side_usage(cmp, [tc]))
    out += ["", "### Tokens and cost", ""] + _md_tokens(cmp, side_usage(cmp))
    if all(side_usage(cmp)[s]["cost_usd"] is None for s in cmp.side_keys):  # type: ignore[index]
        out += ["", "add pricing to botcage.yaml to see cost"]
    out.append("")
    for line in _ending(cmp):
        out.append(md_cell(line))
        out.append("")
    return "\n".join(out)


def _md_tokens(cmp: Compare, usage: dict) -> list[str]:
    """Per-side tokens, plus a cost column when any side is priced: the same numbers as the text."""
    priced = any(usage[s]["cost_usd"] is not None for s in cmp.side_keys)
    head = "| Side | Input tokens | Output tokens |" + (" Cost |" if priced else "")
    sep = "|---|---|---|" + ("---|" if priced else "")
    rows = [head, sep]
    for s in cmp.side_keys:
        u = usage[s]
        row = f"| {md_cell(cmp.side_label(s))} | {u['input_tokens']} | {u['output_tokens']} |"
        if priced:
            row += f" {money(u['cost_usd']) if u['cost_usd'] is not None else ''} |"
        rows.append(row)
    return rows


def write_markdown(cmp: Compare, path: str) -> None:
    _write(path, to_markdown(cmp))


# ---- transcripts ------------------------------------------------------------------------------------

_SIDE_FILE = {"A": "A", "B": "B", "A_prime": "Aprime"}


def write_transcripts(cmp: Compare, directory: str) -> None:
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for tc in cmp.tests:
        s_slug = slug(tc.test.name)
        for s in cmp.side_keys:
            t = tc.tests[s]
            for run in tc.runs[s]:
                one = TestResult(test=t, model_source=tc.sources[s], runs=[run], verdict="", cost_usd=None)
                (d / f"{s_slug}.{_SIDE_FILE[s]}.{run.index}.json").write_text(
                    json.dumps(transcript(one, 1), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write(path: str, text: str) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
