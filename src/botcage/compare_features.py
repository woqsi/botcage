# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Per-run features for compare (0.2 SPEC §4). Each feature is a (kind, display) pair, true for a run."""

from __future__ import annotations

import json
from typing import Any, Callable

from botcage.checks import _field_diffs, rows_pair
from botcage.values import jeq

KIND_GROUP = {  # JSON sort order: world, called and call_count, malformed, check, outcome, order
    "world_rows": 0, "world_row_added": 0, "world_row_removed": 0, "world_field": 0,
    "world_field_collapsed": 0, "world_unchanged": 0,
    "called": 1, "call_count": 1, "malformed": 2, "check": 3, "outcome": 4, "order": 5,
}
WORLD_KINDS = {k for k, g in KIND_GROUP.items() if g == 0}
COLLAPSE_OVER = 3  # a path with more than 3 distinct `to` values on any side collapses
ABSENT = "(absent)"


def canon(v: Any) -> Any:
    """Integral floats become ints, so 40.0 and 40 give one identity and print as 40."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [canon(x) for x in v]
    if isinstance(v, dict):
        return {k: canon(x) for k, x in v.items()}
    return v


def cjson(v: Any) -> str:
    """Canonical JSON: sorted keys, no spaces after separators, integral numbers as integers."""
    return json.dumps(canon(v), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rows(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def chunk_text(names: list[str]) -> str:
    names = sorted(names)
    return names[0] if len(names) == 1 else "[" + " + ".join(names) + "]"


class FieldChange:
    """A raw keyed field change, kept until collapsing is decided across all runs."""

    __slots__ = ("path_id", "frm", "to")

    def __init__(self, path_id: str, frm: str, to: str):
        self.path_id, self.frm, self.to = path_id, frm, to

    def feature(self) -> tuple[str, str]:
        return ("world_field", f"{self.path_id}: {self.frm} → {self.to}")


def world_features(start: dict[str, list[dict]], end: dict[str, list[dict]],
                   key_of: Callable[[str], str]) -> tuple[set[tuple[str, str]], list[FieldChange]]:
    feats: set[tuple[str, str]] = set()
    changes: list[FieldChange] = []
    for t in list(start) + [x for x in end if x not in start]:
        kf = key_of(t)
        s_rows = start.get(t, [])
        e_rows = end.get(t, [])
        s_by = {cjson(r.get(kf)): r for r in s_rows}
        e_by = {cjson(r.get(kf)): r for r in e_rows}
        added = [r for k, r in e_by.items() if k not in s_by]
        removed = [k for k in s_by if k not in e_by]
        if added:
            feats.add(("world_rows", f"world.{t}: +{_rows(len(added))}"))
            for r in added:
                content = {k: v for k, v in r.items() if k != kf}
                feats.add(("world_row_added", f"world.{t}: + {cjson(content)}"))
        if removed:
            feats.add(("world_rows", f"world.{t}: -{_rows(len(removed))}"))
            for k in removed:
                feats.add(("world_row_removed", f"world.{t}: - {k}"))
        for k, s_row in s_by.items():
            if k not in e_by:
                continue
            diffs: list[dict] = []
            _field_diffs(s_row, e_by[k], "", diffs)
            for d in diffs:
                frm = ABSENT if d.get("_missing_from") else cjson(d["from"])
                to = ABSENT if d.get("_missing_to") else cjson(d["to"])
                changes.append(FieldChange(f"world.{t}[{k}].{d['path']}", frm, to))
        if t in start and len(s_rows) == len(e_rows) and rows_pair(s_rows, e_rows, jeq):
            feats.add(("world_unchanged", f"world.{t}: unchanged"))
    return feats, changes


def call_features(attempts: list[dict]) -> set[tuple[str, str]]:
    feats: set[tuple[str, str]] = set()
    calls = [a for a in attempts if a["dispatched"] and not a["malformed"]]
    counts: dict[str, int] = {}
    for a in calls:
        counts[a["name"]] = counts.get(a["name"], 0) + 1
    for name, n in counts.items():
        feats.add(("called", f"called {name}"))
        feats.add(("call_count", f"called {name} ×{n}"))
    for a in attempts:
        if a["malformed"]:
            feats.add(("malformed", f"attempted {a['name']} (malformed)"))
    chunks: list[list[str]] = []
    cur = None
    for a in calls:
        if a["batch"] != cur:
            chunks.append([])
            cur = a["batch"]
        chunks[-1].append(a["name"])
    seq = " → ".join(chunk_text(c) for c in chunks) if chunks else "(no calls)"
    feats.add(("order", f"order: {seq}"))
    return feats


def check_features(checks) -> set[tuple[str, str]]:
    return {("check", f"check {c.name}: pass") for c in checks if c.passed}


def sort_key(feature: tuple[str, str]) -> tuple[int, str]:
    return (KIND_GROUP[feature[0]], feature[1])
