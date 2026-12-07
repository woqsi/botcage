# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The stand-in world (SPEC §6): tables of JSON rows, and the World API for Python fakes."""

from __future__ import annotations

import copy
import json
from typing import Any

from botcage.errors import ToolError, WorldMisuse
from botcage.values import jeq, non_json_path

DEFAULT_KEY = "id"


def valid_key(v: Any) -> bool:
    return isinstance(v, (str, int)) and not isinstance(v, bool)


def show_key(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


class World:
    """One run's world. Every row handed out is a copy; the tables are never shared."""

    def __init__(self, tables: dict[str, list[dict]], keys: dict[str, str], now: str):
        self._tables: dict[str, list[dict]] = copy.deepcopy(tables)
        self._keys = dict(keys)
        self._declared = frozenset(tables.keys())
        self._counters: dict[str, int] = {}
        self._now = now

    # ---- read-only properties -------------------------------------------------------
    @property
    def now(self) -> str:
        """The test's clock, an ISO string. It never moves."""
        return self._now

    def key_field(self, table: str) -> str:
        return self._keys.get(table, DEFAULT_KEY)

    def snapshot(self) -> dict[str, list[dict]]:
        return copy.deepcopy(self._tables)

    # ---- internals -------------------------------------------------------------------
    def _declared_table(self, table: Any, op: str) -> list[dict]:
        if not isinstance(table, str):
            raise WorldMisuse(f"world.{op}: the table name must be a string, got {table!r}")
        if table not in self._declared:
            raise WorldMisuse(
                f"world.{op}({table!r}): table {table!r} isn't declared in the world; add `{table}: []` to it"
            )
        return self._tables[table]

    def _index(self, table: str, rows: list[dict], key: Any) -> int | None:
        kf = self.key_field(table)
        for i, r in enumerate(rows):
            if kf in r and jeq(r[kf], key):
                return i
        return None

    @staticmethod
    def _check_json(value: Any, what: str) -> None:
        bad = non_json_path(value)
        if bad is not None:
            raise WorldMisuse(f"{what}: {bad} is not a JSON value (a datetime, NaN, set or similar)")

    # ---- the World API -----------------------------------------------------------------
    def get(self, table: str, key: Any) -> dict:
        """A copy of the row with this key. Raises ToolError("not found: <table> <key>")."""
        rows = self._declared_table(table, "get")
        i = self._index(table, rows, key)
        if i is None:
            raise ToolError(f"not found: {table} {show_key(key)}")
        return copy.deepcopy(rows[i])

    def find(self, table: str, **eq: Any) -> list[dict]:
        """Copies of the rows where every given field equals the given value, in insertion order."""
        return self.find_where(table, eq)

    def find_where(self, table: str, eq: dict[str, Any]) -> list[dict]:
        rows = self._declared_table(table, "find")
        out = []
        for r in rows:
            if all(k in r and jeq(r[k], v) for k, v in eq.items()):
                out.append(copy.deepcopy(r))
        return out

    def new_id(self, table: str) -> str:
        """"<table>_<n>": n counts from 1 per table per run, skipping values already present."""
        if not isinstance(table, str):
            raise WorldMisuse(f"world.new_id: the table name must be a string, got {table!r}")
        rows = self._tables.get(table, [])
        n = self._counters.get(table, 0)
        while True:
            n += 1
            candidate = f"{table}_{n}"
            if self._index(table, rows, candidate) is None:
                self._counters[table] = n
                return candidate

    def append(self, table: str, row: dict) -> dict:
        """Add a copy of the row. Fills a missing key with new_id(table). Returns a copy."""
        if not isinstance(table, str):
            raise WorldMisuse(f"world.append: the table name must be a string, got {table!r}")
        if not isinstance(row, dict):
            raise WorldMisuse(f"world.append({table!r}, ...): the row must be a dict, got {type(row).__name__}")
        self._check_json(row, f"world.append({table!r}, ...)")
        row = copy.deepcopy(row)
        rows = self._tables.setdefault(table, [])
        kf = self.key_field(table)
        if kf not in row:
            row[kf] = self.new_id(table)
        else:
            key = row[kf]
            if not valid_key(key):
                raise ToolError(f"invalid key: {table} {show_key(key)} (a key must be a string or an integer)")
            if self._index(table, rows, key) is not None:
                raise ToolError(f"duplicate key: {table} {show_key(key)}")
        rows.append(row)
        return copy.deepcopy(row)

    def update(self, table: str, key: Any, **fields: Any) -> dict:
        """Set fields on the row with this key (adding absent ones). Returns a copy."""
        return self.update_fields(table, key, fields)

    def update_fields(self, table: str, key: Any, fields: dict[str, Any]) -> dict:
        if not isinstance(table, str):
            raise WorldMisuse(f"world.update: the table name must be a string, got {table!r}")
        self._check_json(fields, f"world.update({table!r}, ...)")
        rows = self._tables.get(table)
        i = self._index(table, rows, key) if rows is not None else None
        if i is None:
            raise ToolError(f"not found: {table} {show_key(key)}")
        kf = self.key_field(table)
        if kf in fields and not jeq(fields[kf], rows[i][kf]):
            raise WorldMisuse(f"world.update({table!r}, {show_key(key)}): an update can't change the key field {kf!r}")
        for k, v in fields.items():
            if k == kf:
                continue
            rows[i][k] = copy.deepcopy(v)
        return copy.deepcopy(rows[i])

    def delete(self, table: str, key: Any) -> Any:
        """Delete the row with this key. Raises ToolError if it's missing. Returns the stored key."""
        if not isinstance(table, str):
            raise WorldMisuse(f"world.delete: the table name must be a string, got {table!r}")
        rows = self._tables.get(table)
        i = self._index(table, rows, key) if rows is not None else None
        if i is None:
            raise ToolError(f"not found: {table} {show_key(key)}")
        stored = rows[i][self.key_field(table)]
        del rows[i]
        return stored

    def __repr__(self) -> str:
        return f"<World tables={sorted(self._tables)}>"
