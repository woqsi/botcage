# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Running runs at the same time (0.4 SPEC §3): threads, a fixed start order, results into fixed slots.

Workers only execute runs. Every decision and every shared counter (spend, skips, estimates) is handled
here, in the calling thread, in the start order, so the outcome doesn't depend on which run finishes first.
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import sys
import time
from collections import deque
from typing import Any, Callable

RUN = "run"  # admit(): start this run now
WAIT = "wait"  # admit(): wait for a run in flight to finish, then ask again
DONE = "done"  # admit(): the slot was filled without running (skipped, cost cap)


def progress_seconds() -> float:
    """30 s (0.4 SPEC §3). BOTCAGE_PROGRESS_SECONDS overrides it, for botcage's own tests."""
    raw = os.environ.get("BOTCAGE_PROGRESS_SECONDS", "30")
    try:
        v = float(raw)
    except ValueError:
        return 30.0
    return v if v > 0 else 30.0


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def schedule(slots: list[Any], jobs: int, admit: Callable[[Any, list[Any]], str], start: Callable[[Any], Any],
             finish: Callable[[Any, Any], None], progress: Callable[[], str | None] | None = None,
             err=None) -> None:
    """Start `slots` in order, up to `jobs` at once.

    admit(slot, in_flight) -> RUN, WAIT or DONE. It's asked again for the same slot after a run finishes when it
    said WAIT, and must not say WAIT with nothing in flight. start(slot) runs in a worker and returns a result;
    finish(slot, result) is called here as each run ends, earliest slot first when several end together.
    Started runs always finish. Ctrl-C stops new starts, waits for the runs in flight, then re-raises.
    """
    err = err or sys.stderr
    pending = deque(slots)
    order = {id(s): i for i, s in enumerate(slots)}
    in_flight: dict[cf.Future, Any] = {}
    stopping = False
    every = progress_seconds()
    last = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="botcage-run") as ex:
        while pending or in_flight:
            while not stopping and pending and len(in_flight) < jobs:
                slot = pending[0]
                decision = admit(slot, list(in_flight.values()))
                if decision == WAIT:
                    if not in_flight:  # pragma: no cover - a bug in admit()
                        raise RuntimeError("admit() asked to wait with no run in flight")
                    break
                pending.popleft()
                if decision == RUN:
                    in_flight[ex.submit(start, slot)] = slot
            if not in_flight:
                if stopping:
                    break
                continue
            try:
                # wake at least twice a second, so Ctrl-C and the progress line are never held up
                timeout = min(0.5, max(0.0, last + every - time.monotonic()))
                done, _ = cf.wait(list(in_flight), timeout=timeout, return_when=cf.FIRST_COMPLETED)
            except KeyboardInterrupt:
                if stopping:
                    raise
                stopping = True
                print(f"Stopping: no new runs will start. Waiting for {_plural(len(in_flight), 'run', 'runs')} already "
                      "going (at most 2 minutes)…", file=err, flush=True)
                continue
            for f in sorted(done, key=lambda f: order[id(in_flight[f])]):
                slot = in_flight.pop(f)
                finish(slot, f.result())
            if progress and time.monotonic() - last >= every:
                last = time.monotonic()
                line = progress()
                if line:
                    print(line, file=err, flush=True)
    if stopping:
        raise KeyboardInterrupt


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def inflight_estimate(in_flight: list[Any], key_of: Callable[[Any], Any], costs: dict[Any, list[float]]) -> float:
    """0.4 SPEC §3: per live run in flight, the mean cost of finished live runs of the same test and side, else of
    all finished live runs, else 0."""
    every = [c for cs in costs.values() for c in cs]
    total = 0.0
    for slot in in_flight:
        same = costs.get(key_of(slot))
        total += mean(same) if same else mean(every)
    return total


RATE_LIMITED = "(last: HTTP 429)"


def rate_limit_note(reasons_details: list[tuple[str | None, str]]) -> str | None:
    """0.4 SPEC §3: runs that ended provider_error after their 429 retries."""
    k = sum(1 for reason, detail in reasons_details if reason == "provider_error" and RATE_LIMITED in (detail or ""))
    if not k:
        return None
    if k == 1:
        return "1 run hit the provider's rate limit and was dropped from the rates. Try a lower --jobs."
    return f"{k} runs hit the provider's rate limit and were dropped from the rates. Try a lower --jobs."
