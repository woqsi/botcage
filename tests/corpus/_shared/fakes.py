"""Shared QA fakes (Python). Imported fresh per run (SPEC §7)."""
import os

from botcage import ToolError

COUNTER = 0


def issue_refund(world, order_id, amount):
    world.get("orders", order_id)  # missing row -> ToolError "not found"
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})


def log_event(world, **args):
    world.append("events", dict(args))
    return "ok"


def ping(world):
    return "pong"


def stamp(world, label):
    return world.append("events", {"label": label, "at": world.now})


def bump(world):
    global COUNTER
    COUNTER += 1
    world.append("events", {"n": COUNTER})
    return COUNTER


def touch(world):
    path = os.environ.get("QA_MARKER")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("ran\n")
    return "touched"


def refuse(world, **args):
    raise ToolError("refused by policy")
