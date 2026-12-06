"""QA fakes that crash, misuse the World API, or mutate the world oddly."""
import datetime

from botcage import ToolError


def raise_keyerror(world, mode):
    raise KeyError("qa-boom")


def raise_systemexit(world, mode):
    raise SystemExit(3)


def return_nan(world, mode):
    return {"x": float("nan")}


def return_set(world, mode):
    return {1, 2}


def append_datetime(world, mode):
    world.append("events", {"at": datetime.datetime(2026, 1, 1)})
    return "ok"


def append_nan(world, mode):
    world.append("events", {"x": float("nan")})
    return "ok"


def get_undeclared(world, mode):
    return world.get("nope", "1")


def find_undeclared(world, mode):
    return {"rows": world.find("nope", a=1)}


def update_key(world, mode):
    return world.update("orders", "123", id="999")


def raise_toolerror(world, mode):
    raise ToolError("cannot do that: " + mode)


def stub(world, mode):
    raise NotImplementedError("write a fake for boom")


def append_new_table(world, mode):
    world.append("audit", {"x": 1})
    return "ok"


def append_dup(world, mode):
    return world.append("tickets", {"id": "t1", "subject": mode})


def reorder(world, mode):
    row = world.get("orders", "123")
    world.delete("orders", "123")
    world.append("orders", row)
    return "ok"


def drop_field(world, mode):
    row = world.get("orders", "124")
    world.delete("orders", "124")
    del row["customer"]
    world.append("orders", row)
    return "ok"


def nested_zip(world, mode):
    row = world.get("orders", "123")
    shipping = dict(row["shipping"])
    shipping["zip"] = "10001"
    return world.update("orders", "123", shipping=shipping)


def items_reverse(world, mode):
    row = world.get("orders", "123")
    return world.update("orders", "123", items=list(reversed(row["items"])))


def mutate_copy(world, mode):
    row = world.get("orders", "123")
    row["status"] = "hacked"      # a copy: must not change the world
    rows = world.find("orders", customer="c1")
    rows[0]["status"] = "hacked"
    return "ok"


def get_int_key(world, mode):
    return world.get("orders", 123)


def append_key_given(world, mode):
    return world.append("tickets", {"id": "tickets_1", "subject": "seeded"})


def new_id_twice(world, mode):
    return {"a": world.new_id("tickets"), "b": world.new_id("tickets"), "c": world.new_id("refunds")}


def find_missing_field(world, mode):
    return {"rows": world.find("orders", flagged=None)}


def delete_missing(world, mode):
    world.delete("orders", "999")
    return "ok"
