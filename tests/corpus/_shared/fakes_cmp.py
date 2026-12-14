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
