def issue_refund(world, order_id, amount):
    world.get("orders", order_id)                    # no such order: an error goes back to the model
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})
