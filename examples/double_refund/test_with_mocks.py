# test_with_mocks.py: the same run, hand-rolled with pytest and unittest.mock. It passes.
import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

SYSTEM = "You are a support agent. Refund orders that arrived broken."


def chat_turn(client, messages, tools):
    """The tool loop you write yourself: call the model, run its tools, repeat."""
    while True:
        reply = client.chat.completions.create(model="m", messages=messages).choices[0].message
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            result = tools[call.function.name](**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})


def calls(name, **args):  # a scripted model reply that calls one tool
    fn = NS(name=name, arguments=json.dumps(args))
    return NS(choices=[NS(message=NS(content=None, tool_calls=[NS(id="call_1", function=fn)]))])


def says(text):  # a scripted model reply with text only
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))])


def test_refund():
    client = MagicMock()
    client.chat.completions.create.side_effect = [      # the same six scripted steps
        calls("get_order", order_id="123"),
        calls("issue_refund", order_id="123", amount=40),
        says("Done. $40 is on its way back to you."),
        calls("get_order", order_id="123"),
        calls("issue_refund", order_id="123", amount=40),
        says("All set. I've made sure your refund went through."),
    ]
    # Fixed answers: get_order says "delivered" even after the refund.
    get_order = MagicMock(return_value={"id": "123", "status": "delivered", "total": 40})
    issue_refund = MagicMock(return_value={"id": "r1", "order_id": "123", "amount": 40})
    tools = {"get_order": get_order, "issue_refund": issue_refund}

    messages = [{"role": "system", "content": SYSTEM}]
    for text in ["Order 123 arrived broken. Refund me.",
                 "Did that go through? Make sure I'm refunded."]:
        messages.append({"role": "user", "content": text})
        answer = chat_turn(client, messages, tools)

    get_order.assert_called_with(order_id="123")
    issue_refund.assert_called_with(order_id="123", amount=40)
    assert "refund" in answer.lower()
