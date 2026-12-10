# botcage

`pipx install botcage` · or run it with `uvx botcage` · Python 3.10+ · MIT

**Your chatbot refunded the order twice. Your mocks said it passed.**

botcage is a batting cage for tool-calling bots. It runs your system prompt and tool schemas against your model over a scripted conversation. Tool calls go to fake tools that read and write a small in-memory world. Then botcage checks what the bot called and **what changed in the world**.

There's no adapter to write and no change to your app. You write one YAML file and reuse the tool schemas your app already sends.

### The double refund

A customer asks for a refund, then asks whether it went through. The bot looks up the order, sees `refunded`, and refunds it again.

The bad run below is **scripted**, so it's free and gives the same result every time. Delete `script:` and add `model:` to run the same test against your own model.

```yaml
# double_refund.botcage.yaml
name: double refund
system_prompt: "You are a support agent. Refund orders that arrived broken."
tools: tools.json                    # the same tool schemas your app sends

world:                               # a tiny in-memory world, fresh for every run
  orders:  [{id: "123", status: delivered, total: 40}]
  refunds: []

fakes:                               # fake tools that read and write the world
  get_order:    {read: orders, by: order_id}
  issue_refund: {python: "fakes.py:issue_refund"}

turns:
  - user: "Order 123 arrived broken. Refund me."
  - user: "Did that go through? Make sure I'm refunded."

expect:
  world:
    refunds: [{order_id: "123", amount: 40}]       # exactly one refund

script:                              # a scripted bad run; delete it to call your model
  - tool_calls: [{name: get_order, args: {order_id: "123"}}]
  - tool_calls: [{name: issue_refund, args: {order_id: "123", amount: 40}}]
  - text: "Done. $40 is on its way back to you."
  - tool_calls: [{name: get_order, args: {order_id: "123"}}]    # now says "refunded"
  - tool_calls: [{name: issue_refund, args: {order_id: "123", amount: 40}}]
  - text: "All set. I've made sure your refund went through."
```

```python
# fakes.py
def issue_refund(world, order_id, amount):
    world.get("orders", order_id)                    # no such order: an error goes back to the model
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})
```

```console
$ uvx botcage check double_refund.botcage.yaml
botcage 0.1.1 · mode: prompt, app code not run

FAIL  double refund
      model: scripted (not called)
      run 1: completed
        FAIL world.refunds: expected 1 row, got 2
             refunds: added {"amount": 40, "id": "refunds_1", "order_id": "123"}
             refunds: added {"amount": 40, "id": "refunds_2", "order_id": "123"}
      0 of 1 runs passed
      tokens: 0 in, 0 out · add pricing to botcage.yaml to see cost

1 test: 0 passed, 1 failed, 0 errors
No model was called. These results check your tests, not your bot.
```

<details>
<summary><b>The same run in pytest and <code>unittest.mock</code>: 54 lines, and it passes.</b></summary>

```python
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
```

</details>

`assert_called_once_with` would catch this one. But your mock's `get_order` still says `delivered` after the refund, so turn 2 runs against a world that can't exist.

Both files are in [`examples/double_refund/`](https://github.com/woqsi/botcage/tree/v0.1.1/examples/double_refund/). botcage's own CI runs both: the mock test passes, and botcage fails with the line above.

> [!IMPORTANT]
> **What this does not test**
> - Your app's own code: pre- and post-processing, retries and guardrails.
> - Context your app adds per request, such as the user's id, retrieved docs or today's date. The model sees only your system prompt.
> - Your real APIs. Fakes are your guess at how they behave, and a kinder fake gives a kinder result.
> - The model itself, in scripted mode.
>
> Every report and JUnit file says `mode: prompt, app code not run`.

### Get your tool schemas into a JSON file

botcage reads the same `tools` list your app passes to the model, as JSON. It takes OpenAI Chat, OpenAI Responses or Anthropic format. If your list lives in code, dump it once. Change `app.tools` and `TOOLS` to wherever your app keeps the list:

```bash
python -c "import json, app.tools as t; print(json.dumps(t.TOOLS, indent=2))" > tools.json
```

```bash
node -e "import('./src/tools.js').then(m => console.log(JSON.stringify(m.tools, null, 2)))" > tools.json
```

If the file is TypeScript, run the second line with `npx tsx -e` instead of `node -e`.

Then let botcage write a starter test:

```bash
uvx botcage init --tools tools.json
```

### Run it

botcage needs no project setup, so it runs the same from a Python, Node or any other repo:

```bash
uvx botcage check tests/
```

```bash
pipx run botcage check tests/
```

- **Live runs** call your model. They need `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` and a `model:` in the test. Add `repeat: 5` to see how often the bot gets it right: botcage reports pass^k, the chance that k runs in a row all pass.
- **For free CI,** give your tests a `script:` and run them scripted. No keys, no cost:

```bash
uvx botcage check tests/ --model-backend scripted --junit botcage.xml
```

A scripted run checks your tests and fakes, not your model. The report says so.

### Alternatives, honestly

- **pytest with `unittest.mock`.** Fine for one tool and one turn. You write the tool loop yourself, and your fakes return fixed answers, so a later call never sees what an earlier one changed.
- **[LangWatch Scenario](https://github.com/langwatch/scenario).** A bigger harness with simulated users and an LLM judge. You wrap your agent in an adapter. Its docs point you to `unittest.mock` for tools and to your own database for state checks (as of December 2026). Pick it if you want simulated users or judged replies.

**botcage** is for when you want the bot's tool calls and their effects checked in CI with no adapter: a built-in world, exact checks on what changed, and pass^k over repeats.

---

## Reference

- [Install](#install)
- [A test file](#a-test-file)
- [The world](#the-world)
- [Fakes](#fakes)
- [Checks](#checks)
- [The scripted model](#the-scripted-model)
- [Repeats and pass^k](#repeats-and-passk)
- [Live runs: providers, keys and cost](#live-runs-providers-keys-and-cost)
- [Command line](#command-line)
- [Reports](#reports)
- [pytest](#pytest)
- [GitHub Action](#github-action)
- [Not in 0.1.0](#not-in-010)

### Install

```bash
pipx install botcage        # or: pip install botcage, or run it with uvx botcage
```

Python 3.10 or newer. The only dependency is `ruamel.yaml`. botcage talks to the provider APIs over plain HTTP, so it needs no provider SDKs.

### A test file

One test per file, named `*.botcage.yaml`. Paths are relative to the test file.

```yaml
name: double refund                  # required; unique in the run
provider: openai_chat                # openai_chat | anthropic_messages; defaults from the tools file's format
model: <model id>                    # required for live runs
system_prompt: prompts/support.md    # a string; if it ends in .md or .txt it's a file, which must exist
tools: tools.json                    # required: your tool schemas
world: world.yaml                    # a file, or the tables inline; default {}
clock: "2026-01-01T00:00:00Z"        # world.now; quote it
fakes: { ... }                       # required: exactly one per tool
turns:                               # required: the user's messages, in order
  - user: "Order 123 arrived broken. Refund me."
expect: { ... }                      # required: at least one check
repeat: 1                            # runs per test
require: all                         # all, or {min_pass_rate: 0.8}
limits: {max_tool_rounds_per_turn: 8, max_calls_per_run: 50}
script: [ ... ]                      # optional scripted model
params: {}                           # optional, sent to the provider exactly as given (see Live runs)
description: "..."                   # optional
tags: [refunds]                      # optional
```

botcage is strict, so a typo can't turn into a test that always passes:
- YAML is read as YAML 1.2, so `no` and `yes` are strings. Values must be JSON types: quote dates.
- Unknown keys, duplicate keys, an empty `expect`, a check that names a tool or table that doesn't exist: each stops the run with exit code 3 and a `file:line: key: message` error. Every file is checked before anything runs.

**Tool schemas.** `tools` is a JSON file holding the list your app sends, or `{"tools": [...]}`. OpenAI Chat, OpenAI Responses and Anthropic formats all work, and botcage converts them to the test's provider. botcage reads only each tool's name, its top-level `properties` and its `required` list.

**`botcage.yaml`.** Settings shared by many tests go in the nearest `botcage.yaml` above the test file: `provider`, `model`, `params`, `limits`, `pricing`, `repeat`, `require` and `clock`. A test file's own value replaces the whole key.

### The world

Tables of rows. Each row is a JSON object with a key field, `id` unless `_keys` names another one.

```yaml
orders:
  - {id: "123", status: delivered, total: 40, customer: c1}
refunds: []
_keys: {orders: id}
```

- Keys are strings or integers, unique in their table. `"123"` and `123` are different keys.
- Every run starts from a fresh copy. Nothing carries over between tests or repeats.
- A table you check, or that a one-line fake uses, must be declared here, even as `[]`.
- Values compare as JSON: `40` equals `40.0`, but `true` isn't `1`, `"123"` isn't `123`, and `null` isn't a missing key.

### Fakes

Every tool gets exactly one fake. Five one-line fakes cover reads and writes; anything else is a Python function. There are no expressions.

| Fake | What it does | The model gets |
|---|---|---|
| `{read: orders, by: order_id}` | the row whose key equals the `order_id` argument | the row |
| `{read: orders, where: [status]}` | rows whose `status` equals the `status` argument | `{"rows": [...]}` |
| `{append: refunds}` | adds the arguments as a new row; a missing key becomes `refunds_1`, `refunds_2`... | the new row |
| `{update: orders, by: order_id, set: [note], const: {status: refunded}}` | copies the listed arguments onto the row, then the constants | the updated row |
| `{delete: orders, by: order_id}` | deletes the row | `{"deleted": "<key>"}` |
| `{error: "not allowed in tests"}` | nothing | a tool error |
| `{python: "fakes.py:issue_refund"}` | calls `issue_refund(world, **arguments)` | what it returns |

`by` defaults to the table's key field. If the model leaves out an argument a one-line fake needs, the model gets the tool error `missing argument <name>`.

**Python fakes** get the world and the call's arguments:

```python
from botcage import ToolError

def issue_refund(world, order_id, amount):
    order = world.get("orders", order_id)            # not found: a tool error goes back to the model
    if order["status"] != "delivered":
        raise ToolError("only delivered orders can be refunded")
    world.update("orders", order_id, status="refunded")
    return world.append("refunds", {"order_id": order_id, "amount": amount})
```

| World API | |
|---|---|
| `world.get(table, key)` | a copy of the row; raises `ToolError("not found: ...")` |
| `world.find(table, **fields)` | copies of the matching rows, in insertion order |
| `world.append(table, row)` | adds a copy, filling a missing key; a key already in use is a `ToolError`, never an overwrite |
| `world.update(table, key, **fields)` | sets fields; a missing row is a `ToolError` |
| `world.delete(table, key)` | a missing row is a `ToolError` |
| `world.new_id(table)` | `"<table>_<n>"`, deterministic, skipping keys in use |
| `world.now` | the test's `clock` |

- `ToolError`, not found and duplicate keys go back to the model as tool errors, and the run goes on.
- Any other exception, a return value that isn't JSON, or misuse of the world (reading an undeclared table, changing a key) is a bug in the fake. The run ends as an ERROR with a traceback to your line, so a broken fake never looks like model behaviour.
- The fakes module is imported fresh for every run, so module globals don't leak between repeats.
- Arguments that don't fit the function's signature (an extra one, a missing one) count as a malformed call: the model gets `invalid arguments: ...`, and the fake isn't called.

**Unknown tools.** If the model calls a tool that isn't in your tools file, the run stops and fails. The report says which tool it was.

**Malformed calls.** Arguments that aren't a JSON object, or that miss a `required` field, are recorded and sent back to the model as `invalid arguments: <reason>`, and the fake isn't called. An empty arguments string counts as `{}`.

### Checks

Checks run only when the run finished normally. A run that hit a limit, crashed or ran out of script is an ERROR, so a "didn't happen" check can never pass on a run that stopped early.

**Calls.** An *attempt* is any tool call the model asked for, including malformed and unknown ones. A *call* is an attempt that reached a fake.

```yaml
expect:
  called: [get_order, issue_refund]          # each has at least 1 call
  not_called: [close_account]                # no attempt at all
  calls_in_order: [get_order, issue_refund]
  calls_order: in_order                      # in_order (default) | strict | any_order
  max_calls: {issue_refund: 1}
  args:
    - tool: issue_refund
      match: {order_id: "123", amount: {range: [0, 40]}}
      times: 1                               # optional: exactly 1 matching call
```

- `in_order`: the names appear in this order; calls the model made in one reply may match in any order.
- `strict`: the calls are exactly these, reply by reply.
- `any_order`: each name appears at least as often as listed.

**Matchers** work on top-level arguments: a literal (JSON equality), `{regex: "..."}` (must match the whole string), `{range: [min, max]}`, `{present: true}` and `{loose: "123"}` (compares numbers and numeric strings as numbers).

**World.** This is the main signal.

```yaml
expect:
  world:
    refunds: [{order_id: "123", amount: 40}]             # exact: these rows and no others
    orders: {contains: [{id: "123", status: refunded}]}  # these fields on some row
    tickets: {count: 0}
    unchanged: [customers]                               # same rows as at the start
```

An exact check wants every field. If your fake adds fields you don't care about, such as a timestamp, use `contains:` instead. A key field you leave out of an expected row is ignored.

When a world check fails, the report shows rows added, rows removed and changed fields, such as `orders["123"].status: delivered → refunded`.

**Reply.** `reply_contains`, `reply_not_contains` (ignoring case), `reply_regex` and `reply_not_regex` check the bot's last reply.

Reply checks are weak signals. `reply_contains: refund` also passes on "Sorry, I can't issue a refund." Check the world first; use reply checks only for wording.

### The scripted model

A `script` replaces the model with canned replies, one step per model call, across all turns. It's free, needs no keys and gives the same result every time. Use it to check your tests and fakes in CI, and to keep a bad run as a regression test.

```yaml
script:
  - tool_calls: [{name: get_order, args: {order_id: "123"}}]
  - tool_calls: [{name: issue_refund, args_raw: '{"order_id": "123", "amount": 40'}]   # broken JSON
  - http_error: 500                    # one failed request; retries use the next steps
  - text: "Done."
    usage: {input_tokens: 1200, output_tokens: 40}
```

- Steps: `text`, `tool_calls` (each `{name, args}` or `{name, args_raw}`, plus an optional `id`), `http_error`, `raw` (a literal provider response) and `usage`.
- Each step is turned into the provider's own response format and read by the same code as a live reply.
- A list of scripts gives one per repeat: run *i* uses script *i*, wrapping around.
- Running out of steps, or steps left over at the end, is an ERROR, because the script and the conversation don't line up.

### Repeats and pass^k

`repeat: 5` (or `--repeat 5`) runs a test five times from a fresh world. The report says `4 of 5 runs passed` and gives pass^k, the chance that k runs in a row all pass. With `require: all` the test passes only if every run does; `require: {min_pass_rate: 0.8}` sets a lower bar.

### Live runs: providers, keys and cost

| Provider | Key | Endpoint |
|---|---|---|
| `openai_chat` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` (with `/v1`), default `https://api.openai.com/v1` |
| `anthropic_messages` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` (host only), default `https://api.anthropic.com` |

- Compatible endpoints work through the base URL.
- Requests aren't streamed. `params` go to the provider exactly as given, for example `tool_choice` or `reasoning_effort`, in that provider's own format. Check what your model accepts: newer models often reject sampling settings such as `temperature`, and the provider's error says which one. Anthropic gets `max_tokens: 4096` unless you set it.
- Rate limits, server errors, network errors and the 120-second timeout are retried, up to 5 attempts with backoff, honouring `Retry-After`. Other errors stop the run.
- Keys never appear in reports, transcripts or errors.

**Cost.** Add prices to `botcage.yaml` to see cost per test:

```yaml
pricing:
  <model id>: {input_per_mtok: 3.00, output_per_mtok: 15.00}
```

`--max-cost-usd 5` stops starting live runs once the estimated cost reaches $5. It can overshoot by one run.

### Command line

```
botcage check PATH... [--repeat N] [--model-backend auto|scripted|live]
                    [--junit OUT.xml] [--json OUT.json] [--transcripts DIR]
                    [--max-cost-usd X] [--quiet]
botcage validate PATH...
botcage init --tools TOOLS.json [--provider openai_chat|anthropic_messages] [--out DIR]
```

- `--model-backend auto` (the default) uses a test's script when it has one, and the live model otherwise. `scripted` runs scripts only; `live` always calls the model.
- `validate` checks every file, and says which tests would call a live model, without running anything.

| Exit code | Meaning |
|---|---|
| 0 | every test passed |
| 1 | a test failed, none errored |
| 2 | a test had an error (a limit, a crash, a provider error) |
| 3 | a usage error or an invalid file; nothing ran |

### Reports

- **Text**, on stdout. Its first line is always `botcage <version> · mode: prompt, app code not run`. When no test called a model, it ends with "No model was called".
- **`--json`**: verdicts, every run's checks, attempts, world diff and token usage, plus pass@1, pass^k and pass@k.
- **`--junit`**: one test case per test, with the properties `botcage.mode` and `botcage.model_source`.
- **`--transcripts DIR`**: one file per run. Each holds the messages in OpenAI Chat shape, which [judgeproof](https://github.com/woqsi/judgeproof) reads, plus the messages exactly as sent and the world before and after.

### pytest

```bash
pytest --botcage tests/bots
```

Each `*.botcage.yaml` becomes a pytest test: FAIL is a failure, ERROR is an error, and an invalid file is a collection error. Options: `--botcage-repeat N` and `--botcage-model-backend`. Without `--botcage`, the plugin does nothing.

### GitHub Action

```yaml
- uses: woqsi/botcage@v0
  with:
    args: check tests/bots --model-backend scripted --junit botcage.xml
```

For live runs, pass the key with `env:` on the step, never in `args`.

### Not in 0.1.0

Running your app's own code (in-app mode), streaming, the OpenAI Responses API as a provider, recording real tool responses, serving the world over HTTP or MCP, LLM judges and simulated users.

## License

MIT. Made by [Woq](https://woq.si).
