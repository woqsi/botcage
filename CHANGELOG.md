# Changelog

## 0.3.0

- New provider, `openai_responses`: OpenAI's Responses API, for `check`, `validate`, `init` and `compare` (`--model openai_responses:<id>`). Reasoning models can run with reasoning on.
- Stateless: every request sends the whole conversation with `store: false`, and passes every output item back unchanged, including encrypted reasoning.
- A reply that isn't `completed` ends the run: `truncated` at `max_output_tokens`, otherwise `provider_error`. Its tool calls are recorded and never run.
- Reasoning tokens are shown in the tokens line and in `--json` usage, for `openai_responses` only. Cost is unchanged: they're already part of output tokens.
- `model_params` in `botcage.yaml`: params per model, keyed by `<id>` or `<provider>:<id>`, merged over the test's `params`.
- Reserved `params` are checked per provider, and the other API's reasoning key (`reasoning_effort` on Responses, `reasoning` on Chat) is exit 3.
- `init` writes `provider: openai_responses` for a Responses-format tools file; `validate` notes a Responses-format file that runs on `openai_chat`. The default provider is unchanged.
- The scripted model renders Responses bodies, with a `reasoning` step key for this provider.
- `compare`: the cap is shown as typed when rounding would change it (`$0.004`), and a side skipped entirely in a test is left out of that test's text rates and shows `skipped` in Markdown.
- `openai_chat` and `anthropic_messages` output is unchanged, apart from the version number, a provider error message that now lists `openai_responses`, and the two `compare` edge cases above.

## 0.2.0

- New command, `botcage compare`: runs the same tests on two models (`--model A --model B`) or two system prompts (`--prompt A.md --prompt B.md`), K times each, plus a second run of side A (the A/A). It reports what each side did differently to the fake world, the calls it made, its check results and its run outcomes.
- Each difference is labelled `likely real` or `can't tell`, from an exact Fisher test with Holm correction within each test, with an estimate of the runs per side that would tell.
- Model values can name a provider (`anthropic_messages:<id>`, `openai_chat:<id>`) or a scripted side (`scripted:<file>` or `scripted:<folder>`).
- A cost plan before running, a running estimate, and a required `--max-cost-usd` for live sides.
- Text, `--quiet`, `--json`, `--markdown` and `--transcripts` output. compare reports only and never exits 1.
- 0.1's commands and output are unchanged, apart from the version number and `compare` in `--help`.

## 0.1.1

Fixes from the first live run.

- A TLS certificate failure is no longer retried as a network error. It fails straight away, with how to fix it (`Install Certificates.command` on python.org's macOS Python, or `SSL_CERT_FILE`).
- The README's `params` example now works on current OpenAI and Claude models, and notes that `params` go to the provider as given.

## 0.1.0

First release.

- Prompt mode: runs your system prompt and tool schemas against OpenAI Chat Completions or Anthropic Messages, over a scripted multi-turn conversation.
- A stand-in world of tables, fresh for every run, with five one-line fakes (read, append, update, delete, error) and Python fakes.
- Checks on calls (called, not called, order, counts, argument matchers), on the world (exact rows, contains, count, unchanged, with a row diff) and on the reply.
- A scripted model for free, repeatable runs, including HTTP errors and raw provider replies.
- Repeats with pass^k, a cost cap, and retries with backoff.
- Text, JSON and JUnit reports, and transcripts that judgeproof can read.
- Commands: `botcage check` runs the tests, `botcage validate` checks the files without running anything, and `botcage init` writes a starter test. Also a pytest plugin and a GitHub Action.
