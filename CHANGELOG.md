# Changelog

## 0.1.0 (unreleased)

First release.

- Prompt mode: runs your system prompt and tool schemas against OpenAI Chat Completions or Anthropic Messages, over a scripted multi-turn conversation.
- A stand-in world of tables, fresh for every run, with five one-line fakes (read, append, update, delete, error) and Python fakes.
- Checks on calls (called, not called, order, counts, argument matchers), on the world (exact rows, contains, count, unchanged, with a row diff) and on the reply.
- A scripted model for free, repeatable runs, including HTTP errors and raw provider replies.
- Repeats with pass^k, a cost cap, and retries with backoff.
- Text, JSON and JUnit reports, and transcripts that judgeproof can read.
- Commands: `botcage check` runs the tests, `botcage validate` checks the files without running anything, and `botcage init` writes a starter test. Also a pytest plugin and a GitHub Action.
