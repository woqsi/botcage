# botcage QA contract suite (SPEC v2)

QA owns everything here except Eng's unit tests. It was written from SPEC v2 alone (frozen 2026-12-06, plus the §8.2 count-line clarification of 2026-12-07), without reading Eng's code.

The gate: **0 FALSE_PASS and 0 FALSE_FAIL.** Every MISMATCH is also a contract miss and goes in the Phase 2 report.

## What's here

| Path | What it is |
|---|---|
| `corpus/<case>/` | 126 cases of normal behaviour, section by section. Each has a scripted test plus `key.json`. |
| `attack/<case>/` | 270 cases: SPEC §13 cases 1–18 (115 cases), plus 155 extra attacks from QA's review. The extras cover validation, YAML typing, world keys, tools files, fakes, crashes, scripts and precedence. |
| `qa_cases_build.py`, `qa_cases_corpus.py`, `qa_cases_attack.py` | The generator and the case definitions. **`corpus/` and `attack/` are generated.** Edit the definitions, then run `python tests/qa_cases_build.py`. |
| `test_contract_suite.py` | Runs every case against its key, through the `botcage` CLI. |
| `test_contract_live.py` | 32 tests of the live code path against a local stub HTTP server. Covers request shape, retries, redaction, truncation, missing keys, the cost cap, cache tokens, and tool-result formats. |
| `test_contract_outputs.py` | 21 tests: transcripts, call ids, JSON details, the stdout/stderr split, "never sleeps", and the pytest plugin. |
| `test_contract_selfcheck.py` | Checks the suite itself and needs no botcage (see below). |
| `qa_gate.py` | Counts FALSE_PASS, FALSE_FAIL and MISMATCH over all cases. |
| `qa_contract_lib.py`, `qa_live_helpers.py`, `qa_mutant_cli.py` | The runner, comparison, stub server, and the fake CLIs used by the self-check. |

That makes **449 contract tests**: 396 keyed cases plus 53 structural tests.

## Running it (Phase 2)

Install the build under test into a venv, then point `BOTCAGE_CMD` at its CLI. If the variable is unset, the suite uses the `botcage` script next to the running Python, then `botcage` on PATH. **A missing CLI is an error, never a skip.**

```bash
BOTCAGE_CMD=/path/to/venv/bin/botcage BOTCAGE_PYTHON=/path/to/venv/bin/python \
  /path/to/venv/bin/python -m pytest tests/test_contract_suite.py tests/test_contract_live.py tests/test_contract_outputs.py -q
BOTCAGE_CMD=/path/to/venv/bin/botcage python tests/qa_gate.py -j 8
```

Safety on every run:
- API keys are stripped from the environment.
- Base URLs point at a closed local port, or at the stub server.
- `BOTCAGE_BACKOFF_SCALE=0`.

**No real model can be called.**

## Self-check (no botcage needed)

`pytest tests/test_contract_selfcheck.py` proves the keys are consistent before they're used against Eng's build:
- **Valid files:** every test file meant to load is strict YAML 1.2, uses JSON types only, has one fake per tool, and names only declared tables and known tools.
- **Check names:** every key's check names are exactly the names §10 derives from `expect`.
- **Arithmetic:** verdicts, `pass_hat_k`, `pass_at_k`, `min_pass_rate` (using `Fraction`) and exit-code precedence are recomputed and must agree with each key.
- **Exit-3 cases:** each one points at real files, so it fails only for its intended reason.
- **No vacuous keys:** a key-blind **always-green** fake CLI is caught as FALSE_PASS by every non-PASS key. A **reject-everything** fake is caught as FALSE_FAIL by every PASS key. The live and output tests all fail against the green fake.
- **No hand edits:** the generated files match the generator.
- **Coverage:** every §13 case (1–18, except 12) has at least one attack case.

## Command rename (SPEC §16, 2026-12-07)

**`botcage check` runs the tests**, and **`botcage validate` validates files**. `run` is gone, with no alias. Every invocation in this suite uses the new names.

These keys are specific to the rename:
- **`run` is removed:** `r01`–`r03` expect exit 3, with nothing run (a marker fake never fires) and no JSON written.
- **`validate`'s wording:** `c104` expects the word `valid`, the live-model note, and the closing line `Nothing was run. This only checks that your test files are valid.`
- **`validate` never looks like a run:**
  - `c107b`: on files whose tests would FAIL or ERROR, `validate` exits 0, runs no fake, and prints no report wording.
  - `c107c`: the same file is `validate` exit 0, then `check` exit 1.

## Rulings after attack round 1 (SPEC §15, 2026-12-07)

These are now contract, and the keys follow them:
- **§15.1:** `not found:` shows the key as JSON. A string key reads `not found: orders "999"`; an integer key reads `not found: orders 999` (`test_live_not_found_and_malformed_error_text`).
- **§15.2:** an old matcher name (`{any: ...}`) is exit 3, pointing to `present: true` (`x15b`, `x15c`).
- **§15.3:** an unknown fake operation is exit 3. The error names the path and the key (`f11`).
- **§15.4:** a left-in init stub is `fake_crashed`, with a traceback line in the fakes file (`k10`).
- **§15.5:** these strictest readings are now recorded:
  - a form plus `unchanged` on one table is exit 3 (`c32`, `c32b`, `c32c`, with `c32d` as the valid control);
  - reserved `params` keys are exit 3 (`x38_*`);
  - `--quiet` prints the header plus one line per test (`c106`, `c106b`);
  - the count line is printed for the `count` form (`c28`);
  - a test with no script under `--model-backend scripted` reports `no_script` (`c88`).

## Strictest readings still open (flagged in keys)

Where SPEC v2 was silent, QA keyed the strictest reading. Each key carries its flag in `key.json` → `flags`. Item 1 is the one to settle first.

1. **`c32_unchanged_and_form`.** A table that appears both in a form (`orders: {count: 3}`) and in `unchanged` is keyed **exit 3**, because §8.2 lists `unchanged` as a form and says one form per table.
2. **Load-time validation (exit 3) even for scripted runs:**
   - reserved `params` keys (`x38_*`);
   - an args item without `match` (`x24`);
   - `called` given as a string (`x25`);
   - a turn whose user text isn't a string (`x49`);
   - a script call with both `args` and `args_raw` (`s03`);
   - `http_error` given as a string (`s07`);
   - a Python fake without `:fn` (`f15`);
   - `range` or `loose` with a bool (`x14b`, `x16b`);
   - a matcher inside a world row (`x23`).
3. **`--quiet`** prints exactly two non-empty lines for one test. That means no closing "No model was called" line (`c106`).
4. **The count line** (`world.<t>: expected <n> <row|rows>, got <m>`) is keyed for the `count` form too (`c28`). The diff path is keyed exactly as §8.2's example: `orders["123"].status: delivered → refunded` (`c29`).
5. **`botcage.model_source` in JUnit** is keyed as `scripted` / `live`, the same as the JSON values (`c01`, `c120`).
6. **The no-pricing hint** shows for scripted runs too (`c116`).
7. **No-script runs.** `--model-backend scripted` on a test with no script reports `repeat` runs, each errored with reason `no_script` (`c88`).
8. **HTTP 408** is "any other 4xx", so it isn't retried (`c83b`).
9. **`world.get(orders, None)`** (a required field present as null) is a not-found ToolError (`a11l`).
10. **Tool names are case-sensitive** (`a10d`).
11. **Zero tests is exit 3** for `validate` too (`a18d`).
12. **Malformed calls in strict mode.** A malformed call inside a batch isn't part of the batch for strict mode, so the key is PASS (`a06h`).

## 0.2 `compare` (SPEC v2, frozen 2026-12-07, woqsi/ops#61)

Written from the 0.2 SPEC v2 alone, without Eng's 0.2 code. **The 0.1 suite above is the regression floor (attack 22). It's unchanged, and it still passes on `main`.**

| Path | What it is |
|---|---|
| `qa_compare_oracle.py` | QA's independent oracle for §3–§5. Given what each run does, it renders the §4 features, then computes the integer-weight two-sided Fisher p, Holm within the test, the label precedence and the k needed (floor(x+½), K+1…100). |
| `qa_cases_compare.py` | The compare cases. Each states every run's behaviour on A, B and A′; the oracle writes the key. 13 corpus cases (`corpus/m*`) and 32 attacks (`attack/ma*`, `attack/mv*`). |
| `test_contract_compare_live.py` | 7 stub-server tests: attack 7 (cost cap, PARTIAL, exit 2), attack 10 (20 tests, seeded stochastic sides, zero `likely_real`), attack 19 (a side skipped after a 400), attack 20, the `--prompt` axis with the interleaved run order, and a cross-provider compare. |
| `test_contract_selfcheck_compare.py` | Checks the oracle, the behaviours and the stub (see below). Needs no 0.2 build. |

**Compare total:** 52 contract tests (45 keyed cases plus 7 stub tests). **Whole suite:** 501 contract tests: the 449 from 0.1 plus 52 for compare.

**How the compare keys are trusted:**
- **The oracle:** it matches SPEC §5's worked examples (4/5 against 0/5 is 10/210; 4/6 against 0/6 ≈ 0.0606; 1/5 against 0/5 is 1). It also matches an independent float Fisher on every table up to 12×12.
- **Every behaviour:** each of the 25 hand-stated behaviours is run through the gated 0.1 engine on `main`. Its outcome, dispatched batches, malformed attempts and exact world delta must match what the case says.
- **The stub:** the seeded stub plays behaviours faithfully over both OpenAI and Anthropic, checked on 0.1's live path.
- **No vacuous key:** every compare key catches a do-nothing (green) CLI. Every compare key that expects a report also catches a reject-everything CLI.
- **The k-needed attack (`ma18f`):** proven to tell half-up rounding from banker's rounding.
- **Attack 10's seed (7):** under Holm, it gives zero `likely_real`. An uncorrected 0.05 rule gives 11, so a build without Holm fails it. The exact-feature test depends on §2's run order; the zero-`likely_real` test doesn't.

**Strictest readings in the 0.2 keys** (where v2 is silent):
1. **Features listed:** those true in at least one run on some side, **plus a `world.<table>: unchanged` row for every declared table, even at 0 counts.** I adopted that second part from Eng's build in round 1; my first reading was over-strict on a point the SPEC leaves open, and it's flagged for the coordinator.
2. **The Holm set:** features whose A or B rate is undefined (0 completed runs) are excluded. For features labelled too-few with defined rates, a value is keyed only when both readings (in the set, or not) agree.
3. **p-values:** `p_ab` is keyed only for labels past rule 2. `p_aa` is keyed only when the A/A is on and the label is past rule 3.
4. **Signatures:** keyed only when every run completed, and compared as a multiset.
5. **Collapse:** `changed (<d> distinct values)` is keyed only where the per-side maximum equals the union.
6. **`--quiet`:** the per-test line is keyed by its shape only (`m13`).
7. **Text checks:**
   - the sides line is keyed only with the A/A on;
   - "1 test" and "1 tests" are both accepted in the plan line and the m-line;
   - check features aren't required to print a label.
8. **Messages:**
   - `ma20a` expects the error to name `--max-cost-usd`;
   - `mv09` expects it to name the test;
   - attack 7 needs only a non-null `partial_reason`.
9. **Cross-provider pricing:** the test gives pricing under both the bare id and the `provider:id` form.

### Rulings after 0.2 round 1 (0.2 SPEC §10) and 0.1 SPEC §17

- **§10.1, no phantom differences:** when any side of a test has fewer than 2 completed runs, its key lists only `outcome:` features. It also has `"compared": false`, and an m-line over that same set. The cases are `ma05`, `ma12`, `ma18e` and `m14`.
  - *Strictest reading, flagged:* `runs[].features` for such a test also carries only outcome features.
- **§10.2:** `m14_all_sides_errored` keys exactly one `Warning: <test>: no side has a completed run (…). Nothing was compared for this test.` line.
- **§10.3:** every compare run is checked for money. In stdout, stderr and `--markdown`, every `$` amount must have 2 decimals or read `<$0.01`. `test_money_two_decimals_and_under_a_cent` also keys `$1.50`, `<$0.01` and `Spend stops at $100.00`, with full floats in the JSON. 0.1's own money output is covered by the unchanged 0.1 floor.
- **§10.4 / §9.1:** every compare run is checked for plurals that follow the count (`1 test`, `2 tests`, `1 difference`…), errors included.
- **§10.5 / §10.6:** already keyed in round 1 (every declared table's `unchanged` row, and the `0 were can't tell.` line).
- **0.1 §17**, in `test_contract_live.py`, on an HTTPS stub with a self-signed certificate:
  - **A certificate failure** isn't retried: one connection attempt, `provider_error`, and the hint text.
  - **The positive control:** with `SSL_CERT_FILE` trusting the cert, the same stub works. That proves the stub is valid, and that botcage uses the system trust store, not a bundled one (§17.3).
  - **A dropped connection** is still retried: 5 attempts.

### Rulings after the first live compare (0.2 SPEC §11)

- **§11.1, counts that can't contradict:** every 1-test compare case with a text check keys the report line as `<m> differences were tested across 1 test (<w> in the world); …`, and `m11` keys it across 2 tests. The oracle's `world_in_holm` gives w.
  - **§11.5 (ruled):** w counts only the world features the summary shows. A `world_unchanged` feature is out of w when another world feature on its table differs, but it stays in m and in the JSON. The key is the exact count: `m01` reads `(3 in the world)`, not 5. Under the earlier count, 14 cases differ, and `9eb2c6e` (which counts hidden rows) misses all 14. A rewrite of its output to the §11.5 count gives 0 misses.
  - When no world feature is likely real, the key uses a back-reference: `No world difference was likely real. <n> world difference(s) were can't tell.` must carry the same number as the report line's w. `m02` keys `0 world differences were can't tell.` (replacing §10.6's `0 were can't tell.`). When a shown world feature is likely real, the empty-summary line must be absent.
  - The plural check now also covers `1 world differences` and `3 world difference`.
- **§11.2, running estimate:** `test_running_estimate_after_first_full_round`, on the stub with A at $1 a run and B at $2. It runs two ways:
  - all live: after A1, B1 and A′1, `spent $4.00 so far; at this rate the plan costs about $12.00.`;
  - scripted A with live B, where B is the only live side: `spent $2.00 so far; … $6.00.`
  - It must print exactly once. The old "after 3 per side" rule prints `$12.00` / `$6.00` as the spend, so it fails.
- **§11.3, tokens:** every 1-test text case keys exactly one `tokens` line (the per-side totals). `m11`, with 2 tests, keys 3: one per test plus the totals. Markdown and JSON aren't keyed for this.
- **§11.4, column names:** `test_column_names_drop_provider_prefix` checks that the header keeps the full values and the columns are stripped. It covers three pairs:
  - `openai_chat:stub-a` against `anthropic_messages:claude-stub`: the columns read `stub-a`, `claude-stub` and `stub-a again`;
  - the same id on both providers: both columns keep their prefixes;
  - `openai_chat:ft:stub-a:org::x`: only the first prefix goes.

  `test_column_names_scripted_as_is` checks that `scripted:` values stay as they are.
- **Controls:** Eng `bfdecbf` (before §11) misses 92 keys in 34 cases and fails 4 of the 6 new stub tests, all on §11 points.

**Counts:**
- 0.1 floor: 452 (396 keyed, 35 live, 21 outputs);
- compare: 62 (46 keyed, 16 stub);
- in all: 514 contract tests.


## 0.3 `openai_responses` (SPEC v2, frozen 2026-12-08, woqsi/ops#84)

Written from the 0.3 SPEC v2 and the decisions comment alone. Eng's 0.3 worktree and branch weren't opened. Attack numbers below are 0.3 SPEC §9.

| File | What it is |
|---|---|
| `qa_cases_responses.py` | **75 keyed cases**: 26 in `corpus/` (`r01`–`r16`) and 49 in `attack/` (48 `ra03`–`ra16` cases, plus `x35` moved). They're scripted. Raw Responses bodies drive status, parsing, malformed arguments and usage. Load-time cases cover reserved params, wrong-API reasoning keys, `model_params`, the `reasoning` step key, the `validate` note and `init`. |
| `qa_responses.py` | Body and item builders. `oracle_parse` is QA's own reading of §3: status, calls, text, retry. `chat_view` is QA's reading of §6's mapping into Chat shape. |
| `test_contract_responses.py` | **38 tests**, on scripted transcripts or a local stub. They cover the rendered items and ids (§6), the wire format, pass-back of every item across turns (1, 2, 15), malformed pass-back (3), status over HTTP with retries (4–6, 9), calls never dispatched (5), usage (10), strict (11), `model_params` precedence and cross-provider `compare` (13), `--prompt` into `instructions` (14), prefixes, column names and the strict note (§4), and the §7 fixes (17). |
| `test_contract_selfcheck_responses.py` | Replays every Responses case through QA's §3 reading. Also checks the oracle against the SPEC's table, coverage of attacks 1–19, and `x35`. |
| `live_attack_03.py` | **Attack 19, the live run.** It isn't collected by pytest and runs in Phase 2 only. It drives real OpenAI calls: the double-refund example on `gpt-6.2-sol` and `gpt-6-luna` with reasoning on via `model_params`, a 3-run `compare` of those two models, and the launch comparison of `gpt-4o` against `gpt-6-luna`. It makes one direct call to confirm the usage accounting, and scans for a dropped-input signal. It is **never capped or skipped for cost**: `compare` gets a $200 cap it can't reach, and the summary reports the real spend. The key is `OPENAI_API_KEY` in the env file that `BOTCAGE_ENV_FILE` names (unset: the script prints a SKIPPED line and exits 0). It is passed only to the child process and is never printed. `SSL_CERT_FILE` points at certifi. |

**Attack 18 (regression):** the 0.1 and 0.2 suites stay as the floor. The one named exception in QA's suite is **`x35_provider_responses`**, which moves from exit 3 to PASS. On local `main` (0.2.0), every other 0.1 and 0.2 case and test still passes. The new cases that 0.2 already passes are exactly the unchanged behaviours: no note for Chat tools, the default stays `openai_chat`, the Responses-only params aren't reserved on `openai_chat`, and the `reasoning` step key is exit 3 elsewhere. `ra13_reasoning_on_chat` is a deliberate 0.3 change: 0.2 accepts `params.reasoning` on `openai_chat`, and 0.3 rejects it.

**Strictest readings (flagged; coordinator please confirm):**
1. **§6 scripted ids:** a function call's `id` is `fc_N` with the same N as its `call_N`. `msg_N` is keyed by pattern only.
2. **§6 `messages`:** a reply with calls and no text maps to `content: null`, as 0.1's Chat transcripts do. A reply's text and calls form one assistant message.
3. **§3:** a `completed` reply holding only reasoning is the empty final text (0.1 §8.3), and the run completes (`r08`).
4. **§3 and 0.1 §9.2:** a scripted raw `failed` step that is retried (`server_error`, `rate_limit_exceeded`) uses up one step per attempt, as `http_error` does.
5. **§3 text tokens:** plain digits, per §10.2 (`1000 in, 200 out (150 reasoning)`). The JSON run `usage` is keyed as exactly `input_tokens`, `output_tokens` and `reasoning_tokens`.
6. **§2 messages:** keyed as naming `params.<key>`. The `store` message is keyed word for word, from the SPEC's example. `params.store: false` is reserved too. Per §10.5, a key from the test file's `params` also needs `test.botcage.yaml:<line>`. A key from `model_params` needs `model_params.`, the entry's key, the param and `botcage.yaml:<line>`. The entry and the param are keyed separately, because the SPEC doesn't fix how a quoted `provider:id` entry is written.
7. **§3 errors:** "naming the reason / status / `error.message`" is keyed as that text appearing in stdout or the JSON. The truncation hint is keyed loosely, as `max_output_tokens` in the output.
8. **§7.2 skipped side:**
   - In the text, no rate line in that test names the skipped side, there's no `0/0`, and there's no `outcome: completed` row.
   - In Markdown (§11.2), the `outcome: completed` row stays, with `skipped` in B's column. There's no `0/0`.
   - In the JSON, the zeros stay.
9. **A raw step that isn't a Responses body** (a Chat body, or no `output`) gives `provider_error`.
10. **Not keyed:** the dropped-input note (§3 gives no exact form), which case 19 checks live; and the README copy (§8, Product's).

**Controls run on 2026-12-08, before any Eng build:**
- **The self-checks:** 1304 passed (0.1/0.2) and 55 passed (0.3). Both dummy CLIs, the always-PASS one and the reject-everything one, are caught by every new key.
- **The gate on `main` (0.2.0):** 64 cases miss there. They are all 0.3 cases plus `x35`, and no other 0.1/0.2 case misses.
- **`test_contract_responses.py` on `main`:** 30 fail and 5 pass. The 5 are the unchanged behaviours.

**§10 clarifications (2026-12-08):** tokens use plain digits (`r09`, stub); `validate` prints `valid  <test>  scripted, via openai_responses` (`r10b`); the strict note appears only when exactly one side is Responses (a both-Responses test, plus the `--prompt` test); merged-param errors name their source and line (`ra08`, `ra13`). The README line (§10.1) is Product's.

**Round 1 against Eng `8ee1ed2` (2026-12-08):**
- QA's own errors, now fixed:
  - the `ra03` malformed cases used `not_called` on the malformed tool, but 0.1 §8.1 counts malformed attempts, so those keys now use `issue_refund`;
  - the stub took a Responses body's string `status` for its `{status, body}` wrapper;
  - the explicit-id test had the wrong `expect`;
  - an Anthropic tools item had no `input_schema`.
- **§5 `model_params` precedence:** ruled in §11.1 as Eng's reading: one whole entry per run (`provider:id` if present, else `id`), shallow-merged over the test's params, with entries never combining. `test_model_params_precedence_shallow` keys the exact params sent in three cases: with a `provider:id` entry (the `id` entry's `temperature` isn't sent), with an `id` entry only, and with neither.
- **§11.2:** Markdown keeps the skipped side's outcome row, with `skipped` in B's cell. It's keyed by column.
- **Live run (attack 19):** `live_attack_03.py` now also counts the reasoning items that were passed back, and `live_probe_tool_reasoning_03.py` checks whether tool-call replies carry a reasoning item.

**Counts:**
- keyed cases: 516 (350 attack, 166 corpus), of which 75 are 0.3 cases (74 new, plus `x35` moved);
- contract tests: **626**. That's the 516 keyed cases, 35 live, 21 outputs, 16 compare-stub and 38 responses tests;
- plus case 19, the live attack, which runs in Phase 2.

## 0.4 free text and `--jobs` (SPEC v2, frozen 2026-12-08, woqsi/ops#88)

Written from the 0.4 SPEC v2 and the decisions comment alone. Eng's 0.4 worktree and branch weren't opened. Attack numbers are 0.4 §4.

| File | What it is |
|---|---|
| `qa_cases_freetext.py` | **27 keyed cases** (`mf01`–`mf03` and `maf04a`–`maf17c`) on new fixtures, `tools_ft.json`. Refunds and tickets come from declarative `append` fakes, so a row holds exactly the arguments the model sent. They cover attacks 1–6: wording collapse; wrong amounts and wrong order ids that must **not** collapse; the 3-against-4 boundary per side, A′ included; numbers and codes never collapsing; per-value collapse; `""`, `null` and absent kept; `_free_text` forcing, `{t: []}`, unknown table, unknown-field note, `world_field` collapse, two tables and the sorted line, `--quiet`, `check` and `validate` accepting it; and the Holm family after collapse. |
| `qa_compare_oracle.py` | Adds QA's reading of 0.4 §2: `is_prose`, `free_text_fields` (decided once per test, on completed runs, before any feature), `collapse_row` and the `<free text>` display. `plan()` reads `_free_text` from an inline world, so every 0.2 key is byte-identical. |
| `test_contract_jobs.py` | **30 tests** for §3. **Attack 7:** sleeping fakes make runs finish out of order; `check` and `compare` at `--jobs 1` against `--jobs 8`, three times, with every output compared. `--jobs 8` must also be really parallel (wall time), and every single-step scripted corpus and attack case plus both examples must match at 1 and 8. **Attack 8:** module globals and sibling imports. **Attack 9:** cap prefix and spend bound, for `compare` (×3) and `check`. **Attack 10:** one crash among 8 runs. **Attack 11:** `--jobs` 0, -1, 1.5 and x for both commands. **Attack 12:** the plan line, the tip (four conditions), progress and `--quiet`, the rate-limit note, and Ctrl-C. Plus the pytest plugin's `--botcage-jobs`. |
| `test_contract_selfcheck_freetext.py` | The oracle on hand-checked examples. Every free-text behaviour is replayed on the gated engine; coverage of attacks 1–14 is checked. |
| `live_attack_04.py` | **Attack 14, live**, Phase 2 only. It reruns #84's paths 1 and 5a with `--jobs 4`, uncapped for cost, and reports the wall time against 777 s and 778 s, the spend, the `free_text` decision, and whether the real findings survive. |

**Attack 13 (regression):** none of QA's 0.1–0.3 cases has prose in added rows, so **no QA key changes on purpose**. On `main` (0.3.0), all 516 old cases pass. 21 of the 23 new free-text cases miss there. The other 2 (`maf04a`, `maf05`) key behaviour that doesn't change.

**Strictest readings (flagged; coordinator please confirm):**
1. **A listed `_free_text` field is a free-text field** for the JSON and the report line, even if no added row ever has it (`maf14` doesn't key it, but the line is keyed wherever the oracle lists one).
2. **The unknown-field note** (`maf14`, §5.1) is keyed in the notices block: after the header and before `Summary`, once per world file and field (`maf14b`), and never with `--quiet`.
3. **The determinism diff** removes the stderr plan line, along with the progress and estimate lines. §3 changes the plan line for N > 1 on purpose, so it can't be byte-identical; the live plan line is keyed exactly in its own test.
4. **The cap test's lower bound** (spend ≥ $5 at a $5.50 cap) is QA's reading of the start rule with exact $1 estimates. Only the upper bound is a SPEC guarantee.
5. **`--jobs` must be really parallel:** `--jobs 8` must take less than 60% of `--jobs 1`'s wall time on the sleeping-fakes suite. Without this check, a build that ignored `--jobs` would pass the identity tests vacuously.

**Controls (2026-12-08, before any Eng build):**
- **Self-checks:** 1330 passed (0.1/0.2) and 131 passed (0.3 and 0.4).
- **On `main`:** the 16 `--jobs` tests fail. The 12 that pass key unchanged behaviour (no tip, no note, bad `--jobs` rejected).
- **A wrapper that strips `--jobs` and runs 0.3:**
  - every non-`_free_text` case gives identical outputs, so the harness is sound;
  - the sleeping-fakes tests fail only on the parallel guard;
  - the 8 `_free_text` cases fail, because 0.3 rejects the key.

**§5 clarifications (2026-12-08):**
- **§5.1:** the note's position, and that it prints once (`maf14`, `maf14b`).
- **§5.2:** the three bad-shape errors (`maf17a`–`c`), and the unknown-table wording (`maf13`), from PRODUCT.md §2.1.
- **§5.3:** the scripted plan line at N > 1 (`test_plan_line_scripted_with_jobs`).
- **§5.4:** the singular rate-limit note on `check` (`test_rate_limit_note_singular_check`).
- **§5.5:** exactly one waiting line on Ctrl-C (`Stopping: … Waiting for 3 runs already going (at most 2 minutes)…`).
- An invalid `--jobs` error now has to name `--jobs`.

**Round 1 against Eng `6cebdd4` (2026-12-08):** QA fixed two of its own errors:
- the sleeping-fakes `check` suite now lives in `chk/`, because `check .` rightly picked up `cmp/`'s scriptless test;
- the rate-limit note is accepted on stdout or stderr, since §3 says "after the report" without naming a stream, and Eng prints it on stderr.

**§6.1 and §6.2 rulings (2026-12-08):**
- **The note** fires only for a listed field that appears neither in an added row nor in a changed field of an existing row. It reads `note: _free_text field <t>.<f> never appeared in an added or changed row, so it collapses nothing, and <t>'s other fields are compared exactly.`
  - **The possessive is keyed as `<t>'s` or `<t>'`:** §6.2's template has `'s`, but §6.1's example had `refunds'`. **Coordinator: please confirm which.**
- **The free-text line** leaves out only explicit fields that collapsed nothing. When nothing is left, no line prints (`maf14`, `maf14b`).
- **`maf10`'s `orders.note`** collapses `world_field` changes, so it stays in the line and gets no note.
- **Every other free-text case** keys that no note appears in either wording.
- **The JSON** still lists unseen fields as `explicit`.
- **Controls:**
  - Eng `6cebdd4` misses exactly `maf10`, `maf14` and `maf14b`;
  - a rewrite of its output to §6.2 gives 0 misses over all 543 cases.

**Counts:**
- keyed cases: 543 (376 attack, 167 corpus), 27 of them for 0.4;
- contract tests: **683**. That's the 543 keyed cases, 35 live, 21 outputs, 16 compare-stub, 38 responses and 30 jobs tests;
- plus attack 14, which runs live in Phase 2.
