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
