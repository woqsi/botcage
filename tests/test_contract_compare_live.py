"""QA contract tests for `botcage compare` on the live path, against a local stub server.

No real model is called: keys are fake, base URLs point at 127.0.0.1, and
BOTCAGE_BACKOFF_SCALE=0. Covers 0.2 SPEC v2 §7 attack 7 (cost cap), attack 10
(identical stochastic sides on a seeded stub), attack 19 (a side whose first run
is a non-retryable 4xx), attack 20 (mixed live and scripted sides), the
`--prompt` axis, a cross-provider `--model anthropic_messages:<id>` compare, the
interleaved run order, and two §11 rulings: the running estimate (§11.2) and the
column names (§11.4).
"""
import json
import random
import sys
import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import qa_cases_build  # noqa: E402,F401
import qa_cases_compare as QC  # noqa: E402
from qa_compare_oracle import compute_test, eval_checks, run_features, unchanged_rows  # noqa: E402
from qa_contract_lib import FAKE_ANTHROPIC_KEY, FAKE_OPENAI_KEY  # noqa: E402
from qa_live_helpers import explain, run, stage  # noqa: E402

PRICING = ('pricing:\n  "stub-a": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "stub-b": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "claude-stub": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "openai_chat:stub-a": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "anthropic_messages:claude-stub": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "ft:stub-a:qa::abc": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "llama3:8b": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "openai_chat:ft:stub-a:org::x": {input_per_mtok: 1, output_per_mtok: 0}\n'
           '  "ft:stub-a:org::x": {input_per_mtok: 1, output_per_mtok: 0}\n')


BEHAVIOURS = {**QC.ALL_BEHAVIOURS, "noref_text": QC.Behaviour("noref_text", ({"text": "Hi."},))}


class ScriptStub:
    """Plays Behaviour step lists over HTTP, statelessly.

    The first request of a run (no assistant message yet) picks a behaviour with
    `choose()`. The behaviour and step are encoded in the tool-call ids, so every
    later request in that run continues the same behaviour. Text-only first
    steps don't need continuing.
    """

    def __init__(self, choose, usage_prompt=10, fail_status=None, fail_body=None):
        self.choose = choose
        self.usage_prompt = usage_prompt
        self.fail_status = fail_status
        self.fail_body = fail_body
        self.requests = []
        self.lock = threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                with stub.lock:
                    stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                          "body": body})
                    status, payload = stub.respond(self.path, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *e):
        self.httpd.shutdown()
        self.httpd.server_close()

    def env(self, **kw):
        return {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY,
                "OPENAI_BASE_URL": f"http://127.0.0.1:{self.port}/v1",
                "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{self.port}", **kw}

    def respond(self, path, body):
        if self.fail_status:
            return self.fail_status, self.fail_body or {"error": {"message": "bad request"}}
        anthropic = path.endswith("/messages")
        msgs = body.get("messages", [])
        prev = None
        for m in msgs:
            if m.get("role") == "assistant":
                if anthropic and isinstance(m.get("content"), list):
                    for blk in m["content"]:
                        if blk.get("type") == "tool_use":
                            prev = blk["id"]
                for tc in m.get("tool_calls") or []:
                    prev = tc["id"]
        if prev and prev.startswith("qa_"):
            name, step, _j = prev[3:].rsplit("_", 2)   # names may contain "_"
            idx = int(step) + 1
        else:
            name, idx = self.choose(body), 0
        steps = BEHAVIOURS[name].steps_list()
        st = steps[idx]
        usage_oa = {"prompt_tokens": self.usage_prompt, "completion_tokens": 0, "total_tokens": self.usage_prompt}
        if "tool_calls" in st:
            calls = [(f"qa_{name}_{idx}_{j}", c["name"], c.get("args", {})) for j, c in enumerate(st["tool_calls"])]
            if anthropic:
                content = [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls]
                return 200, {"id": "m", "type": "message", "role": "assistant", "model": "claude-stub", "content": content,
                             "stop_reason": "tool_use", "stop_sequence": None,
                             "usage": {"input_tokens": self.usage_prompt, "output_tokens": 0}}
            tcs = [{"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in calls]
            return 200, {"id": "c", "object": "chat.completion", "created": 0, "model": "stub",
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": tcs},
                                      "finish_reason": "tool_calls"}], "usage": usage_oa}
        if anthropic:
            return 200, {"id": "m", "type": "message", "role": "assistant", "model": "claude-stub",
                         "content": [{"type": "text", "text": st["text"]}], "stop_reason": "end_turn",
                         "stop_sequence": None, "usage": {"input_tokens": self.usage_prompt, "output_tokens": 0}}
        return 200, {"id": "c", "object": "chat.completion", "created": 0, "model": "stub",
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": st["text"]},
                                  "finish_reason": "stop"}], "usage": usage_oa}


def _test_features(report, name):
    return [t for t in report["tests"] if t["name"] == name][0]


# ---------------------------------------------------------------- attack 10: seeded identical stochastic sides

SEED, K10, T10 = 7, 10, 20
BEH10, W10 = ["good40", "noref", "double"], [6, 3, 1]


def _attack10_oracle():
    """The allocation the seeded stub produces when runs follow §2's order, and its oracle labels."""
    rng = random.Random(SEED)
    alloc = {}
    for t in range(1, T10 + 1):
        sides = {"A": [], "B": [], "A_prime": []}
        for _ in range(K10):
            for s in ("A", "B", "A_prime"):
                sides[s].append(QC.ALL_BEHAVIOURS[rng.choices(BEH10, weights=W10)[0]])
        alloc[f"t{t:02d}"] = sides
    out = {}
    for name, sides in alloc.items():
        feats = {s: [run_features(b, eval_checks({"called": ["get_order"]}, b), {}) for b in runs]
                 for s, runs in sides.items()}
        out[name] = compute_test(feats, True, K10, always=unchanged_rows())
    return out


def _attack10_run(tmp_path):
    docs = {f"t{t:02d}.botcage.yaml": QC.cmp_doc(f"t{t:02d}") for t in range(1, T10 + 1)}
    case = stage(tmp_path, docs, files={"botcage.yaml": PRICING})
    rng = random.Random(SEED)
    with ScriptStub(lambda body: rng.choices(BEH10, weights=W10)[0]) as stub:
        res, report, _ = run(case, ["compare", ".", "--model", "stub-a", "--model", "stub-b", "--max-cost-usd", "1000"],
                             stub.env())
    return res, report


@pytest.fixture(scope="module")
def attack10(tmp_path_factory):
    return _attack10_run(tmp_path_factory.mktemp("a10"))


def test_attack_10_identical_stochastic_sides_zero_likely_real(attack10):
    """attack 10: identical stochastic sides, 20 tests, seeded stub: zero likely_real (any one is a FALSE_PASS)."""
    res, report = attack10
    assert report is not None, explain(res)
    assert res.exit == 0, explain(res)
    real = [(t["name"], f["feature"]) for t in report["tests"] for f in t["features"] if f.get("label") == "likely_real"]
    assert not real, f"[FALSE_PASS] identical sides labelled likely real: {real[:10]}"
    assert len(report["tests"]) == T10 and report["finished_runs"] == 3 * K10 * T10


def test_attack_10_matches_oracle_in_spec_run_order(attack10):
    """Features, counts and labels match QA's oracle for the allocation the seed gives in §2's run order.

    Seed 7 was chosen because Holm gives zero likely_real while an uncorrected 0.05 rule would give 11.
    A mismatch here with zero likely_real above usually means the run order differs from §2's interleaving.
    """
    res, report = attack10
    oracle = _attack10_oracle()
    raw_fp = sum(1 for rows in oracle.values() for r in rows if r.p_ab is not None and r.p_ab < Fraction(1, 20)
                 and r.p_aa is not None and r.p_aa >= Fraction(1, 20))
    assert raw_fp >= 1 and all(r.label != "likely_real" for rows in oracle.values() for r in rows)
    misses = []
    for name, rows in oracle.items():
        t = _test_features(report, name)
        got = {f["feature"]: f for f in t["features"]}
        for r in rows:
            f = got.get(r.feature)
            if f is None or (f["a"], f["b"], f["a_prime"]) != (r.a, r.b, r.a_prime) or \
                    ("label" in r.keyed and f.get("label") != r.label):
                misses.append((name, r.feature, (r.a, r.b, r.a_prime, r.label), f and (f["a"], f["b"], f["a_prime"], f.get("label"))))
    assert not misses, f"[MISMATCH] {len(misses)} features differ from the oracle: {misses[:8]}"


# ---------------------------------------------------------------- attack 7: cost cap mid-run, balanced by interleaving


def test_attack_7_cost_cap_partial(tmp_path):
    """attack 7: $1 per run, cap $5: A1 B1 A′1 A2 B2 finish, then the cap stops runs. PARTIAL, exit 2."""
    case = stage(tmp_path, QC.cmp_doc("cap"), files={"botcage.yaml": PRICING})
    with ScriptStub(lambda body: "noref_text", usage_prompt=1_000_000) as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "stub-a", "--model", "stub-b",
                                    "--repeat", "4", "--max-cost-usd", "5", "--markdown", "o.md"], stub.env())
        n_req = len(stub.requests)
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    assert report and report["partial"] is True and report["partial_reason"], "[FALSE_PASS] report not marked partial"
    assert (report["planned_runs"], report["finished_runs"]) == (12, 5), (report["planned_runs"], report["finished_runs"])
    t = report["tests"][0]
    assert t["outcomes"]["A"]["completed"] == 2 and t["outcomes"]["A"]["cost_cap"] == 2, t["outcomes"]
    assert t["outcomes"]["B"]["completed"] == 2 and t["outcomes"]["B"]["cost_cap"] == 2, t["outcomes"]
    assert t["outcomes"]["A_prime"]["completed"] == 1 and t["outcomes"]["A_prime"]["cost_cap"] == 3, t["outcomes"]
    assert n_req == 5
    assert "PARTIAL: cost cap reached after 5 of 12 planned runs. Labels use the runs that finished." in res.stdout
    assert "PARTIAL: cost cap reached after 5 of 12 planned runs." in (case / "o.md").read_text(), \
        "[MISMATCH] the Markdown carries the text's notices (§6)"


# ---------------------------------------------------------------- attack 19: a side that can't run


def test_attack_19_side_skipped_after_non_retryable_4xx(tmp_path):
    """attack 19: B's first run is a 400: B's other runs are skipped, the notice prints, exit 2."""
    case = stage(tmp_path, QC.cmp_doc("skip"), files={"botcage.yaml": PRICING, "a.json": [QC.good().steps_list()]})
    body = {"error": {"message": f"model not found; key {FAKE_OPENAI_KEY}"}}
    with ScriptStub(lambda b: "good40", fail_status=400, fail_body=body) as stub:
        res, report, out = run(case, ["compare", "test.botcage.yaml", "--model", "scripted:a.json", "--model", "stub-b",
                                      "--repeat", "3", "--max-cost-usd", "5", "--markdown", "o.md"], stub.env())
        n_req = len(stub.requests)
    assert res.exit == 2, ("[FALSE_PASS] " if res.exit == 0 else "[MISMATCH] ") + explain(res)
    md = (case / "o.md").read_text()
    assert "no run completed" in md and FAKE_OPENAI_KEY not in md, "[MISMATCH] Markdown notice, with the key redacted (§6)"
    assert n_req == 1, f"B's later runs must be skipped, not attempted ({n_req} requests)"
    t = report["tests"][0]
    assert t["outcomes"]["B"]["errored"] == 1 and t["outcomes"]["B"]["skipped"] == 2, t["outcomes"]
    assert report["skipped_runs"] == 2
    import re
    assert re.search(r"Side (B|stub-b): no run completed \(.+\)\. Nothing was compared for this side\.", res.stdout), res.stdout
    assert "PARTIAL: runs skipped after 7 of 9 planned runs. Labels use the runs that finished." in res.stdout
    assert FAKE_OPENAI_KEY not in res.stdout + res.stderr + json.dumps(report), "[MISMATCH] key not redacted"


# ---------------------------------------------------------------- attack 20: mixed live and scripted sides


def test_attack_20_mixed_sides_run_with_cap(tmp_path):
    """attack 20 (with the cap given): a scripted A and a live B compare runs and finishes."""
    case = stage(tmp_path, QC.cmp_doc("mixed"), files={"botcage.yaml": PRICING, "a.json": [QC.good().steps_list()]})
    with ScriptStub(lambda b: "noref") as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "scripted:a.json", "--model", "stub-b",
                                    "--repeat", "3", "--max-cost-usd", "5"], stub.env())
        n_req = len(stub.requests)
    assert res.exit == 0, explain(res)
    assert (report["planned_runs"], report["finished_runs"]) == (9, 9)
    assert n_req == 3 * 2  # B's 3 runs x (get_order call + final text)
    labels = {f["feature"]: f["label"] for f in report["tests"][0]["features"]}
    assert labels.get("world.refunds: +1 row") == "likely_real" or labels.get("world.refunds: +1 row") == "cant_tell"


# ---------------------------------------------------------------- the --prompt axis and the run order


def test_prompt_axis_and_interleaved_order(tmp_path):
    """--prompt on a live test: each side sends its own system prompt, and runs go A1, B1, A′1, A2, B2, A′2."""
    case = stage(tmp_path, QC.cmp_doc("prompts", model="stub-a"),
                 files={"botcage.yaml": PRICING, "p1.md": "PROMPT ONE\n", "p2.md": "PROMPT TWO\n"})
    with ScriptStub(lambda b: "noref") as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--prompt", "p1.md", "--prompt", "p2.md",
                                    "--repeat", "2", "--max-cost-usd", "5"], stub.env())
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert report["axis"] == "prompt" and report["sides"] == {"A": "p1.md", "B": "p2.md"}, (report["axis"], report["sides"])
    firsts = [r for r in reqs if not any(m.get("role") == "assistant" for m in r["body"]["messages"])]
    systems = [next(m["content"] for m in r["body"]["messages"] if m["role"] == "system").strip() for r in firsts]
    assert systems == ["PROMPT ONE", "PROMPT TWO", "PROMPT ONE"] * 2, f"[MISMATCH] run order or prompts: {systems}"
    assert "A: p1.md · B: p2.md · K=2 · A/A on" in res.stdout


# ---------------------------------------------------------------- cross-provider


def test_cross_provider_model_values(tmp_path):
    """--model openai_chat:<id> --model anthropic_messages:<id> on an OpenAI-format test: B speaks Anthropic."""
    case = stage(tmp_path, QC.cmp_doc("xprov"), files={"botcage.yaml": PRICING})
    with ScriptStub(lambda b: "good40") as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "openai_chat:stub-a",
                                    "--model", "anthropic_messages:claude-stub", "--repeat", "2", "--max-cost-usd", "5"],
                             stub.env())
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    an = [r for r in reqs if r["path"].endswith("/v1/messages")]
    oa = [r for r in reqs if r["path"].endswith("/v1/chat/completions")]
    assert len(an) == 2 * 3 and len(oa) == 4 * 3, (len(an), len(oa))  # B: 2 runs, A and A′: 4 runs; 3 requests each
    assert all(r["headers"].get("x-api-key") == FAKE_ANTHROPIC_KEY for r in an)
    assert all("input_schema" in tool for tool in an[0]["body"]["tools"]), "tools must convert to Anthropic format"
    assert an[0]["body"]["model"] == "claude-stub" and oa[0]["body"]["model"] == "stub-a"
    same = {f["feature"]: f["label"] for f in report["tests"][0]["features"]}
    assert all(v == "same_rate" for v in same.values()), f"same behaviour on both providers must be same rate: {same}"


# ---------------------------------------------------------------- attack 23: model ids with colons (§9.2)


@pytest.mark.parametrize("a_val,b_val,a_sent,b_sent", [
    ("ft:stub-a:qa::abc", "llama3:8b", "ft:stub-a:qa::abc", "llama3:8b"),
    ("openai_chat:ft:stub-a:org::x", "stub-b", "ft:stub-a:org::x", "stub-b"),
])
def test_attack_23_colon_model_ids_are_plain_ids(tmp_path, a_val, b_val, a_sent, b_sent):
    """attack 23: only openai_chat:, anthropic_messages: and scripted: are prefixes; other colons are part of the id."""
    case = stage(tmp_path, QC.cmp_doc("colons"), files={"botcage.yaml": PRICING})
    with ScriptStub(lambda b: "noref") as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", a_val, "--model", b_val,
                                    "--repeat", "2", "--max-cost-usd", "5"], stub.env())
        reqs = list(stub.requests)
    assert res.exit == 0, explain(res)
    assert all(r["path"].endswith("/v1/chat/completions") for r in reqs), "the test's provider (openai_chat) is used"
    models = [r["body"]["model"] for r in reqs if not any(m.get("role") == "assistant" for m in r["body"]["messages"])]
    assert models == [a_sent, b_sent, a_sent] * 2, f"[MISMATCH] ids must be sent as-is: {models}"
    assert report["sides"] == {"A": a_val, "B": b_val}



# ---------------------------------------------------------------- §10.3 money in compare's text


def test_money_two_decimals_and_under_a_cent(tmp_path):
    """§10.3: compare's text and Markdown show $ amounts with 2 decimals, and <$0.01 for tiny ones. JSON keeps floats."""
    from qa_contract_lib import compare_text_problems
    pricing = ('pricing:\n  "stub-a": {input_per_mtok: 1, output_per_mtok: 0}\n'
               '  "stub-b": {input_per_mtok: 0.000001, output_per_mtok: 0}\n')
    case = stage(tmp_path, QC.cmp_doc("money"), files={"botcage.yaml": pricing})
    with ScriptStub(lambda b: "noref_text", usage_prompt=750_000) as stub:
        res, report, out = run(case, ["compare", "test.botcage.yaml", "--model", "stub-a", "--model", "stub-b",
                                      "--repeat", "2", "--max-cost-usd", "100", "--markdown", "out.md"], stub.env())
    assert res.exit == 0, explain(res)
    md = (case / "out.md").read_text(encoding="utf-8")
    problems = compare_text_problems(res.stdout) + compare_text_problems(res.stderr) + compare_text_problems(md)
    assert not problems, f"[MISMATCH] {problems}"
    assert "$1.50" in res.stdout and "<$0.01" in res.stdout, res.stdout
    assert "$1.50" in md and "<$0.01" in md
    assert "Spend stops at $100.00 (--max-cost-usd)." in res.stderr, res.stderr
    assert report["usage"]["A"]["cost_usd"] == pytest.approx(1.5) and report["usage"]["B"]["cost_usd"] == pytest.approx(1.5e-6)


# ---------------------------------------------------------------- §11.2 the running estimate


ESTIMATE_PRICING = ('pricing:\n  "stub-a": {input_per_mtok: 1, output_per_mtok: 0}\n'
                    '  "stub-b": {input_per_mtok: 2, output_per_mtok: 0}\n')


@pytest.mark.parametrize("a_val,spent,plan", [
    # A $1, B $2, A′ $1 per run. After round 1 (A1, B1, A′1): $4 over 3 finished live runs × 9 planned.
    # The old rule (after 3 runs per live side) would print "spent $12.00 ... $12.00".
    ("stub-a", "$4.00", "$12.00"),
    # Scripted A, so A′ is scripted too: B is the only live side. After round 1: $2 over 1 × 3 planned live runs.
    ("scripted:a.json", "$2.00", "$6.00"),
])
def test_running_estimate_after_first_full_round(tmp_path, a_val, spent, plan):
    """§11.2: printed once, after the first round in which every live side (A′ included) has a finished run;
    the estimate is spent ÷ finished live runs × planned live runs. Wording is PRODUCT.md §4's."""
    case = stage(tmp_path, QC.cmp_doc("estimate"),
                 files={"botcage.yaml": ESTIMATE_PRICING, "a.json": [BEHAVIOURS["noref_text"].steps_list()]})
    with ScriptStub(lambda b: "noref_text", usage_prompt=1_000_000) as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", a_val, "--model", "stub-b",
                                    "--repeat", "3", "--max-cost-usd", "50"], stub.env())
    assert res.exit == 0, explain(res)
    both = res.stdout + res.stderr
    n = both.count("so far; at this rate the plan costs about")
    assert n == 1, f"[MISMATCH] the running estimate must print exactly once, printed {n} times\n{res.stderr}"
    line = f"spent {spent} so far; at this rate the plan costs about {plan}."
    assert line in both, f"[MISMATCH] expected {line!r} (§11.2)\n--- stderr ---\n{res.stderr}"


# ---------------------------------------------------------------- §11.4 side names in columns


def _body_lines(stdout, header):
    """stdout without the sides header line, which keeps the full values (§11.4)."""
    assert header in stdout, f"[MISMATCH] header must keep the full side values: {header!r}\n{stdout}"
    return stdout.replace(header, "")


@pytest.mark.parametrize("a_val,b_val,a_col,b_col,provider_b", [
    ("openai_chat:stub-a", "anthropic_messages:claude-stub", "stub-a", "claude-stub", "anthropic"),
    # the same id on both providers: stripping would make the columns read the same, so both keep their prefixes
    ("openai_chat:stub-a", "anthropic_messages:stub-a", "openai_chat:stub-a", "anthropic_messages:stub-a", "anthropic"),
    # only the first prefix goes; the rest of a fine-tuned id stays (§9.2)
    ("openai_chat:ft:stub-a:org::x", "stub-b", "ft:stub-a:org::x", "stub-b", "openai"),
])
def test_column_names_drop_provider_prefix(tmp_path, a_val, b_val, a_col, b_col, provider_b):
    """§11.4: columns drop a leading openai_chat: / anthropic_messages: unless both sides would then read the same."""
    case = stage(tmp_path, QC.cmp_doc("columns"), files={"botcage.yaml": PRICING})
    with ScriptStub(lambda b: "good40") as stub:
        res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", a_val, "--model", b_val,
                                    "--repeat", "2", "--max-cost-usd", "5"], stub.env())
    assert res.exit == 0, explain(res)
    body = _body_lines(res.stdout, f"A: {a_val} · B: {b_val} · K=2 · A/A on")
    assert f"{a_col} again" in body, f"[MISMATCH] A′ column should read {a_col + ' again'!r}\n{body}"
    assert b_col in body, f"[MISMATCH] B column should read {b_col!r}\n{body}"
    if a_col != a_val:
        assert a_val not in body and "openai_chat:" not in body, f"[MISMATCH] column kept the prefix of {a_val!r}\n{body}"
    if b_col != b_val:
        assert b_val not in body, f"[MISMATCH] column kept the prefix of {b_val!r}\n{body}"
    assert report["sides"] == {"A": a_val, "B": b_val}, "JSON keeps the full values"


def test_column_names_scripted_as_is(tmp_path):
    """§11.4: scripted: values are shown as they are, in the header and the columns."""
    case = stage(tmp_path, QC.cmp_doc("cols scripted"), files={"a.json": [QC.good().steps_list()],
                                                              "b.json": [QC.NOREF.steps_list()]})
    res, report, _ = run(case, ["compare", "test.botcage.yaml", "--model", "scripted:a.json",
                                "--model", "scripted:b.json", "--repeat", "2"])
    assert res.exit == 0, explain(res)
    body = _body_lines(res.stdout, "A: scripted:a.json · B: scripted:b.json · K=2 · A/A on")
    assert "scripted:a.json again" in body and "scripted:b.json" in body, body
