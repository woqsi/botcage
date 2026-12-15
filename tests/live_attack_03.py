"""0.3 SPEC §9 attack 19: the live attack, with real OpenAI keys. Run only in Phase 2, on QA's word.

Not a pytest module (no `test_` prefix), so the normal suite never calls a real model. Per
Akhil's rule, it is **never capped or skipped for cost**: `compare` needs `--max-cost-usd`, so
it gets a cap far above the expected spend, and the summary reports the real spend.

What it runs, all on the `openai_responses` provider, with reasoning on through `model_params`:
1. the double-refund example (two turns), live, on gpt-6.2-sol and on gpt-6-luna;
2. a 3-run `compare` of gpt-6.2-sol against gpt-6-luna;
3. the launch comparison: `compare --model openai_responses:gpt-4o --model openai_responses:gpt-6-luna`, 3 runs;
4. one direct Responses call, to confirm on a real response that `output_tokens` already includes
   `output_tokens_details.reasoning_tokens` (and `input_tokens` includes `cached_tokens`);
5. a scan of every turn-2 request and run detail for a dropped-input signal (for example `prefix_mismatch`).

Usage (Phase 2):
    BOTCAGE_ENV_FILE=<env file> python tests/live_attack_03.py --botcage <eng venv>/bin/botcage \\
        --out <scratch dir> --prices prices.json

`prices.json` holds `{"<model>": {"input_per_mtok": x, "output_per_mtok": y}}`, taken from OpenAI's
pricing page on the day. The key is OPENAI_API_KEY in the env file that BOTCAGE_ENV_FILE names (unset: the script
skips cleanly and runs nothing). It is passed only in the child process environment, and is
never printed or written. SSL_CERT_FILE points at certifi.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "double_refund"
REASONING_MODELS = ("gpt-6.2-sol", "gpt-6-luna")
LAUNCH = ("gpt-4o", "gpt-6-luna")
NO_CAP = "200"  # far above the expected spend; compare requires a cap (0.2 §2). Never lowered for cost.


def env_path(name: str, what: str) -> Path:
    """The path in environment variable `name`. Unset: skip cleanly, with nothing run."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        print(f"SKIPPED: {name} is not set (it names {what}). Nothing was run.", file=sys.stderr)
        sys.exit(0)
    path = Path(raw).expanduser()
    if not path.exists():
        raise SystemExit(f"{name} names a path that does not exist")
    return path


def load_key() -> str:
    for line in env_path("BOTCAGE_ENV_FILE", "the env file with OPENAI_API_KEY").read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY not found in the BOTCAGE_ENV_FILE env file")


def cert_file(botcage_python: str) -> str:
    try:
        import certifi
        return certifi.where()
    except ImportError:
        return subprocess.run([botcage_python, "-c", "import certifi; print(certifi.where())"],
                              capture_output=True, text=True, check=True).stdout.strip()


def redact(s: str, key: str) -> str:
    return s.replace(key, "<OPENAI_API_KEY>") if key else s


def stage(out: Path, prices: dict, effort: str) -> Path:
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(EXAMPLE, work)
    src = (work / "double_refund.botcage.yaml").read_text()
    head = src.split("\nscript:")[0].rstrip() + "\n"
    for m in set(REASONING_MODELS + LAUNCH):
        (work / f"dr_{m}.botcage.yaml").write_text(
            head.replace("name: double refund", f"name: double refund {m}") +
            f"provider: openai_responses\nmodel: {m}\n", encoding="utf-8")
    (work / "double_refund.botcage.yaml").unlink()
    lines = ["pricing:"] + [f'  "{m}": {{input_per_mtok: {p["input_per_mtok"]}, output_per_mtok: {p["output_per_mtok"]}}}'
                            for m, p in prices.items()]
    lines += ["model_params:"] + [f'  "{m}": {{reasoning: {{effort: {effort}}}}}' for m in REASONING_MODELS]
    (work / "botcage.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return work


def run(botcage: str, argv: list[str], cwd: Path, env: dict, key: str, log: list) -> dict:
    t0 = time.monotonic()
    p = subprocess.run([botcage, *argv], cwd=cwd, env=env, capture_output=True, text=True, timeout=3600)
    entry = {"argv": argv, "exit": p.returncode, "seconds": round(time.monotonic() - t0, 1),
             "stdout": redact(p.stdout, key), "stderr": redact(p.stderr, key)}
    log.append(entry)
    return entry


def direct_usage_probe(key: str, model: str, effort: str, cafile: str) -> dict:
    """One real Responses call, to read the usage object as OpenAI returns it."""
    req = {"model": model, "input": [{"role": "user", "content": "Think it through, then say only: ready."}],
           "reasoning": {"effort": effort}, "store": False, "include": ["reasoning.encrypted_content"]}
    r = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(req).encode(),
                               headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300, context=ssl.create_default_context(cafile=cafile)) as resp:
        b = json.loads(resp.read())
    u = b.get("usage") or {}
    out_t, reas = u.get("output_tokens"), (u.get("output_tokens_details") or {}).get("reasoning_tokens")
    inp, cached = u.get("input_tokens"), (u.get("input_tokens_details") or {}).get("cached_tokens")
    return {"model": model, "status": b.get("status"), "usage": u,
            "reasoning_inside_output": isinstance(out_t, int) and isinstance(reas, int) and reas <= out_t,
            "cached_inside_input": isinstance(inp, int) and isinstance(cached, int) and cached <= inp,
            "total_is_sum": u.get("total_tokens") == (inp or 0) + (out_t or 0)}


def cost_of_reports(paths: list[Path]) -> float:
    total = 0.0
    for p in paths:
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r.get("kind") == "compare":
            total += sum((v or {}).get("cost_usd") or 0 for v in (r.get("usage") or {}).values())
        else:
            total += sum(t.get("cost_usd") or 0 for t in r.get("tests", []))
    return total


def dropped_signals(out: Path) -> list[str]:
    hits = []
    for p in out.rglob("*.json"):
        txt = p.read_text(errors="replace")
        for needle in ("prefix_mismatch", "dropped", "removal_reason"):
            if needle in txt:
                hits.append(f"{p.name}: {needle}")
    return sorted(set(hits))


def passed_back_reasoning(out: Path) -> dict:
    """Attack 1, live: reasoning items that were sent back (followed by later input), from every transcript.

    A final reply is never sent back, so only these prove pass-back against the real API. OpenAI rejects a
    request whose reasoning item is broken or orphaned, so each one here was accepted on the next request.
    """
    total, back, models = 0, 0, set()
    for p in out.rglob("tr_*/*.json"):
        t = json.loads(p.read_text())
        pm = t.get("provider_messages") or []
        for i, it in enumerate(pm):
            if it.get("type") == "reasoning":
                total += 1
                if any(x.get("type") == "function_call_output" or x.get("role") == "user" for x in pm[i + 1:]):
                    back += 1
                    models.add(t.get("model"))
    return {"reasoning_items": total, "passed_back": back, "models": sorted(m for m in models if m)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--botcage", required=True)
    ap.add_argument("--botcage-python", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    env_path("BOTCAGE_ENV_FILE", "the env file with OPENAI_API_KEY")  # unset: skip before anything is written
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prices = json.loads(Path(a.prices).read_text())
    for m in set(REASONING_MODELS + LAUNCH):
        assert m in prices, f"no price for {m} in {a.prices}"
    key = load_key()
    cafile = cert_file(a.botcage_python or str(Path(a.botcage).with_name("python")))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_", "BOTCAGE_"))}
    env.update({"OPENAI_API_KEY": key, "SSL_CERT_FILE": cafile, "PYTHONIOENCODING": "utf-8"})
    work = stage(out, prices, a.effort)
    log, reports = [], []

    for m in REASONING_MODELS:
        j = out / f"check_{m}.json"
        run(a.botcage, ["check", f"dr_{m}.botcage.yaml", "--json", str(j), "--transcripts", str(out / f"tr_{m}")],
            work, env, key, log)
        reports.append(j)
    for name, (ma, mb) in (("reasoning", REASONING_MODELS), ("launch", LAUNCH)):
        j = out / f"compare_{name}.json"
        run(a.botcage, ["compare", "dr_gpt-6-luna.botcage.yaml", "--model", f"openai_responses:{ma}",
                        "--model", f"openai_responses:{mb}", "--repeat", "3", "--max-cost-usd", NO_CAP,
                        "--json", str(j), "--markdown", str(out / f"compare_{name}.md"),
                        "--transcripts", str(out / f"tr_compare_{name}")], work, env, key, log)
        reports.append(j)
    probe = direct_usage_probe(key, "gpt-6-luna", a.effort, cafile)
    p = prices["gpt-6-luna"]
    probe_cost = (probe["usage"].get("input_tokens", 0) * p["input_per_mtok"]
                  + probe["usage"].get("output_tokens", 0) * p["output_per_mtok"]) / 1e6
    summary = {"runs": [{k: v for k, v in e.items() if k in ("argv", "exit", "seconds")} for e in log],
               "botcage_spend_usd": round(cost_of_reports(reports), 6), "probe": probe,
               "probe_cost_usd": round(probe_cost, 6), "dropped_input_signals": dropped_signals(out),
               "reasoning_pass_back": passed_back_reasoning(out),
               "cap_used": NO_CAP, "effort": a.effort}
    summary["total_spend_usd"] = round(summary["botcage_spend_usd"] + probe_cost, 6)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    full = json.dumps(log) + json.dumps(summary)
    assert key not in full, "the key leaked into the output"
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
