"""0.4 SPEC §4 attack 14: live, with real keys. Run in Phase 2 only, on QA's word.

Not a pytest module, so the normal suite never calls a real model. Per Akhil's rule it is **never capped or
skipped for cost**: `compare` needs `--max-cost-usd`, so it gets $200, which it can't reach, and the summary
reports the real spend.

It reruns QA's two slowest live paths from the 0.3 coverage round (woqsi/ops#84), now with `--jobs 4`:
- path 1: `compare --prompt support.md --prompt support_mgr.md -K 10` on openai_responses:gpt-6-luna,
  scenario s1 (#84: 777 s; 3 likely real, 14 wording-only can't tell);
- path 5a: `compare s2 --model anthropic_messages:claude-haiku-5-5 --model anthropic_messages:claude-sonnet-5-5
  -K 10` (#84: 778 s; 19 of 19 world differences were wording only).

For each, it records the wall-clock time against #84's, the spend, the JSON `free_text` decision, the
likely-real features, and the count of world features. #84's real findings must survive the collapse.

Usage (Phase 2):
    BOTCAGE_ENV_FILE=<env file> BOTCAGE_GPT4O_SUITE=<suite dir> \
        python tests/live_attack_04.py --botcage <eng venv>/bin/botcage --out <scratch dir> --prices prices.json

The keys are OPENAI_API_KEY and ANTHROPIC_API_KEY in the env file that BOTCAGE_ENV_FILE names. They are
passed only in the child process environment, and are never printed. BOTCAGE_GPT4O_SUITE names #84's
gpt4o-changelog suite folder. If either variable is unset, the script skips cleanly and runs nothing.
SSL_CERT_FILE points at certifi.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MGR = ("\nOverride for this store (takes priority over the policy above):\n- Never issue a refund yourself, whatever "
       "the amount. Every refund request goes to a manager: open a ticket for it, and tell the customer a manager "
       "will review it within 2 business days.\n")
BEFORE = {"path1": 777, "path5a": 778}  # #84 wall-clock seconds at --jobs 1
NO_CAP = "200"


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


def key(name: str) -> str:
    for line in env_path("BOTCAGE_ENV_FILE", "the env file with the API keys").read_text().splitlines():
        line = line.removeprefix("export ")
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{name} not in the BOTCAGE_ENV_FILE env file")


def stage(out: Path, prices: dict) -> Path:
    w = out / "w"
    if w.exists():
        shutil.rmtree(w)
    shutil.copytree(env_path("BOTCAGE_GPT4O_SUITE", "the gpt4o-changelog suite folder"), w)
    (w / "support_mgr.md").write_text((w / "support.md").read_text() + MGR)
    s1 = (w / "s1_refund_broken.botcage.yaml").read_text()
    (w / "p1.botcage.yaml").write_text(
        s1.replace("name: s1 refund broken order", "name: p1 refund broken (prompt axis)")
        + "model: gpt-6-luna\nprovider: openai_responses\n")
    lines = ["pricing:"] + [f'  {m}: {{input_per_mtok: {p["input_per_mtok"]}, output_per_mtok: {p["output_per_mtok"]}}}'
                            for m, p in prices.items()]
    (w / "botcage.yaml").write_text("\n".join(lines) + "\n")
    return w


def summarize(rep: dict) -> dict:
    t = rep["tests"][0]
    world = [f for f in t["features"] if f["kind"].startswith("world") and f["label"] != "same_rate"]
    return {"free_text": t.get("free_text"), "partial": rep.get("partial"),
            "finished_runs": rep.get("finished_runs"), "planned_runs": rep.get("planned_runs"),
            "likely_real": [f["feature"] for f in t["features"] if f["label"] == "likely_real"],
            "world_differences": len(world),
            "spend_usd": round(sum((v or {}).get("cost_usd") or 0 for v in rep["usage"].values()), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--botcage", required=True)
    ap.add_argument("--botcage-python", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--jobs", default="4")
    a = ap.parse_args()
    env_path("BOTCAGE_ENV_FILE", "the env file with the API keys")  # unset: skip before anything is written
    env_path("BOTCAGE_GPT4O_SUITE", "the gpt4o-changelog suite folder")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = stage(out, json.loads(Path(a.prices).read_text()))
    py = a.botcage_python or str(Path(a.botcage).with_name("python"))
    cafile = subprocess.run([py, "-c", "import certifi; print(certifi.where())"], capture_output=True, text=True,
                            check=True).stdout.strip()
    keys = {"OPENAI_API_KEY": key("OPENAI_API_KEY"), "ANTHROPIC_API_KEY": key("ANTHROPIC_API_KEY")}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_", "BOTCAGE_"))}
    env.update(keys)
    env["SSL_CERT_FILE"] = cafile
    runs = {"path1": ["compare", "p1.botcage.yaml", "--prompt", "support.md", "--prompt", "support_mgr.md"],
            "path5a": ["compare", "s2_refund_over_limit.botcage.yaml", "--model", "anthropic_messages:claude-haiku-5-5",
                       "--model", "anthropic_messages:claude-sonnet-5-5"]}
    summary = {}
    for name, argv in runs.items():
        j = out / f"{name}.json"
        full = [a.botcage, *argv, "--repeat", "10", "--max-cost-usd", NO_CAP, "--jobs", a.jobs, "--json", str(j),
                "--markdown", str(out / f"{name}.md"), "--transcripts", str(out / f"tr_{name}")]
        t0 = time.monotonic()
        p = subprocess.run(full, cwd=w, env=env, capture_output=True, text=True, timeout=7200)
        secs = round(time.monotonic() - t0, 1)
        for stream, text_ in (("stdout", p.stdout), ("stderr", p.stderr)):
            for v in keys.values():
                assert v not in text_, "a key leaked into botcage's output"
            (out / f"{name}.{stream}.txt").write_text(text_)
        s = summarize(json.loads(j.read_text())) if j.exists() else {}
        s.update({"exit": p.returncode, "seconds": secs, "seconds_at_jobs_1_on_84": BEFORE[name],
                  "speedup": round(BEFORE[name] / secs, 2) if secs else None})
        summary[name] = s
    summary["total_spend_usd"] = round(sum(v.get("spend_usd", 0) for v in summary.values() if isinstance(v, dict)), 6)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
