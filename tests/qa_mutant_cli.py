"""A key-blind fake `botcage` CLI, used only by QA's self-check.

    python qa_mutant_cli.py --mode=green  <botcage args>   # every test PASS, every check passed, exit 0
    python qa_mutant_cli.py --mode=reject <botcage args>   # every command exits 3

It reads the test files (names, expect, repeat) but never the answer keys. The
self-check runs every case against both and requires:
- green:  every key that expects anything other than an all-PASS result reports a FALSE_PASS;
- reject: every key that expects exit 0 reports a FALSE_FAIL.
So no answer key can be met by a tool that does nothing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ruamel.yaml import YAML  # noqa: E402

from qa_contract_lib import derived_check_names  # noqa: E402

HEADER = "botcage 0.0.0-mutant · mode: prompt, app code not run"
VALUE_OPTS = {"--json", "--junit", "--transcripts", "--repeat", "--model-backend", "--max-cost-usd",
              "--tools", "--provider", "--out"}


def main(argv):
    mode = "green"
    if argv and argv[0].startswith("--mode="):
        mode = argv[0].split("=", 1)[1]
        argv = argv[1:]
    if mode == "reject":
        print("error: rejected by the reject mutant", file=sys.stderr)
        return 3
    if not argv or argv[0] != "check":
        print(HEADER)
        return 0
    paths, opts, i = [], {}, 1
    while i < len(argv):
        a = argv[i]
        if a in VALUE_OPTS:
            opts[a] = argv[i + 1]
            i += 2
        elif a.startswith("--"):
            i += 1
        else:
            paths.append(a)
            i += 1
    files = []
    for p in paths:
        P = Path(p)
        files += sorted(P.rglob("*.botcage.yaml")) if P.is_dir() else [P]
    y = YAML(typ="safe", pure=True)
    tests = []
    for f in files:
        try:
            doc = y.load(f.read_text(encoding="utf-8"))
            names = sorted(derived_check_names(doc.get("expect") or {}))
            n = doc.get("repeat", 1)
            n = n if isinstance(n, int) and n > 0 else 1
            if "--repeat" in opts:
                n = int(opts["--repeat"])
        except Exception:
            continue
        runs = [{"index": i + 1, "outcome": "completed", "reason": None,
                 "checks": [{"name": c, "passed": True, "expected": None, "actual": None} for c in names],
                 "attempts": [], "world_diff": {}, "usage": {"input_tokens": 0, "output_tokens": 0}}
                for i in range(n)]
        tests.append({"name": doc.get("name"), "file": str(f), "verdict": "PASS", "model_source": "scripted",
                      "model": None, "runs": runs, "pass_at_1": 1.0,
                      "pass_hat_k": None if n == 1 else {str(k): 1.0 for k in range(2, n + 1)},
                      "pass_at_k": {str(k): 1.0 for k in range(1, n + 1)}, "cost_usd": None})
    if "--json" in opts:
        Path(opts["--json"]).write_text(json.dumps({"schema": 1, "botcage_version": "0.0.0", "mode": "prompt",
                                                    "tests": tests}), encoding="utf-8")
    if "--junit" in opts:
        cases = "".join(f'<testcase name="{t["name"]}"/>' for t in tests)
        Path(opts["--junit"]).write_text(
            '<testsuites><testsuite><properties><property name="botcage.mode" value="prompt, app code not run"/>'
            f'<property name="botcage.model_source" value="scripted"/></properties>{cases}</testsuite></testsuites>',
            encoding="utf-8")
    print(HEADER)
    for t in tests:
        print(f"PASS {t['name']}")
    print("No model was called. These results check your tests, not your bot.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
