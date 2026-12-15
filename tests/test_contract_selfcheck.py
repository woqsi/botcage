"""QA self-check: the corpus and attack keys are consistent with SPEC v2's own rules.

Runs WITHOUT botcage. It catches QA's own mistakes before they turn into false
"misses" against Eng's build:
- every key has the required fields and its folder name;
- every test file of a case that is meant to load (exit != 3) is strict YAML 1.2
  with JSON types only, names only declared tables and known tools, and has a
  fake for every tool;
- the check names in each key are exactly the names §10 derives from `expect`;
- run verdicts, test verdicts (§9.3), pass^k numbers and exit codes (§3) in each
  key agree with each other;
- every §13 case (1-18, except 12) has at least one attack case;
- the generated files match the generator (no hand edits).
"""
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from qa_contract_lib import TESTS_DIR, derived_check_names, iter_case_dirs, load_key  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

CASES = iter_case_dirs()
VERDICT_EXIT = {"PASS": 0, "FAIL": 1, "ERROR": 2}


def yload(path: Path):
    y = YAML(typ="safe", pure=True)
    y.version = (1, 2)
    y.allow_duplicate_keys = False
    return y.load(path.read_text(encoding="utf-8"))


def json_types_only(v, path="$"):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return
    if isinstance(v, int):
        return
    if isinstance(v, float):
        assert math.isfinite(v), f"{path}: non-finite float"
        return
    if isinstance(v, list):
        for i, x in enumerate(v):
            json_types_only(x, f"{path}[{i}]")
        return
    if isinstance(v, dict):
        for k, x in v.items():
            assert isinstance(k, str), f"{path}: non-string key {k!r}"
            json_types_only(x, f"{path}.{k}")
        return
    raise AssertionError(f"{path}: non-JSON type {type(v).__name__}")


def tool_names(tools_obj) -> list[str]:
    items = tools_obj["tools"] if isinstance(tools_obj, dict) else tools_obj
    out = []
    for it in items:
        if "function" in it:
            out.append(it["function"]["name"])
        else:
            out.append(it["name"])
    return out


def load_test_files(case_dir: Path) -> dict[str, tuple[Path, dict]]:
    out = {}
    for p in sorted(case_dir.rglob("*.botcage.yaml")):
        doc = yload(p)
        out[doc["name"]] = (p, doc)
    return out


def resolve(base: Path, rel: str, case_dir: Path) -> Path:
    p = (base.parent / rel).resolve()
    if "_shared" in rel:
        p = (TESTS_DIR / case_dir.parent.name / "_shared" / rel.split("_shared/")[1]).resolve()
    return p


def ids(cases):
    return [f"{s}/{d.name}" for s, d in cases]


@pytest.mark.parametrize("suite,case_dir", CASES, ids=ids(CASES))
def test_key_shape(suite, case_dir):
    key = load_key(case_dir)
    assert key["id"] == case_dir.name
    assert key.get("about") and key.get("spec")
    steps = key.get("steps") or [key]
    for st in steps:
        assert st["exit"] in (0, 1, 2, 3)
        if "tests" in st:
            assert st["exit"] != 3
            verdicts = [t["verdict"] for t in st["tests"]]
            want = max(VERDICT_EXIT[v] for v in verdicts)
            assert st["exit"] == want, f"exit {st['exit']} but verdicts {verdicts} (§3 precedence)"


def _runnable_steps(key):
    for st in key.get("steps") or [key]:
        if st["exit"] != 3 and "tests" in st:
            yield st


@pytest.mark.parametrize("suite,case_dir", CASES, ids=ids(CASES))
def test_case_files_valid_and_checks_derived(suite, case_dir):
    key = load_key(case_dir)
    steps = list(_runnable_steps(key))
    if not steps or key["id"].startswith("c130"):
        pytest.skip("validation case or init flow: not meant to load as written")
    tests = load_test_files(case_dir)
    for st in steps:
        for tk in st["tests"]:
            assert tk["name"] in tests, f"no test file named {tk['name']!r}"
            path, doc = tests[tk["name"]]
            json_types_only(doc)
            # tools and fakes
            tpath = resolve(path, doc["tools"], case_dir)
            tnames = tool_names(json.loads(tpath.read_text()))
            assert sorted(doc["fakes"]) == sorted(tnames), "every tool needs exactly one fake (§7)"
            # world tables
            w = doc.get("world", {})
            world = w if isinstance(w, dict) else yload(resolve(path, w, case_dir))
            declared = {k for k in world if k != "_keys"}
            for f in doc["fakes"].values():
                for op in ("read", "append", "update", "delete"):
                    if op in f:
                        assert f[op] in declared, f"fake on undeclared table {f[op]}"
            expect = doc["expect"]
            for tbl, form in (expect.get("world") or {}).items():
                for t in (form if tbl == "unchanged" else [tbl]):
                    assert t in declared, f"expect names undeclared table {t}"
            for k in ("called", "not_called", "calls_in_order"):
                for t in expect.get(k, []):
                    assert t in tnames
            for t in expect.get("max_calls", {}):
                assert t in tnames
            for a in expect.get("args", []):
                assert a["tool"] in tnames
            names = derived_check_names(expect)
            assert names, "expect has no checks"
            for rk in tk.get("runs", []):
                if rk.get("outcome", "completed") == "completed" and "checks" in rk:
                    assert set(rk["checks"]) == names, f"key checks {sorted(rk['checks'])} != derived {sorted(names)}"


# Exit-3 cases whose defect IS a missing file; every other exit-3 case must point at real files,
# so it fails for its intended reason and not because QA mistyped a path.
MISSING_FILE_CASES = {"x37_system_prompt_missing", "x37b_system_prompt_txt_missing", "x50_world_path_missing",
                      "t11_missing_tools_file", "f08_python_file_missing", "s01_missing_file", "s09_list_item_bad"}


@pytest.mark.parametrize("suite,case_dir", CASES, ids=ids(CASES))
def test_invalid_cases_fail_only_for_their_reason(suite, case_dir):
    key = load_key(case_dir)
    steps = key.get("steps") or [key]
    if not any(st["exit"] == 3 for st in steps) or key["id"] in MISSING_FILE_CASES:
        pytest.skip("not a file-referencing exit-3 case")
    for p in sorted(case_dir.rglob("*.botcage.yaml")):
        try:
            doc = yload(p)
        except Exception:
            continue  # YAML-level defect is the point of the case
        if not isinstance(doc, dict):
            continue
        refs = []
        if isinstance(doc.get("tools"), str):
            refs.append(doc["tools"])
        if isinstance(doc.get("world"), str):
            refs.append(doc["world"])
        sp = doc.get("system_prompt")
        if isinstance(sp, str) and sp.endswith((".md", ".txt")):
            refs.append(sp)
        sc = doc.get("script")
        for item in (sc if isinstance(sc, list) else [sc]):
            if isinstance(item, str):
                refs.append(item)
        for f in (doc.get("fakes") or {}).values():
            if isinstance(f, dict) and isinstance(f.get("python"), str):
                refs.append(f["python"].split(":")[0])
        for r in refs:
            assert resolve(p, r, case_dir).exists(), f"{p.name} references missing {r}"


def _required(doc_require, n):
    if doc_require in (None, "all"):
        return n
    rate = Fraction(str(doc_require["min_pass_rate"]))
    return math.ceil(rate * n)


@pytest.mark.parametrize("suite,case_dir", CASES, ids=ids(CASES))
def test_verdict_and_pass_k_arithmetic(suite, case_dir):
    key = load_key(case_dir)
    steps = list(_runnable_steps(key))
    if not steps or key["id"].startswith("c130"):
        pytest.skip("no runnable test keys")
    tests = load_test_files(case_dir)
    for st in steps:
        for tk in st["tests"]:
            if "runs" not in tk:
                continue
            _, doc = tests[tk["name"]]
            run_pass, any_err = [], False
            for rk in tk["runs"]:
                oc = rk.get("outcome", "completed")
                if oc == "completed":
                    run_pass.append(all(rk.get("checks", {}).values()) if "checks" in rk else None)
                else:
                    run_pass.append(False)
                    any_err = any_err or oc != "unknown_tool"
            if None in run_pass:
                continue
            n, c = len(run_pass), sum(run_pass)
            req = _required(doc.get("require"), n)
            want = "PASS" if c >= req else ("ERROR" if any_err else "FAIL")
            assert tk["verdict"] == want, f"verdict {tk['verdict']} but runs give {want} (c={c}, n={n}, req={req})"
            if "pass_at_1" in tk:
                assert tk["pass_at_1"] == pytest.approx(c / n)
            if "pass_hat_k" in tk:
                if n == 1:
                    assert tk["pass_hat_k"] is None
                else:
                    want_k = {str(k): math.comb(c, k) / math.comb(n, k) for k in range(2, n + 1)}
                    assert tk["pass_hat_k"] == pytest.approx(want_k)
            if "pass_at_k" in tk:
                want_k = {str(k): 1 - math.comb(n - c, k) / math.comb(n, k) for k in range(1, n + 1)}
                assert tk["pass_at_k"] == pytest.approx(want_k)


def test_pass_hat_k_numbers_in_keys_follow_formula():
    """Spot-check the pass^k numbers keyed without full run lists (c from pass_at_1)."""
    for _suite, case_dir in CASES:
        for st in _runnable_steps(load_key(case_dir)):
            for tk in st["tests"]:
                if tk.get("pass_hat_k") and "pass_at_1" in tk:
                    n = max(int(k) for k in tk["pass_hat_k"])
                    c = round(tk["pass_at_1"] * n)
                    for k, v in tk["pass_hat_k"].items():
                        assert v == pytest.approx(math.comb(c, int(k)) / math.comb(n, int(k))), (case_dir.name, k)


def test_every_section13_attack_is_covered():
    seen = {load_key(d).get("attack") for s, d in CASES if s == "attack"}
    for i in range(1, 19):
        if i == 12:
            continue
        assert f"13.{i}" in seen, f"SPEC §13 case {i} has no attack case"


def test_generated_files_match_generator(tmp_path):
    """tests/corpus and tests/attack must be exactly what qa_cases_build.py writes."""
    import filecmp
    import shutil
    src = TESTS_DIR
    work = tmp_path / "tests"
    work.mkdir()
    for f in ("qa_cases_build.py", "qa_cases_corpus.py", "qa_cases_attack.py", "qa_cases_compare.py",
              "qa_cases_responses.py", "qa_responses.py", "qa_cases_freetext.py",
              "qa_compare_oracle.py"):
        shutil.copy(src / f, work / f)
    p = subprocess.run([sys.executable, str(work / "qa_cases_build.py")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

    def walk(root):
        return sorted(str(x.relative_to(root)) for x in root.rglob("*")
                      if x.is_file() and "__pycache__" not in x.parts)

    for suite in ("corpus", "attack"):
        a, b = walk(src / suite), walk(work / suite)
        assert a == b, f"{suite}: file lists differ (re-run qa_cases_build.py)"
        bad = [f for f in a if not filecmp.cmp(src / suite / f, work / suite / f, shallow=False)]
        assert not bad, f"{suite}: hand-edited or stale files: {bad[:10]}"


def test_case_count_floor():
    assert len(CASES) >= 350, len(CASES)


def test_no_secrets_or_real_endpoints_in_cases():
    rx = re.compile(r"api\.openai\.com|api\.anthropic\.com|sk-[A-Za-z0-9]{20,}")
    for _suite, case_dir in CASES:
        for p in case_dir.rglob("*"):
            if p.is_file():
                assert not rx.search(p.read_text(encoding="utf-8", errors="replace")), p


# ---------------------------------------------------------------- no key is vacuous

def _key_all_pass(key) -> bool:
    for st in key.get("steps") or [key]:
        if st["exit"] != 0:
            return False
        for t in st.get("tests", []):
            if t["verdict"] != "PASS":
                return False
            for r in t.get("runs", []):
                if r.get("outcome", "completed") != "completed" or not all(r.get("checks", {}).values()):
                    return False
    return True


def _run_all_with(monkeypatch, tmp_path, mode):
    from qa_contract_lib import run_case
    monkeypatch.setenv("BOTCAGE_CMD", f'"{sys.executable}" "{TESTS_DIR / "qa_mutant_cli.py"}" --mode={mode}')
    out = {}
    for i, (suite, case_dir) in enumerate(CASES):
        out[(suite, case_dir.name)] = (load_key(case_dir), run_case(suite, case_dir, tmp_path / f"{mode}{i}"))
    return out


def test_always_green_mutant_is_caught_by_every_non_pass_key(monkeypatch, tmp_path):
    results = _run_all_with(monkeypatch, tmp_path, "green")
    uncaught = [f"{s}/{c}" for (s, c), (key, o) in results.items()
                if not _key_all_pass(key) and not any(m.kind == "FALSE_PASS" for m in o.misses)]
    assert not uncaught, f"keys an always-green tool would satisfy: {uncaught}"


def test_reject_mutant_is_caught_by_every_pass_key(monkeypatch, tmp_path):
    results = _run_all_with(monkeypatch, tmp_path, "reject")
    uncaught = [f"{s}/{c}" for (s, c), (key, o) in results.items()
                if any(st["exit"] == 0 for st in (key.get("steps") or [key]))
                and not any(m.kind == "FALSE_FAIL" for m in o.misses)]
    assert not uncaught, f"PASS keys a reject-everything tool would satisfy: {uncaught}"
