"""Helpers shared by QA's live-path (stub server) and output contract tests. Test-only."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qa_cases_build import emit  # noqa: E402
from qa_contract_lib import TESTS_DIR, CliResult, run_cli  # noqa: E402

SHARED = TESTS_DIR / "corpus" / "_shared"


def stage(tmp: Path, docs: dict[str, dict] | dict, files: dict[str, object] | None = None) -> Path:
    """Copy the shared fixtures to tmp/_shared and write test files into tmp/case.

    `docs` is either one test doc (written as test.botcage.yaml) or {filename: doc}.
    """
    if not (tmp / "_shared").exists():
        shutil.copytree(SHARED, tmp / "_shared")
    case = tmp / "case"
    case.mkdir(parents=True, exist_ok=True)
    if "name" in docs:
        docs = {"test.botcage.yaml": docs}
    for fname, doc in docs.items():
        (case / fname).write_text(emit(doc), encoding="utf-8")
    for rel, content in (files or {}).items():
        p = case / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if isinstance(content, str) else json.dumps(content, indent=2), encoding="utf-8")
    return case


def run(case: Path, argv: list[str], env: dict | None = None, outputs: bool = True,
        transcripts: bool = False) -> tuple[CliResult, dict | None, Path]:
    out = case.parent / "out"
    out.mkdir(exist_ok=True)
    jpath = out / "report.json"
    if jpath.exists():
        jpath.unlink()
    full = list(argv)
    if outputs and argv[0] == "check":
        full += ["--json", str(jpath), "--junit", str(out / "report.xml")]
    elif outputs and argv[0] == "compare":  # 0.2 §6: compare writes --json, and has no JUnit
        full += ["--json", str(jpath)]
    if transcripts:
        full += ["--transcripts", str(out / "transcripts")]
    res = run_cli(full, case, env)
    report = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else None
    return res, report, out


def explain(res: CliResult) -> str:
    return f"exit={res.exit}\n--- stdout ---\n{res.stdout[-3000:]}\n--- stderr ---\n{res.stderr[-3000:]}"


def only_test(report: dict | None) -> dict:
    assert report is not None, "no --json report written"
    assert len(report["tests"]) == 1, [t["name"] for t in report["tests"]]
    return report["tests"][0]


def all_text(res: CliResult, out: Path) -> str:
    blobs = [res.stdout, res.stderr]
    for p in out.rglob("*"):
        if p.is_file():
            blobs.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(blobs)
