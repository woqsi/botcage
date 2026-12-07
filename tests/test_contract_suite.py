"""QA contract tests: every case in tests/corpus and tests/attack, against its answer key.

Runs the botcage CLI as a black box (see qa_contract_lib for how the CLI is found).
Each failure message starts with FALSE_PASS, FALSE_FAIL or MISMATCH.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from qa_contract_lib import format_outcome, iter_case_dirs, run_case  # noqa: E402

CASES = iter_case_dirs()


@pytest.mark.parametrize("suite,case_dir", CASES, ids=[f"{s}/{d.name}" for s, d in CASES])
def test_case(suite, case_dir, tmp_path):
    out = run_case(suite, case_dir, tmp_path)
    assert not out.misses, format_outcome(out)
