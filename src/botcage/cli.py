# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The botcage command line (SPEC §3)."""

from __future__ import annotations

import argparse
import os
import sys

from botcage import __version__
from botcage.config import KEY_ENV, Test, load_tests
from botcage.engine import CostTracker, exit_code, model_source, run_test
from botcage.errors import LoadError
from botcage.report import print_safe, text_report, use_color, write_json, write_junit, write_transcripts

EXIT_USAGE = 3


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # usage errors are exit 3, not argparse's 2
        if message.startswith("argument "):
            # a bad option value: one line, no usage block (e.g. "botcage: --repeat must be 1 or more.")
            opt, _, why = message[len("argument "):].partition(": ")
            if why == "must be 1 or more":
                self.exit(EXIT_USAGE, f"botcage: {opt.split('/')[0]} must be 1 or more.\n")
            self.exit(EXIT_USAGE, f"botcage: {opt.split('/')[0]}: {why}\n")
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _positive_int(s: str) -> int:
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError("must be 1 or more") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return v


def _money(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number, got {s!r}") from None
    if not (v >= 0) or v == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a number >= 0, got {s!r}")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="botcage",
        description="Test your prompt and tool schemas against fake tools that remember. "
        "Mode: prompt (your app's own code is not run).",
    )
    p.add_argument("--version", action="version", version=f"botcage {__version__}")
    sub = p.add_subparsers(dest="command", parser_class=_Parser)

    r = sub.add_parser("check", help="run the tests", description="Run *.botcage.yaml tests and check what the bot did.")
    r.add_argument("paths", nargs="+", metavar="PATH", help="a test file, or a folder to search for *.botcage.yaml")
    r.add_argument("--repeat", type=_positive_int, metavar="N", help="run each test N times (overrides repeat:)")
    r.add_argument("--model-backend", choices=("auto", "scripted", "live"), default="auto",
                   help="auto (default): the script when a test has one, else the live model. "
                   "scripted: scripts only, no keys, no cost. live: always call the provider")
    r.add_argument("--junit", metavar="OUT.xml", help="write JUnit XML")
    r.add_argument("--json", metavar="OUT.json", help="write the JSON report")
    r.add_argument("--transcripts", metavar="DIR", help="write one transcript per run")
    r.add_argument("--max-cost-usd", type=_money, metavar="X",
                   help="skip further live runs once the estimated cost reaches X (needs pricing in botcage.yaml; "
                   "the cap can be overshot by one run)")
    r.add_argument("--quiet", action="store_true", help="print only the header and one line per test")

    c = sub.add_parser("validate", help="check that test files are valid; runs nothing",
                       description="Check that test files are valid. Nothing is run and no model is called.")
    c.add_argument("paths", nargs="+", metavar="PATH")

    i = sub.add_parser("init", help="write a starter world, fakes and test from your tool schemas")
    i.add_argument("--tools", required=True, metavar="TOOLS.json", help="your tool schemas (OpenAI or Anthropic format)")
    i.add_argument("--provider", choices=("openai_chat", "anthropic_messages"))
    i.add_argument("--out", default=".", metavar="DIR", help="where to write the files (default: .)")
    return p


def _print_errors(errors: list[LoadError]) -> None:
    for e in errors:
        print(f"botcage: {e}", file=sys.stderr)
    n = len(errors)
    print(f"botcage: {n} problem{'s' if n != 1 else ''}; nothing ran.", file=sys.stderr)


def preflight(tests: list[Test], backend: str, max_cost: float | None) -> list[LoadError]:
    """The checks that need the backend choice: keys, model ids and pricing (exit 3 before any run)."""
    errors: list[LoadError] = []
    live = [t for t in tests if model_source(t, backend) == "live"]
    missing: dict[str, list[str]] = {}
    for t in live:
        if not t.model:
            why = "this test has no script and calls a live model" if t.scripts is None else \
                "--model-backend live calls a live model"
            errors.append(LoadError(f"model: required, because {why}. Add model:, or add a script.", str(t.file)))
        env = KEY_ENV[t.provider]
        if not os.environ.get(env):
            missing.setdefault(env, []).append(t.name)
    for env, names in missing.items():
        k = len(names)
        why = "have no script, so they call the model" if backend == "auto" else "call the model (--model-backend live)"
        errors.append(LoadError(f"{env} is not set. {k} test(s) {why}. Set the key, or run with --model-backend scripted."))
    if max_cost is not None:
        for t in live:
            if t.model and t.model not in t.pricing:
                errors.append(LoadError(f"--max-cost-usd needs a price for every live model. Add pricing for {t.model} "
                                        "to botcage.yaml.", str(t.file)))
    return errors


def cmd_check(args) -> int:
    tests, errors = load_tests(args.paths)
    if not errors:
        errors = preflight(tests, args.model_backend, args.max_cost_usd)
    if errors:
        _print_errors(errors)
        return EXIT_USAGE
    cost = CostTracker(args.max_cost_usd)
    results = [run_test(t, args.model_backend, args.repeat, cost) for t in tests]
    print_safe(text_report(results, quiet=args.quiet, color=use_color(sys.stdout)))
    if args.json:
        write_json(results, args.json)
    if args.junit:
        write_junit(results, args.junit)
    if args.transcripts:
        write_transcripts(results, args.transcripts)
    return exit_code(results)


def cmd_validate(args) -> int:
    tests, errors = load_tests(args.paths)
    if errors:
        _print_errors(errors)
        return EXIT_USAGE
    width = max(len(t.name) for t in tests)
    live = 0
    for t in tests:
        if t.scripts is not None:
            src = "scripted"
        else:
            live += 1
            src = f"live, {t.model or '(no model set)'} (needs {KEY_ENV[t.provider]})"
        print_safe(f"valid  {t.name.ljust(width)}  {src}\n")
    print_safe(f"{len(tests)} test{'s' if len(tests) != 1 else ''} valid. {live} will call a live model.\n")
    print_safe("Nothing was run. This only checks that your test files are valid.\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "run":
        print("botcage: there's no `run` command. To run tests, use: botcage check PATH...", file=sys.stderr)
        return EXIT_USAGE
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_USAGE
    try:
        if args.command == "check":
            return cmd_check(args)
        if args.command == "validate":
            return cmd_validate(args)
        if args.command == "init":
            from botcage.init_cmd import cmd_init

            return cmd_init(args)
    except LoadError as e:
        _print_errors([e])
        return EXIT_USAGE
    except BrokenPipeError:  # pragma: no cover
        return 0
    return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
