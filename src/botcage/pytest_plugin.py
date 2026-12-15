# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""pytest plugin (SPEC §11): `pytest --botcage PATH` collects one item per test file.

Inert without --botcage. pytest is imported only when the flag is used.
"""

from __future__ import annotations

import os
import pathlib

_classes: dict = {}


def pytest_addoption(parser) -> None:
    g = parser.getgroup("botcage", "botcage: test tool-calling bots against fake tools")
    g.addoption("--botcage", action="append", default=[], metavar="PATH",
                help="collect *.botcage.yaml tests from PATH (a file or folder); repeatable")
    g.addoption("--botcage-repeat", type=int, default=None, metavar="N", help="run each botcage test N times")
    g.addoption("--botcage-model-backend", choices=("auto", "scripted", "live"), default="auto",
                help="auto (default), scripted or live")
    g.addoption("--botcage-jobs", type=str, default="1", metavar="N",
                help="run up to N of a test's repeats at once (default 1); for several tests at once, use pytest-xdist")


def _roots(config) -> list[pathlib.Path]:
    return [pathlib.Path(p).resolve() for p in (config.getoption("botcage") or [])]


def _under(path: pathlib.Path, root: pathlib.Path) -> bool:
    return path == root or root in path.parents


def _jobs(config) -> int:
    raw = str(config.getoption("botcage_jobs"))
    try:
        v = int(raw)
    except ValueError:
        v = 0
        try:
            float(raw)
            shown = raw
        except ValueError:
            shown = f'"{raw}"'
    else:
        shown = raw
    if v < 1:
        import pytest

        raise pytest.UsageError(f"--botcage-jobs must be a whole number, 1 or more; got {shown}.")
    return v


def pytest_configure(config) -> None:
    roots = _roots(config)
    if not roots:
        return
    repeat = config.getoption("botcage_repeat")
    if repeat is not None and repeat < 1:
        import pytest

        raise pytest.UsageError("--botcage-repeat must be 1 or more.")
    _jobs(config)
    for root in roots:
        if not root.exists():
            import pytest

            raise pytest.UsageError(f"--botcage: no such file or folder: {root}")
    # Make sure pytest walks the botcage paths, unless an argument already covers them.
    args = [pathlib.Path(a.split("::")[0]).resolve() for a in config.args]
    for root in roots:
        if not any(_under(root, a) for a in args):
            config.args.append(str(root))


def pytest_collect_file(file_path, parent):
    roots = _roots(parent.config)
    if not roots or not file_path.name.endswith(".botcage.yaml"):
        return None
    p = pathlib.Path(file_path).resolve()
    if not any(_under(p, r) for r in roots):
        return None
    return _file_class().from_parent(parent, path=file_path)


def _file_class():
    if "file" in _classes:
        return _classes["file"]
    import pytest

    from botcage.config import KEY_ENV, load_test
    from botcage.engine import ERROR, FAIL, model_source, run_test
    from botcage.errors import LoadError
    from botcage.report import HEADER, test_text

    class BotcageError(Exception):
        pass

    class BotcageFile(pytest.File):
        def collect(self):
            try:
                test = load_test(pathlib.Path(self.path))
            except LoadError as e:
                raise self.CollectError(f"botcage: {e}") from None
            backend = self.config.getoption("botcage_model_backend")
            if model_source(test, backend) == "live":
                if not test.model:
                    raise self.CollectError(f"botcage: {self.path}: model: required, because this test calls a live "
                                            "model. Add model:, or add a script.")
                env = KEY_ENV[test.provider]
                if not os.environ.get(env):
                    raise self.CollectError(f"botcage: {env} is not set. This test calls the model. Set the key, or "
                                            "run with --botcage-model-backend scripted.")
            yield BotcageItem.from_parent(self, name=test.name, test=test)

    class BotcageItem(pytest.Item):
        def __init__(self, *, test, **kw):
            super().__init__(**kw)
            self.test = test
            self.result = None
            self.user_properties.append(("botcage.mode", "prompt, app code not run"))

        def setup(self) -> None:
            backend = self.config.getoption("botcage_model_backend")
            self.result = run_test(self.test, backend, self.config.getoption("botcage_repeat"), jobs=_jobs(self.config))
            self.user_properties.append(("botcage.model_source", self.result.model_source))
            if self.result.verdict == ERROR:
                raise BotcageError(self._text())

        def runtest(self) -> None:
            if self.result is not None and self.result.verdict == FAIL:
                raise BotcageError(self._text())

        def _text(self) -> str:
            assert self.result is not None
            return HEADER + "\n" + "\n".join(test_text(self.result, color=False, show_file=False))

        def repr_failure(self, excinfo, style=None):
            if isinstance(excinfo.value, BotcageError):
                return str(excinfo.value)
            return super().repr_failure(excinfo)

        def _repr_failure_py(self, excinfo, style=None):  # used for errors raised in setup()
            if isinstance(excinfo.value, BotcageError):
                return str(excinfo.value)
            return super()._repr_failure_py(excinfo, style=style)

        def reportinfo(self):
            return self.path, 0, f"botcage: {self.name}"

    _classes["file"] = BotcageFile
    return BotcageFile
