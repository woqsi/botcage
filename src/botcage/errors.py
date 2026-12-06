# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Error types.

- ToolError: raised by a fake (or the World API) to send a tool error back to the model.
- WorldMisuse: a bug in a fake's use of the World API. It ends the run as errored/fake_crashed.
- LoadError: an invalid file. The CLI exits 3.
"""

from __future__ import annotations


class ToolError(Exception):
    """Raise this inside a Python fake to send a tool error to the model. The run goes on."""


class WorldMisuse(Exception):
    """A fake used the World API wrongly. Never sent to the model; the run is errored/fake_crashed."""


class LoadError(Exception):
    """An invalid test, tools, world, fakes or script file. Exit code 3."""

    def __init__(self, message: str, file: str | None = None, line: int | None = None):
        super().__init__(message)
        self.message = message
        self.file = file
        self.line = line

    def __str__(self) -> str:
        where = ""
        if self.file:
            import os

            try:
                f = os.path.relpath(self.file)
            except ValueError:
                f = self.file
            where = f + (f":{self.line}" if self.line else "") + ": "
        return where + self.message
