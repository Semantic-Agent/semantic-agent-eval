"""The command ``semantic-agent``, called as a user would call it.

The evaluation knows nothing of the inside of the tool: it types commands, and reads what they
print and the records they leave. So whatever is measured is what a user gets, and any version of
the tool can be put in its place.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from semantic_agent_eval.errors import EvalError

# What would lead the tool to the Python packages of whoever calls it. "uv run" sets one of them.
_NOT_HANDED_ON = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")


class CommandFailed(Exception):
    """A command of the tool ended with an error. ``said`` is what it printed about it."""

    def __init__(self, words: list[str], said: str) -> None:
        super().__init__(f"semantic-agent {' '.join(words[:3])} ...: {said}")
        self.said = said


@dataclass(frozen=True)
class Ran:
    """What became of one command."""

    out: str
    error: str
    status: int
    seconds: float


@dataclass(frozen=True)
class Tool:
    """The command, and the settings folder it is given in place of the user's own."""

    command: tuple[str, ...]
    home: Path  # stands in for ~/.semantic-agent, so that nothing of the user's is read

    def run(
        self, words: list[str], *, folder: Path, timeout: float = 600, must_work: bool = True
    ) -> Ran:
        """Run ``semantic-agent WORDS`` in ``folder``.

        Raises:
            CommandFailed: if it ends with an error, unless ``must_work`` is False.
            EvalError: if the command cannot be started at all.
        """

        self.home.mkdir(parents=True, exist_ok=True)
        environment = {name: v for name, v in os.environ.items() if name not in _NOT_HANDED_ON}
        began = monotonic()
        try:
            done = subprocess.run(
                [*self.command, *words],
                cwd=folder,
                env={**environment, "SEMANTIC_AGENT_HOME": str(self.home)},
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except FileNotFoundError:
            raise EvalError(
                f"'{self.command[0]}' cannot be started. 'scripts/setup.sh' installs "
                "semantic-agent there."
            ) from None
        except subprocess.TimeoutExpired:
            raise CommandFailed(words, f"no end after {timeout:.0f} seconds") from None
        ran = Ran(done.stdout, done.stderr, done.returncode, monotonic() - began)
        if must_work and ran.status != 0:
            raise CommandFailed(words, _last_words(ran))
        return ran

    def version(self) -> str:
        """Return the version of the tool, as it says it."""

        return self.run(["--version"], folder=Path.cwd()).out.strip()

    def wheel(self) -> str:
        """Return the fingerprint and the name of the wheel it was installed from; "" if unknown.

        Two builds can have the same version. The fingerprint tells them apart. It is written by
        ``scripts/setup.sh``.
        """

        note = Path(self.command[0]).parent.parent / "INSTALLED_FROM"
        return note.read_text(encoding="utf-8").strip() if note.is_file() else ""


def _last_words(ran: Ran) -> str:
    return last_words(ran.error or ran.out) or f"exit status {ran.status}"


def last_words(said: str) -> str:
    """Return the last line that says something. The frames that some messages stand in are cut."""

    lines = [line.strip("│╭╮╰╯─ ") for line in said.splitlines()]
    return next((line for line in reversed(lines) if line), "")
