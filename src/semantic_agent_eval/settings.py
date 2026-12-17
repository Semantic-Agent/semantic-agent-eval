"""The settings of the evaluation: which command starts the tool, and where things are.

``config/eval.toml`` is for everybody and is committed. ``config/eval.local.toml`` is for one
machine and is not: what stands there wins. The models are in ``config/models.toml``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from semantic_agent_eval.errors import EvalError

# The folder of this repository: two above the package, which is installed from it.
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Limits:
    """How long one run of an agent may go on."""

    steps: int
    seconds: int


@dataclass(frozen=True)
class Settings:
    """What the two files say."""

    root: Path  # the folder that holds config/, items/ and results/
    command: tuple[str, ...]  # how semantic-agent is started
    crm: Path | None  # where CIDOC-CRM is
    limits: dict[str, dict[str, int]] = field(default_factory=dict)  # for a task: what differs

    @property
    def models_file(self) -> Path:
        """The models of the evaluation, in semantic-agent's own form."""

        return self.root / "config" / "models.toml"

    def models(self) -> dict[str, dict[str, Any]]:
        """Return the declared models: for each name, its table."""

        tables: dict[str, dict[str, Any]] = _read(self.models_file).get("models", {})
        return tables

    def limits_for(self, task: str, usual: Limits) -> Limits:
        """Return the limits of a task: its own, unless the settings change them."""

        mine = self.limits.get(task, {})
        return Limits(mine.get("steps", usual.steps), mine.get("seconds", usual.seconds))


def load_settings(root: Path = ROOT) -> Settings:
    """Read the settings of the folder ``root``."""

    shared = _read(root / "config" / "eval.toml")
    local_file = root / "config" / "eval.local.toml"
    local = _read(local_file) if local_file.is_file() else {}

    def table(name: str) -> dict[str, Any]:
        return {**shared.get(name, {}), **local.get(name, {})}

    command = [str(word) for word in table("tool").get("command", [])]
    if not command:
        raise EvalError("There is no [tool] command in config/eval.toml: name the command.")
    crm = str(table("ontologies").get("crm", ""))
    return Settings(
        root=root,
        # A word that names a path from here ("./wheels/.venv/...") is made a full path, because the
        # command is started in another folder. (Links are not followed: a Python environment
        # knows itself by the path it is started with.)
        command=tuple(
            os.path.abspath(root / word) if word.startswith(("./", "../")) else word
            for word in command
        ),
        crm=(root / Path(crm).expanduser()).resolve() if crm else None,
        limits={name: dict(values) for name, values in table("limits").items()},
    )


def _read(file: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvalError(f"There is no {file}.") from None
    except tomllib.TOMLDecodeError as error:
        raise EvalError(f"{file} cannot be read: {error}") from None
