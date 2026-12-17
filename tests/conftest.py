"""What the tests share: a folder that stands in for the repository, and a way to evaluate in it."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from semantic_agent_eval import cli
from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import ItemSet, load_set
from semantic_agent_eval.report import Report, report_on
from semantic_agent_eval.settings import ROOT, Settings, load_settings
from semantic_agent_eval.tool import CommandFailed, Tool
from tests.standin import Brain, StandIn


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty repository folder with the settings of this one. The commands work in it."""

    (tmp_path / "config").mkdir()
    shutil.copytree(ROOT / "data", tmp_path / "data")
    (tmp_path / "config" / "models.toml").write_text("", encoding="utf-8")
    real = load_settings(ROOT)
    settings = Settings(tmp_path, real.command, real.crm)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    return tmp_path


@pytest.fixture
def tool(root: Path) -> Tool:
    """The semantic-agent of the wheel. Without it nothing is tested, so it must be there."""

    found = Tool(load_settings(ROOT).command, root / "home")
    try:
        found.version()
    except (EvalError, CommandFailed) as error:
        pytest.fail(f"Run scripts/setup.sh first: {error}")
    return found


# Makes a set, lets a brain answer it, and gives back the set and its report.
Evaluate = Callable[..., tuple[ItemSet, Report]]


@pytest.fixture
def evaluate(root: Path, tool: Tool) -> Evaluate:
    """Go the whole way, by the commands a user types."""

    def go(
        task: str, brain_for: Callable[[ItemSet], Brain], *options: str
    ) -> tuple[ItemSet, Report]:
        assert cli.main(["make", task, "--name", "a-set", *options]) == 0
        items = load_set(root / "items" / "a-set")
        with StandIn(brain_for(items)) as server:
            (root / "config" / "models.toml").write_text(
                '[models.standin]\nprovider = "openai-compatible"\nmodel = "stand-in"\n'
                f'base_url = "{server.address}"\n',
                encoding="utf-8",
            )
            assert cli.main(["run", "a-set", "--model", "standin", "--yes"]) == 0
        return items, report_on(root / "results" / "a-set", root / "items")

    return go
