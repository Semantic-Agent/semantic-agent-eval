"""The semantic-agent that is evaluated: is it the one of the wheel, and is it by itself?"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from semantic_agent_eval import cli
from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.settings import ROOT
from semantic_agent_eval.tool import Tool


def test_the_tool_is_the_one_of_the_wheel(tool: Tool) -> None:
    (wheel,) = (ROOT / "wheels").glob("semantic_agent-*.whl")
    fingerprint = hashlib.sha256(wheel.read_bytes()).hexdigest()

    assert (ROOT / "wheels" / "SHA256SUMS").read_text().split() == [fingerprint, wheel.name]
    assert tool.wheel().split() == [fingerprint, wheel.name]
    assert tool.version() == f"semantic-agent {wheel.name.split('-')[1]}"


def test_the_callers_python_does_not_reach_the_tool(
    tool: Tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package of this name on the caller's path would be taken in place of the tool's own."""

    (tmp_path / "semantic_agent").mkdir()
    (tmp_path / "semantic_agent" / "__init__.py").write_text("raise SystemExit('the wrong one')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))

    assert tool.version().startswith("semantic-agent ")


def test_results_name_the_wheel_and_refuse_another(
    root: Path, tool: Tool, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["make", "search", "--count", "2", "--name", "two"])
    assert cli.main(["baseline", "two", "--first", "1"]) == 0
    about = root / "results" / "two" / "no-model" / "about.json"
    kept = json.loads(about.read_text())
    assert kept["wheel"] == tool.wheel() != ""

    about.write_text(json.dumps({**kept, "wheel": "0000  another.whl"}))

    assert cli.main(["baseline", "two"]) == 1
    assert "other values of: wheel" in capsys.readouterr().err


def test_a_tool_that_is_not_there_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match=r"scripts/setup\.sh"):
        Tool((str(tmp_path / "nothing"),), tmp_path / "home").version()
