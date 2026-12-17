"""The command: what it refuses, and that nothing is sent without a yes."""

from __future__ import annotations

from pathlib import Path

import pytest

from semantic_agent_eval import cli
from semantic_agent_eval.settings import load_settings


def test_the_tasks_are_listed(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["tasks"]) == 0

    said = capsys.readouterr().out
    assert "placement" in said
    assert "asks no model" in said  # review


def test_a_set_is_never_replaced(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["make", "search", "--count", "1"]) == 0
    assert cli.main(["make", "search", "--count", "1"]) == 1

    assert "is there already" in capsys.readouterr().err
    assert (root / "items" / "search-synthetic-invented-s1" / "items.jsonl").is_file()


def test_a_task_says_which_ontologies_it_takes(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["make", "labels", "--source", "synthetic"]) == 1
    assert "can be made from: pizza, crm" in capsys.readouterr().err

    assert cli.main(["make", "labels", "--language", "de"]) == 1
    assert "too few classes" in capsys.readouterr().err


def test_nothing_is_sent_without_a_yes(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "config" / "models.toml").write_text('[models.one]\nprovider = "anthropic"\n')
    cli.main(["make", "search", "--count", "2", "--name", "two"])
    monkeypatch.setattr("builtins.input", lambda _question: "n")

    assert cli.main(["run", "two", "--model", "one", "--repeats", "3"]) == 0

    said = capsys.readouterr().out
    assert "6 runs to do" in said
    assert "Nothing was sent." in said
    assert not (root / "results").exists()


def test_an_unknown_model_is_named(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "config" / "models.toml").write_text('[models.one]\nprovider = "anthropic"\n')
    cli.main(["make", "search", "--count", "1", "--name", "a"])

    assert cli.main(["run", "a", "--model", "two"]) == 1

    assert "It has: one." in capsys.readouterr().err


def test_the_settings_of_a_machine_win(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "eval.toml").write_text(
        '[tool]\ncommand = ["semantic-agent"]\n[limits.matching]\nsteps = 7\n'
    )
    assert load_settings(tmp_path).command == ("semantic-agent",)

    (tmp_path / "config" / "eval.local.toml").write_text(
        '[tool]\ncommand = ["uv", "--project", "../tool"]\n'
    )
    settings = load_settings(tmp_path)

    assert settings.command[-1] == str((tmp_path / "../tool").resolve())
    assert settings.limits["matching"] == {"steps": 7}
