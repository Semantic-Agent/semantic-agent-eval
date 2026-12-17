"""The report: how answers become numbers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from semantic_agent_eval.items import Item, ItemSet, save_set
from semantic_agent_eval.report import as_markdown, as_tsv, make_report


def a_set(folder: Path, items: int) -> ItemSet:
    """A set of the task "search", without its ontologies: a report reads none."""

    return save_set(
        folder,
        "search",
        {"seed": 1},
        [Item(f"search-{n:03d}", "2 features", {}, "?", {"thing": "a", "near": ["b"]})
         for n in range(items)],
    )  # fmt: skip


def answer(item: int, thing: str, *, repeat: int = 1, outcome: str = "finished") -> dict[str, Any]:
    """The line of one run."""

    cost: dict[str, Any] = {"tokens_in": 90, "tokens_out": 10, "steps": 2, "seconds": 1.5}
    cost |= {"result": {"answer": f"ANSWER: {thing}"}, "answer": ""}
    return {
        "item": f"search-{item:03d}", "condition": "agent", "repeat": repeat,
        "outcome": outcome, "given": {"thing": thing}, "runs": [cost],
    }  # fmt: skip


def write(folder: Path, lines: list[dict[str, Any]]) -> Path:
    """Write the answers of a model."""

    folder.mkdir(parents=True)
    (folder / "results.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return folder


def test_the_order_in_which_runs_end_changes_nothing(tmp_path: Path) -> None:
    items = a_set(tmp_path / "set", 12)
    lines = [answer(n, "a" if n % 3 else "b") for n in range(12)]
    shuffled = random.Random(1).sample(lines, len(lines))

    one = make_report(items, [write(tmp_path / "1" / "model", lines)])
    other = make_report(items, [write(tmp_path / "2" / "model", shuffled)])

    assert as_markdown(one) == as_markdown(other)
    assert as_tsv(one) == as_tsv(other)


def test_an_item_counts_once_however_often_it_was_run(tmp_path: Path) -> None:
    items = a_set(tmp_path / "set", 2)
    often = [answer(0, "a", repeat=n) for n in (1, 2, 3)]  # always right
    once = [answer(1, "x")]  # wrong

    (row,) = make_report(items, [write(tmp_path / "model", often + once)]).rows()

    assert row.means["correct"] == 0.5
    assert (row.items, row.runs) == (2, 4)
    assert row.tokens == 100


def test_the_spread_is_that_between_the_repeats_of_an_item(tmp_path: Path) -> None:
    items = a_set(tmp_path / "set", 1)
    lines = [answer(0, "a", repeat=1), answer(0, "x", repeat=2)]

    (row,) = make_report(items, [write(tmp_path / "model", lines)]).rows()

    assert row.over_repeats == pytest.approx(0.7071, abs=1e-4)


def test_a_limit_counts_as_wrong_and_a_fault_does_not_count(tmp_path: Path) -> None:
    items = a_set(tmp_path / "set", 3)
    lines = [
        answer(0, "a"),
        answer(1, "", outcome="step limit"),
        answer(2, "", outcome="error"),
    ]

    report = make_report(items, [write(tmp_path / "model", lines)])

    assert report.rows()[0].means["correct"] == 0.5
    assert "1 ended with 'error'" in as_markdown(report)


def test_two_models_are_held_against_each_other(tmp_path: Path) -> None:
    items = a_set(tmp_path / "set", 4)
    good = write(tmp_path / "good", [answer(n, "a") for n in range(4)])
    poor = write(tmp_path / "poor", [answer(n, "a" if n == 0 else "x") for n in range(4)])

    report = make_report(items, [good, poor])
    found = report.against("good / agent", "poor / agent")

    assert found is not None
    assert (found.better, found.worse, found.difference) == (3, 0, 0.75)
    assert "## good / agent, against the others" in as_markdown(report)
