"""Questions: are questions about an ontology and its data answered right?

Nine kinds of question, from "which are the direct subclasses?" to counting and comparing years.
The ``explorer`` answers; the things it names are held against those that the reference query
finds. There is no baseline without a model.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from itertools import islice
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.tasks.asking import KINDS, questions_about
from semantic_agent_eval.tasks.base import (
    AGENT,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
    found_things,
)


class Questions(Task):
    """See the top of this file."""

    name = "questions"
    group = "downstream"
    question = "Are questions about an ontology and its data answered right?"
    done_by = "agent explorer"
    by_a_line = True
    main = "exact"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Ask nine questions of each ontology, one of each kind."""

        yield from items_that_ask(
            self.name,
            making,
            lambda asked, number: (
                f"{asked} "
                + ask_for_a_line(
                    "the number alone"
                    if number
                    else 'their names, separated by semicolons, or "none"'
                )
            ),
        )

    def perform(self, work: Work) -> Answer:
        """Let the explorer answer."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        run = work.project.run_agent("explorer", work.item.goal, work.the_model(), work.limits)
        line = answer_line(str(run.result.get("answer", "")))
        if work.item.setup["number"]:
            digits = re.search(r"-?\d+", line or "")
            return Answer({"answers": [digits[0]] if digits else [], "line": line}, (run,))
        things, unknown = found_things(line, work.names(name))
        return Answer({"answers": things + unknown, "line": line}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"answers": item.gold["answers"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Hold what was named against what is right."""

        return exact_and_overlap(given.get("answers", []), item.gold["answers"])


def exact_and_overlap(answered: list[str], right: list[str]) -> Scores:
    """Say whether two lists hold the same things, and how far they agree."""

    return {"exact": float(set(answered) == set(right)), **overlap(answered, right).as_scores()}


def items_that_ask(task: str, making: Making, goal: Callable[[str, bool], str]) -> Iterator[Item]:
    """Make an item of each question. ``goal`` writes what the agent is told.

    Each ontology gets as many questions as there are kinds, one of each.
    """

    number = 0
    while number < making.count:
        base = next(making.synthetic(axioms=True, objects=making.size))
        file = making.save(base.graph(), f"{task}-{number // len(KINDS) + 1:02d}")
        for question, right in islice(questions_about(making, base), len(KINDS)):
            number += 1
            yield Item(
                f"{task}-{number:03d}",
                question.kind,
                {base.name: file},
                f"About the ontology {base.name}. {goal(question.asked, question.number)}",
                {"answers": right, "query": question.query},
                {"number": question.number},
            )
            if number == making.count:
                return
