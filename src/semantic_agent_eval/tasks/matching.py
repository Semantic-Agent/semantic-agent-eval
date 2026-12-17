"""Matching: are the classes of two ontologies that mean the same found?

Two ontologies are made from the same invented world. Each lacks some classes of the other, they
say things in different words, and only some of the labels agree. A few labels are false friends:
the same word for two different things. Two classes mean the same exactly if their features are
the same, so the right alignment is known.

The ``matcher`` is told which pairs to keep, and in which order to write them: what is asked for
is part of the method. The pairs are scored as they were kept. The baseline is ``alignment match
--method words``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.synthetic import make_synthetic
from semantic_agent_eval.ontologies.two import in_other_words, share_of_labels, without_some
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import FIRST, SECOND, written
from semantic_agent_eval.tasks.base import BASELINE, Answer, Making, Scores, Task, Work


class Matching(Task):
    """See the top of this file."""

    name = "matching"
    group = "function"
    question = "Are the classes that mean the same found, and no others?"
    done_by = "agent matcher"
    size = 30
    limits = Limits(steps=100, seconds=3600)
    main = "f1"
    enough: ClassVar[dict[str, float]] = {"f1": 0.8}

    def make(self, making: Making) -> Iterator[Item]:
        """Make two ontologies for each item."""

        yield from self.two_of_a_world(making, share_of_labels(making.names))

    def two_of_a_world(self, making: Making, share: float) -> Iterator[Item]:
        """Make the items, with two ontologies that share this many of their labels."""

        for number in range(1, making.count + 1):
            world = make_synthetic(
                making.rng, size=round(making.size * 1.2), names=making.names, name=FIRST
            )
            first = without_some(making.rng, world, 0.15)
            second = in_other_words(
                making.rng,
                without_some(making.rng, world, 0.15),
                SECOND,
                same=share,
            )
            partner = {c.features: c.iri for c in second.concepts}
            pairs = [
                f"{c.iri} = {partner[c.features]}" for c in first.concepts if c.features in partner
            ]
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {
                    FIRST: making.save(first.graph(), f"{item_id}-a"),
                    SECOND: making.save(second.graph(), f"{item_id}-b"),
                },
                f"Match {FIRST} with {SECOND}. Keep only the pairs that mean the same "
                f"(relation same), each with the class of {FIRST} first.",
                {"pairs": pairs},
            )

    def perform(self, work: Work) -> Answer:
        """Let the matcher match, or match by words."""

        work.add_ontologies()
        if work.condition == BASELINE:
            work.project.run("alignment", "match", FIRST, SECOND, "--method", "words")
            return Answer({"pairs": written(work.project.alignments())})
        run = work.project.run_agent("matcher", work.item.goal, work.the_model(), work.limits)
        return Answer({"pairs": written(work.project.alignments(run.caller))}, (run,))

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Precision, recall and F1 of the pairs, as they were kept."""

        return overlap(given.get("pairs", []), item.gold["pairs"]).as_scores()
