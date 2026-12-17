"""Reuse: which of several ontologies has most of what is needed?

Someone who starts a new ontology would rather use one that exists. A file in the project
describes eight things that are needed, in other words than any of the ontologies use. Three
ontologies are there: one has classes for seven of the things, one for four, one for two. The
assistant, in ``-p`` mode, says which one to take, and which of the things it lacks.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.synthetic import make_synthetic
from semantic_agent_eval.ontologies.two import without
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import (
    AGENT,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
    listed,
)

FILE = "needed.md"
NAMES = ("museum_a", "museum_b", "museum_c")
NEEDED = 8
HAVE = (7, 4, 2)  # how many of the things the three ontologies have


class Reuse(Task):
    """See the top of this file."""

    name = "reuse"
    group = "use case"
    question = "Is the ontology found that has most of what is needed?"
    done_by = "semantic-agent -p"
    limits = Limits(steps=60, seconds=1800)
    size = 30
    by_a_line = True
    main = "best"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Make a world, what is needed of it, and three ontologies that have a part of it."""

        rng = making.rng
        for number in range(1, making.count + 1):
            world = make_synthetic(rng, size=making.size, names=making.names, name="world")
            needed = rng.sample([c for c in world.concepts if len(c.features) > 1], NEEDED)
            have = rng.sample(HAVE, len(HAVE))
            files, lacks = {}, {}
            item_id = f"{self.name}-{number:03d}"
            for name, how_many in zip(NAMES, have, strict=True):
                lacking = rng.sample(needed, NEEDED - how_many)
                one = without(world, {c.iri for c in lacking})
                files[name] = making.save(one.renamed(name, rng).graph(), f"{item_id}-{name}")
                lacks[name] = [str(needed.index(c) + 1) for c in lacking]
            best = NAMES[have.index(max(HAVE))]
            yield Item(
                item_id,
                f"{making.names} names",
                files,
                f"The file {FILE} in this project describes {NEEDED} things that a new ontology "
                f"has to have a class for. Three ontologies are in the project: "
                f"{', '.join(NAMES)}. Which of them has a class for most of these things? Compare "
                "what the classes mean; their names are of no help. "
                + ask_for_a_line(
                    "the name of that ontology, and after it the numbers of the things it has no "
                    'class for, all separated by semicolons, such as "museum_x; 2; 5"'
                ),
                {"best": best, "lacks": lacks[best]},
                {
                    "file": "# What we need a class for\n\n"
                    + "".join(
                        f"{n}. {c.definition(otherwise=True)}\n" for n, c in enumerate(needed, 1)
                    )
                },
            )

    def perform(self, work: Work) -> Answer:
        """Put the file into the project, and let the assistant compare."""

        work.add_ontologies()
        work.project.put_file(FILE, work.item.setup["file"])
        run = work.project.ask_assistant(work.item.goal, work.the_model(), work.limits)
        said = listed(answer_line(run.answer))
        return Answer({"best": said[0] if said else "", "lacks": said[1:]}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"best": item.gold["best"], "lacks": item.gold["lacks"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it the right ontology, and are the gaps the right ones?"""

        best = given.get("best", "").strip("`*'\" ") == item.gold["best"]
        gaps = overlap(given.get("lacks", []), item.gold["lacks"]).f1
        return {"best": float(best), "gaps_f1": gaps if best else 0.0}
