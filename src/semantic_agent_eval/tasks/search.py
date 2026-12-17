"""Search: is a class found from a description that uses other words?

The description is the definition of one class in the other wording: where the ontology says "made
of clay", it says "formed from fired earth". The ``explorer`` names the class. The baseline is the
first hit of ``search``, which compares words.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from semantic_agent_eval.items import Item
from semantic_agent_eval.tasks.base import (
    BASELINE,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
    first_class,
    found_things,
)


class Search(Task):
    """See the top of this file."""

    name = "search"
    group = "downstream"
    question = "Is a class found from a description in other words?"
    done_by = "agent explorer"
    by_a_line = True
    main = "correct"

    def make(self, making: Making) -> Iterator[Item]:
        """Describe a class for each item."""

        for number, base in zip(range(1, making.count + 1), making.synthetic(), strict=False):
            concept = making.rng.choice([c for c in base.concepts if len(c.features) > 1])
            described = concept.definition(otherwise=True)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{len(concept.features)} features",
                {base.name: making.save(base.graph(), item_id)},
                f"Which class of the ontology {base.name} does this description mean, exactly and "
                f'with nothing left out? "{described}" ' + ask_for_a_line("the name of that class"),
                {
                    "thing": str(concept.iri),
                    "near": [
                        str(concept.parent),
                        *(str(c.iri) for c in base.children(concept.iri)),
                    ],
                },
                {"described": described},
            )

    def perform(self, work: Work) -> Answer:
        """Let the explorer find it, or take the first hit."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        names = work.names(name)
        if work.condition == BASELINE:
            words = work.item.setup["described"].replace(",", "").rstrip(".").split()
            best = first_class(work.project.run("search", name, *words, must_work=False))
            iri = names.find(best) if best else None
            return Answer({"thing": iri or ""})
        run = work.project.run_agent("explorer", work.item.goal, work.the_model(), work.limits)
        things, _ = found_things(answer_line(str(run.result.get("answer", ""))), names)
        return Answer({"thing": things[0] if len(things) == 1 else ""}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"thing": item.gold["thing"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it the class, or at least the one directly above or below it?"""

        said = given.get("thing", "")
        return {
            "correct": float(said == item.gold["thing"]),
            "near": float(said in item.gold["near"]),
        }
