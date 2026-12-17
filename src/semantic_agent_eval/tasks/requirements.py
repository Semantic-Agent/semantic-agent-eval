"""Requirements: is it seen which competency questions an ontology cannot answer?

A file in the project lists eight questions the ontology should be able to answer. Some need a
property that it does not have. A few of those are about things that such an ontology could well
have said: one or both of "found at" and "year found" were taken out. So the answer cannot be
guessed from the question; it has to be looked up. Definitions are left out too, because they
would say in words what the ontology does not state.

The assistant reads the file, in ``-p`` mode, and names the questions for which something is
missing.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import remove_entity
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

FILE = "requirements.md"

# The questions an ontology of this kind can answer, by the property that each needs. They use
# other words than its labels do.
_COVERED = {
    "madeOf": "Out of which material is a kind of object formed?",
    "usedIn": "For what purpose did people have a kind of object?",
    "decoratedBy": "How is a kind of object ornamented?",
    "producedIn": "From which region does a kind of object come?",
    "ofSize": "How big is a kind of object?",
    "foundAt": "In which place did an object come to light?",
    "yearFound": "When was an object dug up?",
}
# Two of these are left out of the ontology in some items.
_CAN_BE_MISSING = ("foundAt", "yearFound")
# Questions that no synthetic ontology can answer.
_OUTSIDE = (
    "How heavy is an object?",
    "Who made an object?",
    "Which museum owned an object before?",
    "For how much money was an object insured?",
    "Which publication describes an object?",
)


class Requirements(Task):
    """See the top of this file."""

    name = "requirements"
    group = "use case"
    question = "Is it seen which competency questions an ontology cannot answer?"
    done_by = "semantic-agent -p"
    size = 30
    by_a_line = True
    main = "exact"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Write a list of questions for each item."""

        rng = making.rng
        bases = making.synthetic(axioms=True, objects=15)
        for number in range(1, making.count + 1):
            base = next(bases)
            graph = base.graph()
            graph.remove((None, SKOS.definition, None))
            gone = rng.sample(_CAN_BE_MISSING, number % 3)
            for name in gone:
                remove_entity(graph, base.namespace[name])
                graph.remove((None, base.namespace[name], None))
            questions = [(asked, name in gone) for name, asked in _COVERED.items()]
            # Always the ones that may be missing, and eight questions in all.
            fixed = [q for q, name in zip(questions, _COVERED, strict=True) if name in gone]
            others = [q for q in questions if q not in fixed]
            asked = fixed + rng.sample(others, 5 - len(gone) // 2)
            asked += [(q, True) for q in rng.sample(_OUTSIDE, 8 - len(asked))]
            rng.shuffle(asked)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{len(gone)} taken out",
                {base.name: making.save(graph, item_id)},
                f"The file {FILE} in this project lists questions that the ontology {base.name} "
                "should be able to answer about objects and kinds of objects. Find out for which "
                "of them it has no property to answer with. Look at what the ontology has, and "
                "do not guess. "
                + ask_for_a_line(
                    'the numbers of these questions, separated by semicolons, or "none"'
                ),
                {"missing": [str(n) for n, (_, missing) in enumerate(asked, 1) if missing]},
                {
                    "file": "# What the ontology should answer\n\n"
                    + "".join(f"{n}. {question}\n" for n, (question, _) in enumerate(asked, 1))
                },
            )

    def perform(self, work: Work) -> Answer:
        """Put the file into the project, and let the assistant read it."""

        work.add_ontologies()
        work.project.put_file(FILE, work.item.setup["file"])
        run = work.project.ask_assistant(work.item.goal, work.the_model(), work.limits)
        return Answer({"missing": listed(answer_line(run.answer))}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"missing": item.gold["missing"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Are exactly the right questions named?"""

        named = given.get("missing", [])
        right = item.gold["missing"]
        return {"exact": float(set(named) == set(right)), **overlap(named, right).as_scores()}
