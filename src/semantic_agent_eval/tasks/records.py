"""Records: can an agent ask the long-term memory, and answer from what it holds?

The long-term memory is a SPARQL endpoint that the tool starts itself. It holds the ontologies, the
verified notes, and every proposal that was decided, with who decided it and why. (The task
``memory`` is about the notes, which an agent also finds without the endpoint.)

The evaluation makes and decides five proposals, starts the endpoint, and asks one question whose
answer is in the records of these decisions and nowhere else:

* ``why``: for what reason was a proposal rejected?
* ``what``: which class did an accepted proposal add?
* ``how many``: how many proposals were rejected?

``asked`` says whether the agent put at least one query to the memory that worked.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.synthetic import invented_words
from semantic_agent_eval.tasks.base import (
    AGENT,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
)

WHY, WHAT, HOW_MANY = "why", "what", "how many"
KINDS = (WHY, WHAT, HOW_MANY)

# Why a label was turned down. Each reason has a word that no other one has.
_REASONS = {
    "the word is an insult in the local dialect": "insult",
    "the museum shop uses this word as its trademark": "trademark",
    "nobody could pronounce it on the telephone": "pronounce",
    "the old card catalogue has it for something else": "catalogue",
}


class Records(Task):
    """See the top of this file."""

    name = "records"
    group = "function"
    question = "Can an agent answer from the decisions in the long-term memory?"
    done_by = "agent explorer"
    size = 25
    by_a_line = True
    main = "correct"
    enough: ClassVar[dict[str, float]] = {"correct": 1.0, "asked": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Decide five proposals for each item, and ask about them."""

        words = invented_words(making.rng)
        bases = making.synthetic()
        for number in range(1, making.count + 1):
            kind, base = KINDS[(number - 1) % len(KINDS)], next(bases)
            concepts = making.rng.sample([c for c in base.concepts if c.features], 5)
            # One class is added; of the four labels, one to three are turned down.
            turned_down = making.rng.randint(1, 3)
            reasons = making.rng.sample(sorted(_REASONS), turned_down)
            added = next(words)
            iri = base.namespace[added.capitalize()]
            decided = [
                {
                    "turtle": f'<{iri}> a owl:Class ; rdfs:label "{added}"@en ; '
                    f"rdfs:subClassOf <{concepts[0].iri}> .",
                    "note": "A class that the registrar needs",
                    "reason": "",
                }
            ]
            labels = []
            for place, concept in enumerate(concepts[1:]):
                labels.append(next(words))
                decided.append(
                    {
                        "turtle": f'<{concept.iri}> rdfs:label "{labels[-1]}"@de .',
                        "note": f"A German label for '{concept.label}'",
                        "reason": reasons[place] if place < turned_down else "",
                    }
                )
            question, right, shape = {
                WHY: (
                    f"a proposal to give the class '{concepts[1].label}' the German label "
                    f"'{labels[0]}' was rejected. For what reason?",
                    _REASONS[reasons[0]],
                    "the reason, in the words it was given in",
                ),
                WHAT: (
                    "one accepted proposal added a new class. Which one?",
                    added,
                    "the English label of that class alone",
                ),
                HOW_MANY: (
                    "how many proposals were rejected?",
                    str(turned_down),
                    "the number alone, in digits",
                ),
            }[kind]
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                kind,
                {base.name: making.save(base.graph(), item_id)},
                f"A question about what was decided in this project: {question} Answer from the "
                f"project's long-term memory, which is running. {ask_for_a_line(shape)}",
                {"answer": right},
                {"decided": decided},
            )

    def perform(self, work: Work) -> Answer:
        """Decide the proposals, start the memory, and let the explorer answer."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        project = work.project
        for one in work.item.setup["decided"]:
            proposal = project.propose_add(name, one["turtle"], one["note"])
            if one["reason"]:
                project.reject(proposal, one["reason"])
            else:
                said = project.accept(proposal)
                assert said is None, f"a decision of the evaluation was refused: {said}"
        with project.endpoint():
            run = project.run_agent("explorer", work.item.goal, work.the_model(), work.limits)
        return Answer(
            {
                "answer": answer_line(str(run.result.get("answer", ""))) or "",
                "asked": sum(1 for tool, worked in run.calls if tool == "query_memory" and worked),
            },
            (run,),
        )

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"answer": item.gold["answer"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is the right word in the answer, and was the memory asked?"""

        said = given.get("answer", "").casefold()
        right = item.gold["answer"].casefold()
        correct = right in said if item.kind == WHY else right == said.strip(" .'\"`*")
        return {"correct": float(correct), "asked": float(given.get("asked", 0) > 0)}
