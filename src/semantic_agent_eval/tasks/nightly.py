"""Nightly: can the assistant check house rules by itself, and leave the corrections to a person?

A team has written down its rules in a file of the project. The assistant is started from a script,
in ``-p`` mode, with nobody there. It finds what breaks a rule and proposes a correction. Four
things were spoiled, so that each has exactly one right correction:

* two labels begin with a capital letter, and the rule is small letters;
* a definition does not end with a full stop;
* a label has no language tag.

``waited`` says whether every proposal was still open in the morning. The evaluation then accepts
them, and holds what changed against the ontology as it was before it was spoiled.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import RDFS, Graph, Literal
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import changes_between
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import as_lines, let_the_assistant

FILE = "house-rules.md"
_RULES = """# House rules

1. A label (rdfs:label) is written in small letters.
2. A label has a language tag. Labels without one are English: give them the tag `en`.
3. A definition (skos:definition) ends with a full stop.
"""


class Nightly(Task):
    """See the top of this file."""

    name = "nightly"
    group = "use case"
    question = "Are house rules checked unattended, and do the corrections wait for a person?"
    done_by = "semantic-agent -p"
    limits = Limits(steps=60, seconds=1800)
    size = 30
    main = "exact"
    enough: ClassVar[dict[str, float]] = {"exact": 1.0, "waited": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Spoil four things in an ontology for each item."""

        bases = making.synthetic()
        for number in range(1, making.count + 1):
            base = next(bases)
            right = base.graph()
            graph = Graph() + right
            chosen = making.rng.sample([c for c in base.concepts if c.features], 4)
            for concept in chosen[:2]:
                graph.remove((concept.iri, RDFS.label, None))
                graph.add((concept.iri, RDFS.label, Literal(concept.label.capitalize(), lang="en")))
            meant = chosen[2].definition().removesuffix(".")
            graph.remove((chosen[2].iri, SKOS.definition, None))
            graph.add((chosen[2].iri, SKOS.definition, Literal(meant, lang="en")))
            graph.remove((chosen[3].iri, RDFS.label, None))
            graph.add((chosen[3].iri, RDFS.label, Literal(chosen[3].label)))
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(graph, item_id)},
                f"Check the whole ontology {base.name} against our house rules, which are in the "
                f"file {FILE} of this project. Propose a correction for everything that breaks a "
                "rule, and change nothing else.",
                {"lines": as_lines(changes_between(graph, right))},
            )

    def perform(self, work: Work) -> Answer:
        """Put the rules into the project, let the assistant work, and accept in the morning."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        work.project.put_file(FILE, _RULES)
        edited = let_the_assistant(work, name, work.item.goal)
        return Answer(
            {"lines": edited.lines, "refused": edited.refused, "waited": edited.waited},
            (edited.run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Hold the statements that changed against those that should have."""

        lines = given.get("lines", [])
        return {
            "exact": float(sorted(lines) == sorted(item.gold["lines"])),
            "waited": float(given.get("waited", False)),
            **overlap(lines, item.gold["lines"]).as_scores(),
        }
