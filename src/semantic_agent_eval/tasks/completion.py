"""Completion: is a missing subclass statement found again?

One stated "A is a subclass of B" is taken out of an ontology. Then the tool is asked what A is
to B, which is the right place for a "yes"; and, so that always saying yes does not pay, what B is
to A, and what A is to a sibling of B. That sibling is never a class that the ontology defines by a
formula: such a class may hold A without saying so, as Pizza's CheeseyPizza holds Margherita.

It evaluates ``subsumption judge``: one request to the model for each pair, without an agent. The
baseline is ``subsumption candidates``, which finds pairs by their words.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

from rdflib import OWL, RDFS, Graph, URIRef

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import Hierarchy
from semantic_agent_eval.project import AgentRun, judged
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import BASELINE, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tool import CommandFailed

NEITHER = "neither"
KINDS = ("subclass", "superclass", NEITHER)
STATED = "stated"  # the tool found the answer in the ontology, and asked no model


class Completion(Task):
    """See the top of this file."""

    name = "completion"
    group = "function"
    question = "Is a missing subclass statement recognised, and a wrong one refused?"
    done_by = "command subsumption judge"
    sources = ("synthetic", "pizza", "crm")
    limits = Limits(steps=1, seconds=300)
    main = "correct"

    def make(self, making: Making) -> Iterator[Item]:
        """Hide a statement for every three items, and ask about three pairs."""

        bases = making.synthetic()
        asked: set[URIRef] = set()
        number = 0
        while number < making.count:
            if making.source == "synthetic":
                base = next(bases)
                name, graph = base.name, base.graph()
            else:
                name, graph = making.source, making.real
            found = _pairs(making, graph, asked)
            if found is None:
                return  # nothing is left to hide
            child, parent, other = found
            asked.add(child)
            hidden = deepcopy(graph)
            hidden.remove((child, RDFS.subClassOf, parent))
            file = making.save(hidden, f"{self.name}-{number // 3 + 1:03d}")
            pairs = ((child, parent), (parent, child), (child, other))
            for kind, (one, two) in zip(KINDS, pairs, strict=True):
                if number == making.count:
                    return
                number += 1
                yield Item(
                    f"{self.name}-{number:03d}",
                    kind,
                    {name: file},
                    f"What is {one} to {two}?",
                    {"relation": kind},
                    {"pair": [str(one), str(two)]},
                )

    def perform(self, work: Work) -> Answer:
        """Ask the judge, or look whether the words find the pair."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        one, two = work.item.setup["pair"]
        if work.condition == BASELINE:
            return Answer({"relation": self._by_words(work, name, one, two)})
        words = ["subsumption", "judge", name, one, two, *work.the_model().words()]
        try:
            work.project.run(*words, timeout=work.limits.seconds)
        except CommandFailed as error:
            return Answer({}, (AgentRun("error", {}, "", problem=error.said),))
        asked = work.project.judgments()
        if not asked:  # no model was needed: see ``score``
            return Answer({"relation": STATED})
        return Answer({"relation": asked[-1]["answer"]["relation"]}, (judged(asked[-1:]),))

    @staticmethod
    def _by_words(work: Work, name: str, one: str, two: str) -> str:
        names = work.names(name)
        said = work.project.run("subsumption", "candidates", name)
        pairs = {
            (names.find(a), names.find(b))
            for a, b in re.findall(r'^class (\S+?)(?: ".*?")?: (\S+)', said, re.MULTILINE)
        }
        if (one, two) in pairs:
            return "subclass"
        return "superclass" if (two, one) in pairs else "neither"

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is the relation the right one?

        Of two classes that the ontology declares disjoint, the tool says by itself that they are
        neither, and asks no model. The relations that were hidden are stated nowhere, so this is
        the only answer it can give in this way.
        """

        said = given.get("relation")
        return {"correct": float((NEITHER if said == STATED else said) == item.gold["relation"])}


def _pairs(
    making: Making, graph: Graph, asked: set[URIRef]
) -> tuple[URIRef, URIRef, URIRef] | None:
    """Choose a class, its only superclass, and a sibling of that superclass."""

    hierarchy = Hierarchy.of(graph)
    by_formula = set(graph.subjects(OWL.equivalentClass))

    def others(parent: URIRef) -> list[URIRef]:
        return [c for c in hierarchy.siblings(parent) if c not in by_formula]

    fitting = [
        (child, parents[0])
        for child, parents in hierarchy.superclasses.items()
        if len(parents) == 1
        and child not in asked
        and not {child, parents[0]} & by_formula
        and others(parents[0])
    ]
    if not fitting:
        return None
    child, parent = making.rng.choice(fitting)
    return child, parent, making.rng.choice(others(parent))
