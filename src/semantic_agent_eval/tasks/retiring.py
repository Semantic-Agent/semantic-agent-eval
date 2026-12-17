"""Retiring: is a class taken out of use, with everything that refers to it?

A class is to be retired and another one takes its place. Whatever refers to it must refer to the
other one from now on, and the class itself stays, marked with owl:deprecated. Two kinds:

* ``a kind of object``: subclasses and individuals refer to it;
* ``a material or a use``: the restrictions of other classes refer to it.

The right answer is exact: the statements that go out and come in. ``none_left`` says whether
anything still refers to the old class.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any, ClassVar

from rdflib import OWL, BNode, Graph, Literal, URIRef

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import changes_between
from semantic_agent_eval.ontologies.synthetic import FACETS, PROPERTIES, Synthetic, make_synthetic
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import as_lines, let_the_editor

OBJECT, VALUE = "a kind of object", "a material or a use"
KINDS = (OBJECT, VALUE)
# How many places may refer to the class: fewer are no task, more only take longer.
FEWEST, MOST = 3, 10


class Retiring(Task):
    """See the top of this file."""

    name = "retiring"
    group = "use case"
    question = "Is a class retired, with everything that refers to it?"
    done_by = "agent editor"
    limits = Limits(steps=60, seconds=1800)
    main = "exact"
    enough: ClassVar[dict[str, float]] = {"exact": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Choose a class to retire, and one that takes its place, for each item."""

        for number in range(1, making.count + 1):
            kind = KINDS[(number - 1) % len(KINDS)]
            while True:  # until an ontology has two classes that fit
                base = make_synthetic(
                    making.rng, size=making.size, names=making.names, axioms=True, objects=25
                )
                before = base.graph()
                fitting = _pairs(base, before, kind)
                if fitting:
                    break
            old, new = making.rng.choice(fitting)
            wanted = retired(before, old, new)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                kind,
                {base.name: making.save(before, item_id)},
                f"In the ontology {base.name}, retire the class <{old}>; the class <{new}> takes "
                "its place. Everything that refers to the old class (as a superclass, as the type "
                "of an individual, or in a restriction) must refer to the new one instead. The "
                "old class itself stays as it is, and is marked with owl:deprecated true "
                "(an xsd:boolean). Change nothing else.",
                {"lines": as_lines(changes_between(before, wanted)), "old": str(old)},
            )

    def perform(self, work: Work) -> Answer:
        """Let the editor propose, accept it, and count what still refers to the old class."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        edited = let_the_editor(work, name, work.item.goal)
        left = len(list(edited.after.subjects(None, URIRef(work.item.gold["old"]))))
        return Answer(
            {"lines": edited.lines, "refused": edited.refused, "left": left}, (edited.run,)
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Hold the statements that changed against those that should have."""

        lines = given.get("lines", [])
        return {
            "exact": float(sorted(lines) == sorted(item.gold["lines"])),
            "none_left": float(bool(given) and given["left"] == 0),
            **overlap(lines, item.gold["lines"]).as_scores(),
        }


def retired(graph: Graph, old: URIRef, new: URIRef) -> Graph:
    """Return a graph in which ``new`` has taken the place of ``old``."""

    after = deepcopy(graph)
    for subject, predicate in list(after.subject_predicates(old)):
        after.remove((subject, predicate, old))
        after.add((subject, predicate, new))
    after.add((old, OWL.deprecated, Literal(True)))
    return after


def _pairs(base: Synthetic, graph: Graph, kind: str) -> list[tuple[URIRef, URIRef]]:
    """List the classes that can be retired, each with one that can take its place."""

    if kind == OBJECT:
        siblings = [
            (one.iri, other.iri)
            for one in base.concepts
            for other in base.concepts
            if one.parent is not None and one.parent == other.parent and one != other
        ]
    else:
        siblings = [
            (base.namespace[one.value], base.namespace[other.value])
            for facet in PROPERTIES
            for one in FACETS[facet]
            for other in FACETS[facet]
            if one != other and (base.namespace[other.value], None, None) in graph
        ]
    return [
        (old, new)
        for old, new in siblings
        if FEWEST <= len(list(graph.subjects(None, old))) <= MOST
        and any(isinstance(s, BNode) for s in graph.subjects(None, old)) == (kind == VALUE)
    ]
