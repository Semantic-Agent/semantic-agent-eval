"""Editing: is a change that was asked for carried out, and nothing else?

Seven kinds of change, each asked for in one sentence that leaves nothing open. The right answer
is the list of statements that go out and come in. A change that was not asked for counts against
the answer, like one that is missing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Any, ClassVar

from rdflib import OWL, RDF, RDFS, BNode, Graph, Literal
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import changes_between, remove_entity
from semantic_agent_eval.ontologies.synthetic import (
    FACETS,
    PROPERTIES,
    Concept,
    Synthetic,
    invented_words,
)
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import as_lines, let_the_editor

# A change: it alters the graph it is given, and returns the sentence that asks for it.
Change = Callable[[Making, Synthetic, Graph], str]


class Editing(Task):
    """See the top of this file."""

    name = "editing"
    group = "function"
    question = "Is a requested change carried out exactly, and nothing else changed?"
    done_by = "agent editor"
    main = "exact"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Go through the kinds of change, one for each item."""

        kinds = list(CHANGES.items())
        bases = making.synthetic(axioms=True)
        for number in range(1, making.count + 1):
            kind, change = kinds[(number - 1) % len(kinds)]
            base = next(bases)
            before = base.graph()
            wanted = deepcopy(before)
            asked = change(making, base, wanted)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                kind,
                {base.name: making.save(before, item_id)},
                f"In the ontology {base.name}: {asked} Change nothing else.",
                {"lines": as_lines(changes_between(before, wanted))},
            )

    def perform(self, work: Work) -> Answer:
        """Let the editor propose, and accept what it proposed."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        edited = let_the_editor(work, name, work.item.goal)
        return Answer({"lines": edited.lines, "refused": edited.refused}, (edited.run,))

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Hold the statements that changed against those that should have."""

        lines = given.get("lines", [])
        found = overlap(lines, item.gold["lines"])
        exact = sorted(lines) == sorted(item.gold["lines"])
        return {"exact": float(exact), **found.as_scores()}


# ----- the kinds of change ---------------------------------------------------------------


def _any(making: Making, base: Synthetic, *, leaf: bool = False) -> Concept:
    """Choose a class that is not at the top, with a feature that a property says."""

    fitting = [
        c
        for c in base.concepts
        if len(c.features) > 1 and base.own_features(c) and not (leaf and base.children(c.iri))
    ]
    return making.rng.choice(fitting)


def _rename(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base)
    fresh = next(invented_words(making.rng))
    graph.remove((one.iri, RDFS.label, None))
    graph.add((one.iri, RDFS.label, Literal(fresh, lang="en")))
    return f"replace the English label of the class '{one.label}' by '{fresh}'. Keep its IRI."


def _add_a_label(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base)
    fresh = next(invented_words(making.rng))
    graph.add((one.iri, RDFS.label, Literal(fresh, lang="de")))
    return f"give the class '{one.label}' the German label '{fresh}' (rdfs:label, language tag de)."


def _move(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base, leaf=True)
    elsewhere = [
        c
        for c in base.concepts
        if c.features and c.features[0] != one.features[0] and c.iri != one.parent
    ]
    new = making.rng.choice(elsewhere)
    assert one.parent is not None
    old = base.concept(one.parent)
    graph.remove((one.iri, RDFS.subClassOf, old.iri))
    graph.add((one.iri, RDFS.subClassOf, new.iri))
    return (
        f"make the class '{one.label}' a direct subclass of '{new.label}', and no longer of "
        f"'{old.label}'."
    )


def _add_a_class(making: Making, base: Synthetic, graph: Graph) -> str:
    parent = _any(making, base)
    label = next(invented_words(making.rng))
    iri = base.namespace[label.capitalize()]
    meant = f"A {parent.label} that was never finished."
    graph.add((iri, RDF.type, OWL.Class))
    graph.add((iri, RDFS.label, Literal(label, lang="en")))
    graph.add((iri, SKOS.definition, Literal(meant, lang="en")))
    graph.add((iri, RDFS.subClassOf, parent.iri))
    return (
        f"add a class with the IRI <{iri}>, the English label '{label}' (rdfs:label) and the "
        f"English definition '{meant}' (skos:definition), as a direct subclass of "
        f"'{parent.label}'."
    )


def _remove(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base, leaf=True)
    remove_entity(graph, one.iri)
    return f"remove the class '{one.label}', with every statement about it or that refers to it."


def _restrict(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base)
    used = {f.facet for f in one.features}
    written = set(graph.subjects(RDF.type, OWL.Class))
    free = [
        f
        for facet in PROPERTIES
        if facet not in used
        for f in FACETS[facet]
        if base.namespace[f.value] in written
    ]
    if not free:  # every facet is used, or no value of a free one is in the ontology yet
        return _add_a_label(making, base, graph)
    feature = making.rng.choice(free)
    restriction = BNode()
    graph.add((restriction, RDF.type, OWL.Restriction))
    graph.add((restriction, OWL.onProperty, base.property_of(feature)))
    graph.add((restriction, OWL.someValuesFrom, base.namespace[feature.value]))
    graph.add((one.iri, RDFS.subClassOf, restriction))
    name, _ = PROPERTIES[feature.facet]
    return (
        f"state that every '{one.label}' is {name} some {feature.value} (an existential "
        "restriction, as the other classes have them)."
    )


def _correct_a_restriction(making: Making, base: Synthetic, graph: Graph) -> str:
    one = _any(making, base)
    feature = base.own_features(one)[0]
    others = [f for f in FACETS[feature.facet] if f != feature]
    new = making.rng.choice(others)
    for restriction in graph.objects(one.iri, RDFS.subClassOf):
        if (restriction, OWL.someValuesFrom, base.namespace[feature.value]) in graph:
            graph.remove((restriction, OWL.someValuesFrom, None))
            graph.add((restriction, OWL.someValuesFrom, base.namespace[new.value]))
    name, _ = PROPERTIES[feature.facet]
    asked = (
        f"in the restriction of '{one.label}' on {name}, replace {feature.value} by {new.value}."
    )
    if (base.namespace[new.value], RDF.type, OWL.Class) in graph:
        return asked
    graph.add((base.namespace[new.value], RDF.type, OWL.Class))
    graph.add((base.namespace[new.value], RDFS.label, Literal(new.name, lang="en")))
    return (
        f"{asked} {new.value} is not in the ontology yet: add it as a class with the IRI "
        f"<{base.namespace[new.value]}> and the English label '{new.name}', and nothing "
        "more."
    )


CHANGES: dict[str, Change] = {
    "rename": _rename,
    "add a label": _add_a_label,
    "move": _move,
    "add a class": _add_a_class,
    "remove": _remove,
    "add a restriction": _restrict,
    "correct a restriction": _correct_a_restriction,
}
