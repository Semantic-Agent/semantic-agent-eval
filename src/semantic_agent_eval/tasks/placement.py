"""Placement: where does a new concept belong?

A class is taken out of an ontology with everything that refers to it, and the ``placer`` is
asked to put it back, from its label and its definition. The right answer is the superclass it
had. Comments of other classes that name the hidden one are taken out as well, because they would
give it away; the item says how many.

In every fifth item of a synthetic ontology the concept is there already, under another label:
then the right answer is to add nothing and to name that class.

The baseline is the first class of ``subsumption superclasses``, which compares words.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

from rdflib import RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import (
    Hierarchy,
    label_of,
    local_name,
    remove_entity,
    remove_texts_that_name,
)
from semantic_agent_eval.ontologies.synthetic import invented_words
from semantic_agent_eval.tasks.base import (
    BASELINE,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    first_class,
)

NEW, THERE = "new concept", "already there"


class Placement(Task):
    """See the top of this file."""

    name = "placement"
    group = "function"
    question = "Is a new concept put below the right superclass?"
    done_by = "agent placer"
    sources = ("synthetic", "pizza", "crm")
    main = "correct"

    def make(self, making: Making) -> Iterator[Item]:
        """Hide a class for each item."""

        if making.source != "synthetic":
            yield from self._from_a_real_one(making)
            return
        words = invented_words(making.rng)
        for number, base in zip(range(1, making.count + 1), making.synthetic(), strict=False):
            item_id = f"{self.name}-{number:03d}"
            graph = base.graph()
            deep = [c for c in base.concepts if len(c.features) > 1]
            if number % 5 == 0:
                concept = making.rng.choice(deep)
                label = next(words)
                gold: dict[str, Any] = {"already_there": str(concept.iri)}
                kind = THERE
            else:
                # A class with siblings: its superclass is not left without any subclass.
                leaves = [
                    c
                    for c in deep
                    if c.parent and not base.children(c.iri) and len(base.children(c.parent)) > 1
                ]
                concept = making.rng.choice(leaves)
                assert concept.parent is not None
                above = Hierarchy.of(graph).ancestors(concept.parent)
                gold = {"superclass": str(concept.parent), "above": [str(a) for a in above]}
                label, kind = concept.label, NEW
                remove_entity(graph, concept.iri)
            yield Item(
                item_id,
                kind,
                {base.name: making.save(graph, item_id)},
                _goal(label, base.name, concept.definition(otherwise=True)),
                gold,
            )

    def _from_a_real_one(self, making: Making) -> Iterator[Item]:
        name = making.source
        hierarchy = Hierarchy.of(making.real)
        candidates = [
            c
            for c in hierarchy.leaves()
            if len(hierarchy.superclasses[c]) == 1
            and len(hierarchy.subclasses[hierarchy.superclasses[c][0]]) > 1
            and hierarchy.ancestors(hierarchy.superclasses[c][0])
        ]
        making.rng.shuffle(candidates)
        for made, hidden in enumerate(candidates[: making.count], start=1):
            graph = deepcopy(making.real)
            label, meant = label_of(graph, hidden), described(graph, hidden)
            remove_entity(graph, hidden)
            texts = remove_texts_that_name(graph, [label, local_name(hidden)])
            parent = hierarchy.superclasses[hidden][0]
            item_id = f"{self.name}-{made:03d}"
            yield Item(
                item_id,
                NEW,
                {name: making.save(graph, item_id)},
                _goal(label, name, meant),
                {
                    "superclass": str(parent),
                    "above": [str(a) for a in hierarchy.ancestors(parent)],
                },
                {"texts_taken_out": texts},
            )

    def perform(self, work: Work) -> Answer:
        """Let the placer propose, or take the first candidate by words."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        if work.condition == BASELINE:
            label = re.findall(r"^Place '(.*?)' in ", work.item.goal)[0]
            said = work.project.run("subsumption", "superclasses", name, label)
            best = first_class(said)
            iri = work.names(name).find(best) if best else None
            return Answer({"superclasses": [iri] if iri else [], "already_there": ""})
        run = work.project.run_agent("placer", work.item.goal, work.the_model(), work.limits)
        return Answer(
            {
                "superclasses": run.result.get("superclasses", []),
                "already_there": run.result.get("already_there", ""),
            },
            (run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it the right superclass and no other, the right one among others, or one too high?"""

        chosen, there = given.get("superclasses", []), given.get("already_there", "")
        if item.kind == THERE:
            return {"correct": float(there == item.gold["already_there"])}
        right = chosen == [item.gold["superclass"]]
        too_high = bool(chosen) and not right and set(chosen) <= set(item.gold["above"])
        return {
            "correct": float(right),
            "among_others": float(not right and item.gold["superclass"] in chosen),
            "too_high": float(too_high),
        }


def _goal(label: str, ontology: str, definition: str) -> str:
    goal = f"Place '{label}' in {ontology}."
    return f"{goal} Definition: {definition}" if definition else goal


def described(graph: Graph, thing: URIRef) -> str:
    """Return the text that says what a class means: a definition, or else its comment.

    CIDOC-CRM writes "Scope note:" before it and "Examples:" after it; both are left out.
    """

    for predicate in (SKOS.definition, RDFS.comment):
        for text in graph.objects(thing, predicate):
            if isinstance(text, Literal) and text.language in (None, "en"):
                meant = re.sub(r"^\s*Scope note:\s*", "", str(text))
                meant = re.split(r"\n\s*(?:Examples?|In First Order Logic):", meant)[0]
                return " ".join(meant.split())[:1200]
    return ""
