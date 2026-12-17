"""Definitions: can missing definitions be written from what the ontology states?

Three classes of a synthetic ontology lose their definitions. What they mean is still stated: by
their superclass, which keeps its definition, and by their restrictions ("madeOf some Clay"). The
``editor`` is asked to write the definitions again.

A definition can be worded in many ways, so it is not compared with the old one. It counts as
right if it names every feature that the class adds to its superclass, names no other value in
its place (bronze, where the ontology says clay), and is the only one the class has. A person
still has to judge how well it reads.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import mean
from semantic_agent_eval.ontologies.synthetic import FACETS, Feature
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import let_the_editor

CLASSES = 3


class Definitions(Task):
    """See the top of this file."""

    name = "definitions"
    group = "use case"
    question = "Are missing definitions written as the ontology's own statements say?"
    done_by = "agent editor"
    main = "right"
    enough: ClassVar[dict[str, float]] = {"right": 1.0, "nothing_else": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Take three definitions out for each item."""

        bases = making.synthetic(axioms=True)
        for number in range(1, making.count + 1):
            base = next(bases)
            # No class and its superclass together: the one is defined by the other.
            chosen = making.rng.sample(
                [c for c in base.concepts if base.own_features(c) and not base.children(c.iri)],
                CLASSES,
            )
            graph = base.graph()
            for concept in chosen:
                graph.remove((concept.iri, SKOS.definition, None))
            called = "; ".join(f"'{c.label}' <{c.iri}>" for c in chosen)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(graph, item_id)},
                f"These classes of the ontology {base.name} have no definition: {called}. Give "
                "each of them one English definition (skos:definition, language tag en) in one "
                "sentence. It must say what the ontology states about the class, by its "
                "superclass and its restrictions, and nothing that it does not state. Change "
                "nothing else.",
                {
                    "features": {
                        str(c.iri): [[f.facet, f.value] for f in base.own_features(c)]
                        for c in chosen
                    }
                },
            )

    def perform(self, work: Work) -> Answer:
        """Let the editor write them, and read what the classes have now."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        edited = let_the_editor(work, name, work.item.goal)
        written = {
            thing: sorted(
                str(o)
                for o in edited.after.objects(URIRef(thing), SKOS.definition)
                if isinstance(o, Literal) and o.language == "en"
            )
            for thing in work.item.gold["features"]
        }
        wanted = sum(len(texts) for texts in written.values())
        return Answer(
            {
                "definitions": written,
                "other_changes": len(edited.lines) - wanted,
                "refused": edited.refused,
            },
            (edited.run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """How many of the definitions say what they should, and was anything else changed?"""

        written = given.get("definitions", {})
        right = [
            float(len(texts := written.get(thing, [])) == 1 and says_all(texts[0], features))
            for thing, features in item.gold["features"].items()
        ]
        return {
            "right": mean(right),
            "nothing_else": float(bool(given) and given["other_changes"] == 0),
        }


def says_all(text: str, features: list[list[str]]) -> bool:
    """Does a text name all these features, and no other value of the same facets?"""

    said = text.casefold()
    for facet, value in features:
        for feature in FACETS[facet]:
            if _names(said, feature) != (feature.value == value):
                return False
    return True


def _names(said: str, feature: Feature) -> bool:
    """Is a feature named? By the beginning of its words ("gild" for gilding and gilded), or in
    the words in which the other definitions of the ontology say it ("as tall as a person").
    """

    return feature.value[:4].casefold() in said or feature.said in said
