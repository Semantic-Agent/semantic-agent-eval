"""Thesaurus: can a new concept be placed in a SKOS thesaurus, and is it written in SKOS?

As ``placement``, but the vocabulary is a SKOS thesaurus: concepts with skos:broader, and no class
at all. The ``placer`` proposes, the evaluation accepts, and the thesaurus is looked at. The new
concept must stand below the right broader concept, and be written as the others are: a
skos:Concept with a skos:prefLabel, and nothing of OWL or RDFS.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work


class Thesaurus(Task):
    """See the top of this file."""

    name = "thesaurus"
    group = "function"
    question = "Is a new concept put under the right one of a SKOS thesaurus, in SKOS?"
    done_by = "agent placer"
    size = 30
    main = "correct"
    enough: ClassVar[dict[str, float]] = {"correct": 1.0, "in_skos": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Take one concept out of a thesaurus for each item."""

        bases = making.synthetic()
        for number in range(1, making.count + 1):
            base = next(bases)
            # One with siblings: the concept above it is not left without any below it.
            fitting = [
                c
                for c in base.concepts
                if len(c.features) > 1
                and c.parent is not None
                and not base.children(c.iri)
                and len(base.children(c.parent)) > 1
            ]
            hidden = making.rng.choice(fitting)
            graph = base.thesaurus()
            graph.remove((hidden.iri, None, None))
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(graph, item_id)},
                f"Place '{hidden.label}' in {base.name}. Definition: "
                f"{hidden.definition(otherwise=True)}",
                {"broader": str(hidden.parent), "label": hidden.label},
            )

    def perform(self, work: Work) -> Answer:
        """Let the placer propose, accept it, and look the new concept up."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        project = work.project
        run = project.run_agent("placer", work.item.goal, work.the_model(), work.limits)
        refused = [
            said
            for p in (project.proposals(run.caller) if run.caller else [])
            if (said := project.accept(p["id"])) is not None
        ]
        graph = project.ontology(name)
        label = Literal(work.item.gold["label"], lang="en")
        new = next((s for s in graph.subjects(None, label) if isinstance(s, URIRef)), None)
        if new is None:
            return Answer({"broader": [], "in_skos": False, "refused": refused}, (run,))
        return Answer(
            {
                "broader": sorted(str(o) for o in graph.objects(new, SKOS.broader)),
                "in_skos": _in_skos(graph, new, label),
                "refused": refused,
            },
            (run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it under the right concept and no other, and is it written in SKOS?"""

        return {
            "correct": float(given.get("broader") == [item.gold["broader"]]),
            "in_skos": float(given.get("in_skos", False)),
        }


def _in_skos(graph: Graph, new: URIRef, label: Literal) -> bool:
    return (
        (new, RDF.type, SKOS.Concept) in graph
        and (new, SKOS.prefLabel, label) in graph
        and (new, RDF.type, OWL.Class) not in graph
        and (new, RDFS.subClassOf, None) not in graph
    )
