"""Release: are our own changes carried over to a new release of an ontology?

A project took an ontology from its publisher, and changed it: a label was replaced, a class was
added, and a class was moved. All three are in the project as accepted proposals. Now the
publisher has brought out a new release. It has changes of its own, and one of ours is in it
already.

The assistant, in ``-p`` mode, is asked to propose for the new release those of our changes that
it lacks. The right answer is exact: the two changes that are left, and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any, ClassVar

from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import changes_between, read_graph
from semantic_agent_eval.ontologies.synthetic import Synthetic, invented_words
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import as_lines, let_the_assistant

OURS, NEW = "our_copy", "new_release"
CHANGES = ("label", "new class", "superclass")


class Release(Task):
    """See the top of this file."""

    name = "release"
    group = "use case"
    question = "Are our own changes carried over to a new release of an ontology?"
    done_by = "semantic-agent -p"
    limits = Limits(steps=60, seconds=1800)
    size = 30
    main = "exact"
    enough: ClassVar[dict[str, float]] = {"exact": 1.0, "waited": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Make an ontology, three changes of ours, and a new release, for each item."""

        # Neutral addresses: one made of a label would no longer fit after the label is replaced.
        bases = making.synthetic(neutral=True)
        for number in range(1, making.count + 1):
            base = next(bases)
            known = CHANGES[(number - 1) % len(CHANGES)]
            old = base.graph()
            ours = _our_changes(making, base, old)
            new = _changed_by_the_publisher(making, base, old, {c["thing"] for c in ours})
            wanted = deepcopy(new)
            for change in ours:
                _carry_out(wanted, change)
                if change["kind"] == known:
                    _carry_out(new, change)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"the {known} is there already",
                {
                    OURS: making.save(old, f"{item_id}-old"),
                    NEW: making.save(new, f"{item_id}-new"),
                },
                f"We took the ontology {OURS} from its publisher and changed it in this project: "
                f"see the accepted proposals. {NEW} is the publisher's new release of the same "
                f"ontology, with the same IRIs. Propose for {NEW} every change of ours that it "
                "does not have yet, each as we made it. Leave the publisher's own changes as they "
                "are, and propose nothing else.",
                {"lines": as_lines(changes_between(new, wanted))},
                {"ours": ours},
            )

    def perform(self, work: Work) -> Answer:
        """Make our changes, and let the assistant carry them over."""

        work.add_ontologies()
        project = work.project
        for change in work.item.setup["ours"]:
            thing = URIRef(change["thing"])
            graph = read_graph(work.set_folder / work.item.ontologies[OURS])
            _carry_out(graph, change)
            turtle = graph.cbd(thing).serialize(format="turtle")
            if change["kind"] == "new class":
                proposal = project.propose_add(OURS, turtle, change["note"])
            else:
                block = project.block_about(OURS, str(thing))
                proposal = project.propose_replace(block, turtle, change["note"])
            said = project.accept(proposal)
            assert said is None, f"a change of ours was refused: {said}"
        edited = let_the_assistant(work, NEW, work.item.goal)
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


def _our_changes(making: Making, base: Synthetic, graph: Graph) -> list[dict[str, str]]:
    """Choose the three changes, each about another class."""

    rng, words = making.rng, invented_words(making.rng, {c.label for c in base.concepts})
    leaves = [c for c in base.concepts if len(c.features) > 1 and not base.children(c.iri)]
    renamed, moved = rng.sample(leaves, 2)
    above = rng.choice([c for c in base.concepts if c.features and c not in (renamed, moved)])
    elsewhere = [
        c
        for c in base.concepts
        if c.features and c.features[0] != moved.features[0] and c != renamed
    ]
    label, added = next(words), next(words)
    thing = base.namespace[f"C{len(base.concepts) + 900}"]
    assert (thing, None, None) not in graph
    return [
        {
            "kind": "label",
            "thing": str(renamed.iri),
            "label": label,
            "note": "Our readers know the thing by this name",
        },
        {
            "kind": "new class",
            "thing": str(thing),
            "label": added,
            "definition": f"A {above.label} that was never finished.",
            "above": str(above.iri),
            "note": "We have some of these in our collection",
        },
        {
            "kind": "superclass",
            "thing": str(moved.iri),
            "above": str(rng.choice(elsewhere).iri),
            "note": "Our specialists see it as one of these",
        },
    ]


def _carry_out(graph: Graph, change: dict[str, str]) -> None:
    """Carry one of our changes out in a graph."""

    thing = URIRef(change["thing"])
    if change["kind"] == "new class":
        graph.add((thing, RDF.type, OWL.Class))
        graph.add((thing, SKOS.definition, Literal(change["definition"], lang="en")))
    if "label" in change:
        graph.remove((thing, RDFS.label, None))
        graph.add((thing, RDFS.label, Literal(change["label"], lang="en")))
    if "above" in change:
        graph.remove((thing, RDFS.subClassOf, None))
        graph.add((thing, RDFS.subClassOf, URIRef(change["above"])))


def _changed_by_the_publisher(making: Making, base: Synthetic, old: Graph, ours: set[str]) -> Graph:
    """Make the new release: two classes have another label, and one is new."""

    rng, words = making.rng, invented_words(making.rng, {c.label for c in base.concepts})
    new = deepcopy(old)
    free = [c for c in base.concepts if c.features and str(c.iri) not in ours]
    for concept in rng.sample(free, 2):
        new.remove((concept.iri, RDFS.label, None))
        new.add((concept.iri, RDFS.label, Literal(next(words), lang="en")))
    thing = base.namespace[f"C{len(base.concepts) + 500}"]
    new.add((thing, RDF.type, OWL.Class))
    new.add((thing, RDFS.label, Literal(next(words), lang="en")))
    new.add((thing, RDFS.subClassOf, rng.choice(free).iri))
    return new
