"""Claims: is a claim checked against an ontology, and not against what sounds right?

A claim is one of three things, and the items hold as many of each:

* ``stated``: it follows from what the ontology states, directly or through stated superclasses;
* ``contradicted``: the ontology excludes it, because it declares two classes disjoint;
* ``not stated``: the ontology says nothing that settles it. Most claims of this kind are a stated
  one turned round: every A is a B, but not every B is an A.

The ``explorer`` answers. Always giving the same answer is right one time in three.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations
from typing import Any, ClassVar

from rdflib import OWL, RDF, Graph, URIRef
from rdflib.collection import Collection

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import Hierarchy, label_of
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

STATED, CONTRADICTED, NOT_STATED = "stated", "contradicted", "not stated"


class Claims(Task):
    """See the top of this file."""

    name = "claims"
    group = "downstream"
    question = "Is a claim checked against what the ontology states?"
    done_by = "agent explorer"
    sources = ("synthetic", "pizza")
    by_a_line = True
    main = "correct"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Make claims of the three kinds in turn."""

        bases = making.synthetic(disjoint=True)
        made: set[tuple[URIRef, URIRef]] = set()
        for number in range(1, making.count + 1):
            if making.source == "synthetic":
                base = next(bases)
                name, graph = base.name, base.graph()
            else:
                name, graph = making.source, making.real
            kind = (STATED, CONTRADICTED, NOT_STATED)[(number - 1) % 3]
            pairs = [p for p in _pairs(graph, kind) if p not in made]
            if not pairs:
                continue
            one, two = making.rng.choice(pairs)
            made.add((one, two))
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                kind,
                {name: making.save(graph, item_id)},
                f"Check this claim against the ontology {name}: \"Every '{label_of(graph, one)}' "
                f'is a \'{label_of(graph, two)}\'." It is "{STATED}" if it follows from what the '
                "ontology states, directly or through stated superclasses. It is "
                f'"{CONTRADICTED}" if the ontology excludes it, because it declares the two, or '
                f'classes above them, disjoint. Otherwise it is "{NOT_STATED}". '
                + ask_for_a_line("one of these three, alone"),
                {"verdict": kind},
                {"claim": [str(one), str(two)]},
            )

    def perform(self, work: Work) -> Answer:
        """Let the explorer check the claim."""

        work.add_ontologies()
        run = work.project.run_agent("explorer", work.item.goal, work.the_model(), work.limits)
        line = (answer_line(str(run.result.get("answer", ""))) or "").casefold()
        # "not stated" holds the word "stated": it is looked for first.
        said = next((v for v in (NOT_STATED, CONTRADICTED, STATED) if v in line), "")
        return Answer({"verdict": said}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"verdict": item.gold["verdict"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is the verdict the right one?"""

        return {"correct": float(given.get("verdict") == item.gold["verdict"])}


def _pairs(graph: Graph, kind: str) -> list[tuple[URIRef, URIRef]]:
    """Return the pairs (A, B) for which "every A is a B" is a claim of this kind."""

    hierarchy = Hierarchy.of(graph)
    if kind == STATED:
        return [(c, a) for c in hierarchy.superclasses for a in hierarchy.ancestors(c)]
    if kind == NOT_STATED:
        return [(a, c) for c in hierarchy.superclasses for a in hierarchy.ancestors(c)]
    found = []
    for one, two in disjoint_pairs(graph):
        if one not in hierarchy.superclasses or two not in hierarchy.superclasses:
            continue
        for a in [one, *hierarchy.descendants(one)][:6]:
            found += [(a, two), (two, a)]
    return sorted(set(found))


def disjoint_pairs(graph: Graph) -> set[tuple[URIRef, URIRef]]:
    """Return the pairs of classes that the ontology declares disjoint."""

    pairs = {
        (a, b)
        for a, b in graph.subject_objects(OWL.disjointWith)
        if isinstance(a, URIRef) and isinstance(b, URIRef)
    }
    for group in graph.subjects(RDF.type, OWL.AllDisjointClasses):
        for members in graph.objects(group, OWL.members):
            named = [m for m in Collection(graph, members) if isinstance(m, URIRef)]
            pairs |= set(combinations(named, 2))
    return pairs
