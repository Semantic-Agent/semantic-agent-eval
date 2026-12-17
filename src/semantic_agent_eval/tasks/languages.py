"""Languages: can two ontologies be matched that have no language in common?

A part of a real ontology, a class with all that is below it, is written twice. The first copy has
its English labels and no others, the second those of another language. The addresses are numbers,
different ones in each copy, and the definitions are left out, so that only the meaning of the
labels and the hierarchy remain.
CIDOC-CRM numbers its classes ("E21 Person"); the numbers are taken off, as they would tell.

The baseline matches by words, and finds what is written alike in both languages.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import OWL, RDF, RDFS, Graph, Literal, Namespace, URIRef

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import Hierarchy, label_in, without_a_code
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import FIRST, SECOND, written
from semantic_agent_eval.tasks.base import BASELINE, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.labels import LANGUAGES

# How many classes a part has: enough to choose from, and few enough to read whole.
FEWEST, MOST = 6, 50


class Languages(Task):
    """See the top of this file."""

    name = "languages"
    group = "use case"
    question = "Are the same classes found where the two sides share no language?"
    done_by = "agent matcher"
    sources = ("pizza", "crm")
    in_a_language = True
    limits = Limits(steps=100, seconds=3600)
    main = "f1"
    enough: ClassVar[dict[str, float]] = {"f1": 0.8}

    def make(self, making: Making) -> Iterator[Item]:
        """Choose a part of the ontology for each item, no class in two of them."""

        language = making.language
        if language not in LANGUAGES:
            raise EvalError(f"--language is one of {', '.join(LANGUAGES)}, not '{language}'.")
        hierarchy = Hierarchy.of(making.real)
        tops = sorted(hierarchy.subclasses)
        making.rng.shuffle(tops)
        # Small parts first: a large one would take the place of all those that are in it.
        tops.sort(key=lambda top: len(hierarchy.descendants(top)))
        used: set[URIRef] = set()
        number = 0
        for top in tops:
            part = [top, *hierarchy.descendants(top)]
            if number == making.count:
                return
            if not FEWEST <= len(part) <= MOST or used & set(part):
                continue
            # A class that has no label in one of the two languages is left out.
            both = {c: _two_labels(making.real, c, language) for c in part}
            labels = {c: pair for c, pair in both.items() if all(pair)}
            # Names that are the same in both languages (Margherita) would be no task at all.
            alike = sum(one == other for one, other in labels.values())
            if len(labels) < FEWEST or top not in labels or alike > len(labels) / 4:
                continue
            used |= set(part)
            number += 1
            first, second = (
                _one_side(making, hierarchy, {c: pair[side] for c, pair in labels.items()}, *how)
                for side, how in enumerate(((FIRST, "en"), (SECOND, language)))
            )
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                LANGUAGES[language],
                {
                    FIRST: making.save(first[0], f"{item_id}-a"),
                    SECOND: making.save(second[0], f"{item_id}-b"),
                },
                f"Match {FIRST} with {SECOND}. The labels of {FIRST} are in English, those of "
                f"{SECOND} in {LANGUAGES[language]}. Keep only the pairs that mean the same "
                f"(relation same), each with the class of {FIRST} first.",
                {"pairs": [f"{first[1][c]} = {second[1][c]}" for c in labels]},
            )

    def perform(self, work: Work) -> Answer:
        """Let the matcher match, or match by words."""

        work.add_ontologies()
        if work.condition == BASELINE:
            # (Where no two names are alike, the command keeps no alignment.)
            words = ("alignment", "match", FIRST, SECOND, "--method", "words")
            work.project.run(*words, must_work=False)
            return Answer({"pairs": written(work.project.alignments())})
        run = work.project.run_agent("matcher", work.item.goal, work.the_model(), work.limits)
        return Answer({"pairs": written(work.project.alignments(run.caller))}, (run,))

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Precision, recall and F1 of the pairs."""

        return overlap(given.get("pairs", []), item.gold["pairs"]).as_scores()


def _two_labels(graph: Graph, thing: URIRef, language: str) -> tuple[str, str]:
    """Return the English label and the one in the other language; "" where there is none."""

    one, other = label_in(graph, thing, "en"), label_in(graph, thing, language)
    return without_a_code(one), without_a_code(other)


def _one_side(
    making: Making, hierarchy: Hierarchy, labels: dict[URIRef, str], name: str, language: str
) -> tuple[Graph, dict[URIRef, URIRef]]:
    """Write a part of an ontology with one label for each class, under numbers of its own."""

    namespace = Namespace(f"http://example.org/{name}#")
    order = list(labels)
    making.rng.shuffle(order)
    called = {c: namespace[f"C{n:03d}"] for n, c in enumerate(order, start=1)}
    graph = Graph()
    graph.add((URIRef(str(namespace).rstrip("#")), RDF.type, OWL.Ontology))
    for old, new in called.items():
        graph.add((new, RDF.type, OWL.Class))
        graph.add((new, RDFS.label, Literal(labels[old], lang=language)))
        for above in hierarchy.superclasses[old]:
            if above in called:
                graph.add((new, RDFS.subClassOf, called[above]))
    return graph, called
