"""Questions about a synthetic ontology, each with its right answer and the query that gives it.

Two tasks use them. ``questions`` asks for the answer; ``sparql`` asks for the query. The right
answer is what the query here gives on the ontology; the tests hold it against the answer that
follows from how the ontology was made.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from rdflib import Graph
from rdflib.query import ResultRow

from semantic_agent_eval.ontologies.synthetic import PROPERTIES, Synthetic
from semantic_agent_eval.tasks.base import Making


@dataclass(frozen=True)
class Question:
    """A question, the query that answers it, and what the answer is: things, or a number."""

    kind: str
    asked: str
    query: str
    number: bool = False


# How many things an answer may have: a longer list says more about patience than about skill.
MOST = 15


def questions_about(making: Making, base: Synthetic) -> Iterator[tuple[Question, list[str]]]:
    """Go on asking, kind after kind; each question with its right answer."""

    graph = base.graph()
    while True:
        for kind, ask in KINDS.items():
            for _ in range(30):  # some choices give no answer, or too long a one: choose again
                query, asked, number = ask(making, base)
                right = answers(graph, query)
                if 0 < len(right) <= MOST and (not number or right != ["0"]):
                    yield Question(kind, asked, query, number), right
                    break


def answers(graph: Graph, query: str) -> list[str]:
    """Run a SELECT query, and return the values of its first column, each once."""

    rows = graph.query(query)
    if rows.type != "SELECT":
        raise ValueError("the query is not a SELECT query")
    found = {str(row[0]) for row in rows if isinstance(row, ResultRow) and row[0] is not None}
    return sorted(found)


# What one kind of question is made of: the query, the question, and whether a number is wanted.
Asked = tuple[str, str, bool]


def _class(making: Making, base: Synthetic, *, inner: bool) -> tuple[str, str]:
    """Choose a class: its IRI and its label. An inner one has subclasses."""

    fitting = [c for c in base.concepts if c.features and (not inner or base.children(c.iri))]
    chosen = making.rng.choice(fitting)
    return f"<{chosen.iri}>", chosen.label


def _site(making: Making, base: Synthetic) -> tuple[str, str]:
    iri, label = making.rng.choice(base.sites)
    return f"<{iri}>", label


def _direct(making: Making, base: Synthetic) -> Asked:
    iri, label = _class(making, base, inner=True)
    return (
        f"SELECT ?c WHERE {{ ?c rdfs:subClassOf {iri} }}",
        f"Which classes are direct subclasses of '{label}'?",
        False,
    )


def _all_below(making: Making, base: Synthetic) -> Asked:
    iri, label = _class(making, base, inner=True)
    return (
        f"SELECT ?c WHERE {{ ?c rdfs:subClassOf+ {iri} }}",
        f"Which classes stand below '{label}', at any depth?",
        False,
    )


def _feature(making: Making, base: Synthetic) -> Asked:
    written = sorted({(f.facet, f.value) for c in base.concepts for f in base.own_features(c)})
    facet, value = making.rng.choice(written)
    name, says = PROPERTIES[facet]
    return (
        f"SELECT ?c WHERE {{ ?c a owl:Class ; rdfs:subClassOf* ?d . ?d rdfs:subClassOf ?r . "
        f"?r owl:onProperty :{name} ; owl:someValuesFrom :{value} }}",
        f"Which classes are {says} {value}, by a restriction of their own or of a class above "
        "them?",
        False,
    )


def _of_a_kind(making: Making, base: Synthetic) -> Asked:
    iri, label = _class(making, base, inner=True)
    return (
        f"SELECT ?o WHERE {{ ?o a ?k . ?k rdfs:subClassOf* {iri} }}",
        f"Which objects are of the kind '{label}', or of a kind below it?",
        False,
    )


def _at_a_site(making: Making, base: Synthetic) -> Asked:
    iri, label = _site(making, base)
    return (
        f"SELECT ?o WHERE {{ ?o :foundAt {iri} }}",
        f"Which objects were found at {label}?",
        False,
    )


def _of_a_kind_at_a_site(making: Making, base: Synthetic) -> Asked:
    iri, label = _class(making, base, inner=True)
    site, where = _site(making, base)
    return (
        f"SELECT ?o WHERE {{ ?o :foundAt {site} ; a ?k . ?k rdfs:subClassOf* {iri} }}",
        f"Which objects of the kind '{label}', or of a kind below it, were found at {where}?",
        False,
    )


def _not_recorded(_making: Making, _base: Synthetic) -> Asked:
    return (
        "SELECT ?o WHERE { ?o :yearFound ?y . FILTER NOT EXISTS { ?o :foundAt ?s } }",
        "For which objects does the ontology not say where they were found?",
        False,
    )


def _how_many(making: Making, base: Synthetic) -> Asked:
    iri, label = _class(making, base, inner=True)
    return (
        f"SELECT (COUNT(DISTINCT ?o) AS ?n) WHERE {{ ?o a ?k . ?k rdfs:subClassOf* {iri} }}",
        f"How many objects are of the kind '{label}', or of a kind below it?",
        True,
    )


def _latest(making: Making, base: Synthetic) -> Asked:
    iri, label = _site(making, base)
    return (
        f"SELECT ?o WHERE {{ ?o :foundAt {iri} ; :yearFound ?y . FILTER NOT EXISTS "
        f"{{ ?x :foundAt {iri} ; :yearFound ?z . FILTER(?z > ?y) }} }}",
        f"Which object found at {label} was found last, that is, in the latest year? If several "
        "were found in that year, name them all.",
        False,
    )


KINDS: dict[str, Callable[[Making, Synthetic], Asked]] = {
    "direct subclasses": _direct,
    "all below": _all_below,
    "feature": _feature,
    "objects of a kind": _of_a_kind,
    "objects at a site": _at_a_site,
    "kind and site": _of_a_kind_at_a_site,
    "not recorded": _not_recorded,
    "how many": _how_many,
    "latest": _latest,
}
