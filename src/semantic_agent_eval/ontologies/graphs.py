"""Helpers for the graph of an ontology: look into it, take something out, compare two states.

Three parts:

* **Looking**: the classes, their labels, the hierarchy as the file states it
  (``Hierarchy``). Nothing is inferred: only named superclasses count.
* **Changing**: ``remove_entity`` takes a class out with everything that refers to it, so that
  nothing in the file gives a hidden class away.
* **Comparing**: ``signatures`` writes every statement of a graph as one line of text. A
  statement about a formula (a restriction, a list) is written with the whole formula in it,
  because its inner nodes have no names. Two graphs say the same if their lines are the same,
  and the lines that only one of them has are the difference (``changes_between``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from rdflib import OWL, RDF, RDFS, BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import SKOS
from rdflib.term import Node

# ----- looking ---------------------------------------------------------------------------


def read_graph(file: Path) -> Graph:
    """Read an ontology file. Its form is known by its ending; ``.owl`` is RDF/XML here."""

    graph = Graph()
    graph.parse(file, format="turtle" if file.suffix == ".ttl" else "xml")
    return graph


def write_graph(graph: Graph, file: Path) -> None:
    """Write a graph as Turtle."""

    file.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(file, format="turtle", encoding="utf-8")


def local_name(iri: str) -> str:
    """Return the last part of an IRI: ``Vessel`` for ``http://example.org/a#Vessel``."""

    return iri.rstrip("/#").replace("#", "/").rsplit("/", 1)[-1]


def classes_of(graph: Graph) -> list[URIRef]:
    """Return the named classes of a graph, in the order of their IRIs."""

    return sorted({c for c in graph.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)})


def label_in(graph: Graph, thing: URIRef, language: str) -> str:
    """Return the label of a thing in a language, or "" if it has none."""

    for predicate in (RDFS.label, SKOS.prefLabel):
        found = sorted(
            str(o)
            for o in graph.objects(thing, predicate)
            if isinstance(o, Literal) and o.language == language
        )
        if found:
            return found[0]
    return ""


def label_of(graph: Graph, thing: URIRef, language: str = "en") -> str:
    """Return the label of a thing in a language, or its local name if it has none."""

    return label_in(graph, thing, language) or local_name(thing)


def without_a_code(label: str) -> str:
    """Take the number off a label of CIDOC-CRM: ``Person`` for ``E21 Person``."""

    return re.sub(r"^[EP]\d+[a-z]?\s+", "", label)


@dataclass(frozen=True)
class Hierarchy:
    """The named classes of an ontology and which stands below which, as the file states it."""

    superclasses: dict[URIRef, tuple[URIRef, ...]]  # the direct ones, of every class
    subclasses: dict[URIRef, tuple[URIRef, ...]]

    @classmethod
    def of(cls, graph: Graph) -> Hierarchy:
        """Read the hierarchy out of a graph."""

        classes = classes_of(graph)
        known = set(classes)
        above: dict[URIRef, list[URIRef]] = {c: [] for c in classes}
        below: dict[URIRef, list[URIRef]] = {c: [] for c in classes}
        for child in classes:
            for parent in sorted(
                o for o in graph.objects(child, RDFS.subClassOf) if isinstance(o, URIRef)
            ):
                if parent in known and parent != child:
                    above[child].append(parent)
                    below[parent].append(child)
        return cls({c: tuple(v) for c, v in above.items()}, {c: tuple(v) for c, v in below.items()})

    def ancestors(self, thing: URIRef) -> list[URIRef]:
        """Return every class above ``thing``, the nearest first."""

        return self._reach(thing, self.superclasses)

    def descendants(self, thing: URIRef) -> list[URIRef]:
        """Return every class below ``thing``, the nearest first."""

        return self._reach(thing, self.subclasses)

    def siblings(self, thing: URIRef) -> list[URIRef]:
        """Return the other classes that stand directly below a superclass of ``thing``."""

        found = {c for p in self.superclasses[thing] for c in self.subclasses[p]} - {thing}
        return sorted(found)

    def leaves(self) -> list[URIRef]:
        """Return the classes that have no subclass."""

        return sorted(c for c, below in self.subclasses.items() if not below)

    @staticmethod
    def _reach(start: URIRef, step: dict[URIRef, tuple[URIRef, ...]]) -> list[URIRef]:
        found: list[URIRef] = []
        level = list(step[start])
        while level:
            fresh = [c for c in dict.fromkeys(level) if c not in found and c != start]
            found += fresh
            level = [further for c in fresh for further in step[c]]
        return found


class Names:
    """Finds the thing that a model named: by its IRI, its local name, or any of its labels.

    Case and the difference between spaces, hyphens and underscores do not count. A name that
    two things share finds nothing: a guess would be a guess of ours.
    """

    def __init__(self, graph: Graph) -> None:
        found: dict[str, set[str]] = {}
        for thing in {s for s in graph.subjects() if isinstance(s, URIRef)}:
            names = {str(thing), local_name(thing)}
            for predicate in (RDFS.label, SKOS.prefLabel, SKOS.altLabel):
                names |= {str(o) for o in graph.objects(thing, predicate)}
            for name in names:
                found.setdefault(self._key(name), set()).add(str(thing))
        self._things = {key: things.pop() for key, things in found.items() if len(things) == 1}

    def find(self, name: str) -> str | None:
        """Return the IRI of the thing called ``name``, or None."""

        return self._things.get(self._key(name))

    @staticmethod
    def _key(name: str) -> str:
        cleaned = name.strip().strip("`\"'“”<>.*").replace("_", " ").replace("-", " ")
        return " ".join(cleaned.split()).casefold()


# ----- changing --------------------------------------------------------------------------


def remove_with_formula(graph: Graph, node: Node) -> None:
    """Remove every statement about ``node``, and the nameless nodes that hang from it."""

    for predicate, value in list(graph.predicate_objects(node)):
        graph.remove((node, predicate, value))
        if isinstance(value, BNode) and not any(graph.subjects(None, value)):
            remove_with_formula(graph, value)


def remove_statement(graph: Graph, subject: Node, predicate: Node, value: Node) -> None:
    """Remove one statement; if it is about a formula, the formula goes with it."""

    graph.remove((subject, predicate, value))
    if isinstance(value, BNode) and not any(graph.subjects(None, value)):
        remove_with_formula(graph, value)


def remove_entity(graph: Graph, thing: URIRef) -> None:
    """Take ``thing`` out of a graph, with everything that refers to it.

    A statement that only holds with the thing (a restriction on it, say) is removed whole. A
    list of classes that are disjoint with each other only loses this one member.
    """

    remove_with_formula(graph, thing)
    for subject, predicate in list(graph.subject_predicates(thing)):
        if not isinstance(subject, BNode):
            graph.remove((subject, predicate, thing))
        elif not _left_out_of_a_disjointness(graph, subject, thing):
            _remove_what_holds(graph, subject)


def _left_out_of_a_disjointness(graph: Graph, cell: BNode, thing: URIRef) -> bool:
    """If the list cell belongs to an owl:AllDisjointClasses, make the list without ``thing``."""

    head: Node = cell
    while (before := next(graph.subjects(RDF.rest, head), None)) is not None:
        head = before
    owner = next(graph.subjects(OWL.members, head), None)
    if owner is None:
        return False
    members = [m for m in Collection(graph, head) if m != thing]
    graph.remove((owner, OWL.members, head))
    remove_with_formula(graph, head)
    if len(members) < 2:  # one class alone is disjoint with nothing
        remove_with_formula(graph, owner)
        return True
    fresh = BNode()
    Collection(graph, fresh, members)
    graph.add((owner, OWL.members, fresh))
    return True


def _remove_what_holds(graph: Graph, inner: BNode) -> None:
    """Remove the whole statement that a nameless node is a part of."""

    holders = list(graph.subject_predicates(inner))
    if not holders:  # the top of a formula that nothing names: the formula itself goes
        remove_with_formula(graph, inner)
        return
    for subject, predicate in holders:
        if isinstance(subject, BNode):
            _remove_what_holds(graph, subject)
        else:
            remove_statement(graph, subject, predicate, inner)


def remove_texts_that_name(graph: Graph, names: Iterable[str]) -> int:
    """Take out the comments and definitions in which one of ``names`` stands; say how many.

    The scope note of a class often names another one ("see E21 Person"). Left in, it would give
    a hidden class away.
    """

    wanted = [name.casefold() for name in names if name]
    found = [
        (thing, predicate, text)
        for predicate in (RDFS.comment, SKOS.definition, SKOS.scopeNote)
        for thing, text in graph.subject_objects(predicate)
        if any(name in str(text).casefold() for name in wanted)
    ]
    for statement in found:
        graph.remove(statement)
    return len(found)


# ----- comparing -------------------------------------------------------------------------


def signatures(graph: Graph) -> Counter[str]:
    """Write every statement of a graph as one line; a formula stands whole in its line."""

    lines: Counter[str] = Counter()
    for subject in set(graph.subjects()):
        if isinstance(subject, URIRef):
            for predicate, value in graph.predicate_objects(subject):
                lines[f"{subject.n3()} {predicate.n3()} {_written(graph, value)}"] += 1
        elif not any(graph.subjects(None, subject)):
            lines[_written(graph, subject)] += 1  # a formula that stands alone
    return lines


def _written(graph: Graph, node: Node) -> str:
    if not isinstance(node, BNode):
        return node.n3()
    if (node, RDF.first, None) in graph:
        members = [_written(graph, m) for m in Collection(graph, node)]
        return "( " + " ".join(sorted(members)) + " )"
    inner = sorted(f"{p.n3()} {_written(graph, o)}" for p, o in graph.predicate_objects(node))
    return "[ " + " ; ".join(inner) + " ]"


@dataclass(frozen=True)
class Changes:
    """What was added to a graph and what was taken out of it, as lines of ``signatures``."""

    added: tuple[str, ...]
    removed: tuple[str, ...]


def changes_between(before: Graph, after: Graph) -> Changes:
    """Say what has to be done to ``before`` to get ``after``."""

    old, new = signatures(before), signatures(after)
    return Changes(tuple(sorted((new - old).elements())), tuple(sorted((old - new).elements())))


def named_things(graph: Graph) -> Iterator[URIRef]:
    """Go through everything a graph says something about and that has a name."""

    yield from sorted({s for s in graph.subjects() if isinstance(s, URIRef)})
