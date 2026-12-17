"""Synthetic ontologies: made from a seed, in any size, and unknown to every model.

**What they are about.** Invented kinds of objects in a museum. Every class is a set of
features: its form, what it is made of, what it was used for, how it is decorated, where it
comes from, and its size. A class below another has all of its features and one more::

    artefact                      (no feature)
      velmar                      vessel
        osbek                     vessel, clay
          tarnok                  vessel, clay, storage

So the right answer to every question is known by construction: a class belongs below another
exactly if it has all of the other's features. Two classes of two ontologies mean the same
exactly if their features are the same.

**Names.** With ``names="invented"`` a label says nothing (``tarnok``), and only the definition
tells what is meant. With ``names="plain"`` the label is made of the features (``clay storage
vessel``), as in many real vocabularies. The difference shows how far a result rests on names.

**Two wordings.** Every feature can be said in two ways ("made of clay", "formed from fired
earth"). The ontology uses one, and questions about it use the other, so that nobody finds the
answer by comparing words.

**What else it can hold**, if it is asked for: restrictions (``madeOf some Clay``), disjoint
siblings, and individuals: objects of these kinds, the sites they were found at, and the year.
The same hierarchy can be written as a SKOS thesaurus (``thesaurus``).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import count
from typing import Literal as OneOf

from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import SKOS

Names = OneOf["invented", "plain"]
NAMES: tuple[Names, ...] = ("invented", "plain")


@dataclass(frozen=True)
class Feature:
    """One value of a facet, in two wordings, and the word it gives to a plain label."""

    facet: str
    value: str  # the name of the class that stands for it: "Clay"
    said: str  # the wording of the ontology
    said_otherwise: str  # the wording of a question
    in_a_label: str

    @property
    def name(self) -> str:
        """The label of the class that stands for it: ``small size`` for ``SmallSize``."""

        return re.sub(r"(?<!^)(?=[A-Z])", " ", self.value).lower()


# The facets, each with its values. The form comes first: it says what an object is.
FACETS: dict[str, tuple[Feature, ...]] = {
    facet: tuple(Feature(facet, *value) for value in values)
    for facet, values in {
        "form": (
            ("Vessel", "a vessel", "a hollow object for holding things", "vessel"),
            ("Blade", "a blade", "an object with a cutting edge", "blade"),
            ("Garment", "a garment", "something worn on the body", "garment"),
            ("Instrument", "a musical instrument", "an object for making music", "instrument"),
            ("Seal", "a seal", "an object pressed into wax to leave a mark", "seal"),
            ("Lamp", "a lamp", "an object that gives light", "lamp"),
        ),
        "material": (
            ("Clay", "made of clay", "formed from fired earth", "clay"),
            ("Bronze", "made of bronze", "cast from copper and tin", "bronze"),
            ("Wood", "made of wood", "carved from timber", "wooden"),
            ("Bone", "made of bone", "cut from the skeleton of an animal", "bone"),
            ("Glass", "made of glass", "blown from molten sand", "glass"),
            ("Wool", "made of wool", "woven from the fleece of sheep", "woollen"),
        ),
        "use": (
            ("Storage", "used for storage", "meant to keep supplies", "storage"),
            ("Ritual", "used in ritual", "meant for religious ceremonies", "ritual"),
            ("Trade", "used in trade", "meant for buying and selling", "trade"),
            ("Burial", "used in burial", "placed with the dead", "burial"),
        ),
        "decoration": (
            ("Painting", "with painted decoration", "coloured on its surface", "painted"),
            ("Engraving", "with engraved decoration", "with lines cut into it", "engraved"),
            ("Gilding", "with gilded decoration", "covered in a thin layer of gold", "gilded"),
        ),
        "origin": (
            ("Coast", "from the coast", "produced beside the sea", "coastal"),
            ("Highland", "from the highlands", "produced in the mountains", "highland"),
            ("Desert", "from the desert", "produced in the arid lands", "desert"),
        ),
        "size": (
            ("SmallSize", "small enough for one hand", "no larger than a fist", "small"),
            ("LargeSize", "as tall as a person", "reaching the height of an adult", "large"),
        ),
    }.items()
}
# The property that ties a class to a feature, for each facet but the form, which the
# hierarchy itself says.
PROPERTIES = {
    "material": ("madeOf", "made of"),
    "use": ("usedIn", "used in"),
    "decoration": ("decoratedBy", "decorated by"),
    "origin": ("producedIn", "produced in"),
    "size": ("ofSize", "of size"),
}
# In which order the features of a class stand in its plain label.
_LABEL_ORDER = ("size", "origin", "decoration", "material", "use", "form")


@dataclass(frozen=True)
class Concept:
    """One class: what it is called, and the features that say what it is."""

    iri: URIRef
    label: str
    features: tuple[Feature, ...]  # in the order in which the hierarchy adds them
    parent: URIRef | None

    def definition(self, *, otherwise: bool = False) -> str:
        """Say what the class means, in the ontology's wording or in the other one."""

        if not self.features:
            return "Any object in the collection."
        said = [f.said_otherwise if otherwise else f.said for f in self.features]
        if self.features[0].facet != "form":
            said.insert(0, "an object")
        text = ", ".join(said)
        return text[0].upper() + text[1:] + "."


@dataclass(frozen=True)
class Found:
    """One individual: an object of a kind, where it was found, and in which year."""

    iri: URIRef
    label: str
    kind: URIRef
    site: URIRef | None  # None: the ontology does not say where
    year: int


@dataclass(frozen=True)
class Synthetic:
    """A synthetic ontology: its classes with their features, and how to write it as a graph."""

    name: str
    namespace: Namespace
    concepts: tuple[Concept, ...]  # a superclass stands before its subclasses
    sites: tuple[tuple[URIRef, str], ...] = ()
    objects: tuple[Found, ...] = ()
    axioms: bool = False  # restrictions are written
    disjoint: bool = False  # siblings are stated to be disjoint
    definitions_otherwise: bool = False  # the definitions use the other wording
    _by_iri: dict[URIRef, Concept] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        self._by_iri.update({c.iri: c for c in self.concepts})

    def concept(self, iri: URIRef | str) -> Concept:
        """Return the class with this IRI."""

        return self._by_iri[URIRef(iri)]

    def children(self, iri: URIRef) -> list[Concept]:
        """Return the direct subclasses of a class."""

        return [c for c in self.concepts if c.parent == iri]

    def renamed(self, name: str, rng: random.Random) -> Synthetic:
        """Return the same hierarchy under another name, with invented labels of its own."""

        namespace = Namespace(f"http://example.org/{name}#")
        words = invented_words(rng)
        labels = {c.iri: next(words) for c in self.concepts}
        iris = {old: namespace[label.capitalize()] for old, label in labels.items()}
        concepts = tuple(
            Concept(iris[c.iri], labels[c.iri], c.features, iris[c.parent] if c.parent else None)
            for c in self.concepts
        )
        return Synthetic(name, namespace, concepts)

    def graph(self) -> Graph:
        """Write the ontology as a graph."""

        graph = Graph()
        graph.bind("", self.namespace)
        graph.bind("skos", SKOS)
        graph.add((URIRef(str(self.namespace).rstrip("#")), RDF.type, OWL.Ontology))
        for concept in self.concepts:
            self._write_class(graph, concept)
        if self.axioms:
            self._write_features(graph)
        if self.disjoint:
            for concept in self.concepts:
                below = [c.iri for c in self.children(concept.iri)]
                for i, one in enumerate(below):
                    for other in below[i + 1 :]:
                        graph.add((one, OWL.disjointWith, other))
        if self.objects:
            self._write_individuals(graph)
        return graph

    def thesaurus(self) -> Graph:
        """Write the same hierarchy as a SKOS thesaurus: concepts, and no class at all."""

        graph = Graph()
        graph.bind("", self.namespace)
        graph.bind("skos", SKOS)
        scheme = URIRef(str(self.namespace).rstrip("#"))
        graph.add((scheme, RDF.type, SKOS.ConceptScheme))
        for concept in self.concepts:
            meant = concept.definition(otherwise=self.definitions_otherwise)
            graph.add((concept.iri, RDF.type, SKOS.Concept))
            graph.add((concept.iri, SKOS.prefLabel, Literal(concept.label, lang="en")))
            graph.add((concept.iri, SKOS.definition, Literal(meant, lang="en")))
            graph.add((concept.iri, SKOS.inScheme, scheme))
            if concept.parent is not None:
                graph.add((concept.iri, SKOS.broader, concept.parent))
            else:
                graph.add((concept.iri, SKOS.topConceptOf, scheme))
        return graph

    def _write_class(self, graph: Graph, concept: Concept) -> None:
        graph.add((concept.iri, RDF.type, OWL.Class))
        graph.add((concept.iri, RDFS.label, Literal(concept.label, lang="en")))
        meant = concept.definition(otherwise=self.definitions_otherwise)
        graph.add((concept.iri, SKOS.definition, Literal(meant, lang="en")))
        if concept.parent is not None:
            graph.add((concept.iri, RDFS.subClassOf, concept.parent))

    def _write_features(self, graph: Graph) -> None:
        """Write the properties, a class for each value, and a restriction for each new feature."""

        for name, label in PROPERTIES.values():
            graph.add((self.namespace[name], RDF.type, OWL.ObjectProperty))
            graph.add((self.namespace[name], RDFS.label, Literal(label, lang="en")))
        for concept in self.concepts:
            for feature in self.own_features(concept):
                value = self.namespace[feature.value]
                graph.add((value, RDF.type, OWL.Class))
                graph.add((value, RDFS.label, Literal(feature.name, lang="en")))
                restriction = BNode()
                graph.add((restriction, RDF.type, OWL.Restriction))
                graph.add((restriction, OWL.onProperty, self.property_of(feature)))
                graph.add((restriction, OWL.someValuesFrom, value))
                graph.add((concept.iri, RDFS.subClassOf, restriction))

    def property_of(self, feature: Feature) -> URIRef:
        """Return the property that ties a class to a feature."""

        return self.namespace[PROPERTIES[feature.facet][0]]

    def own_features(self, concept: Concept) -> list[Feature]:
        """Return the features that a class adds to its superclass and that a property says."""

        above = self.concept(concept.parent).features if concept.parent is not None else ()
        return [f for f in concept.features if f not in above and f.facet in PROPERTIES]

    def _write_individuals(self, graph: Graph) -> None:
        ns = self.namespace
        graph.add((ns.Site, RDF.type, OWL.Class))
        graph.add((ns.Site, RDFS.label, Literal("site", lang="en")))
        graph.add((ns.foundAt, RDF.type, OWL.ObjectProperty))
        graph.add((ns.foundAt, RDFS.label, Literal("found at", lang="en")))
        graph.add((ns.yearFound, RDF.type, OWL.DatatypeProperty))
        graph.add((ns.yearFound, RDFS.label, Literal("year found", lang="en")))
        for iri, label in self.sites:
            graph.add((iri, RDF.type, OWL.NamedIndividual))
            graph.add((iri, RDF.type, ns.Site))
            graph.add((iri, RDFS.label, Literal(label, lang="en")))
        for found in self.objects:
            graph.add((found.iri, RDF.type, OWL.NamedIndividual))
            graph.add((found.iri, RDF.type, found.kind))
            graph.add((found.iri, RDFS.label, Literal(found.label, lang="en")))
            graph.add((found.iri, ns.yearFound, Literal(found.year, datatype=XSD.integer)))
            if found.site is not None:
                graph.add((found.iri, ns.foundAt, found.site))


# ----- making one ------------------------------------------------------------------------


# What the syllables of an invented word begin and end with. Two endings in nine are empty.
_ONSETS = (*"bdfgklmnprstvz", "br", "dr", "gl", "kr", "pl", "tr")
_CODAS = ("", "", *"klmnrsx")


def invented_words(rng: random.Random, taken: set[str] | None = None) -> Iterator[str]:
    """Go on making words that mean nothing, each once: ``tarnok``, ``velmar``."""

    used = set() if taken is None else set(taken)
    while True:
        word = "".join(
            rng.choice(_ONSETS) + rng.choice("aeiou") + rng.choice(_CODAS)
            for _ in range(rng.choice([2, 2, 3]))
        )
        if 4 < len(word) < 10 and word not in used:
            used.add(word)
            yield word


def plain_label(features: tuple[Feature, ...]) -> str:
    """Make a label of the features: ``painted clay storage vessel``."""

    if not features:
        return "artefact"
    words = {f.facet: f.in_a_label for f in features}
    if "form" not in words:
        words["form"] = "object"
    return " ".join(words[facet] for facet in _LABEL_ORDER if facet in words)


def make_synthetic(
    rng: random.Random,
    *,
    size: int = 40,
    names: Names = "invented",
    name: str = "artefacts",
    axioms: bool = False,
    disjoint: bool = False,
    objects: int = 0,
    neutral: bool = False,
) -> Synthetic:
    """Make an ontology of ``size`` classes.

    The classes directly below the root differ in their form. Every other class is split by one
    facet that it does not use yet, into two to four subclasses, so siblings never overlap and
    every class has exactly one superclass.

    The IRI of a class is made of its label. With ``neutral`` it is a number (``C017``), so that it
    does not tell what the class was called at first.
    """

    namespace = Namespace(f"http://example.org/{name}#")
    words = invented_words(rng)
    numbers = count(1)

    def called(features: tuple[Feature, ...]) -> tuple[URIRef, str]:
        label = next(words) if names == "invented" else plain_label(features)
        local = "".join(w.capitalize() for w in label.split())
        return namespace[f"C{next(numbers):03d}" if neutral else local], label

    iri, label = called(())
    concepts = [Concept(iri, label, (), None)]
    open_ones = [concepts[0]]
    while len(concepts) < size and open_ones:
        # Mostly the oldest class is split, sometimes a later one: so some branches go deep.
        parent = open_ones.pop(0 if rng.random() < 0.7 else rng.randrange(len(open_ones)))
        used = {f.facet for f in parent.features}
        free = [facet for facet in FACETS if facet not in used]
        if not free:
            continue
        facet = "form" if not parent.features else rng.choice(free)
        most = len(FACETS[facet])
        how_many = most if facet == "form" else rng.randint(2, min(4, most))
        for feature in sorted(
            rng.sample(FACETS[facet], how_many), key=lambda f: FACETS[facet].index(f)
        ):
            if len(concepts) >= size:
                break
            features = (*parent.features, feature)
            iri, label = called(features)
            concepts.append(Concept(iri, label, features, parent.iri))
            open_ones.append(concepts[-1])

    sites: list[tuple[URIRef, str]] = []
    found: list[Found] = []
    if objects:
        for _ in range(max(3, objects // 8)):
            site = next(words).capitalize()
            sites.append((namespace[site], site))
        kinds = [c.iri for c in concepts if c.features]
        for number in range(1, objects + 1):
            at = rng.choice(sites)[0] if rng.random() < 0.85 else None
            found.append(
                Found(
                    namespace[f"Object{number:03d}"],
                    f"object {number:03d}",
                    rng.choice(kinds),
                    at,
                    rng.randint(1890, 2020),
                )
            )
    return Synthetic(name, namespace, tuple(concepts), tuple(sites), tuple(found), axioms, disjoint)
