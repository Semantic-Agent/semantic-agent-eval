"""Two ontologies of one world: what they share is known, because both were made from it.

Each lacks some classes of the other, they say things in different words, and only some of their
labels agree. A few labels are false friends: the same word for two different things. Two classes
mean the same exactly if their features are the same.
"""

from __future__ import annotations

import random
from collections.abc import Collection
from dataclasses import replace

from rdflib import Namespace, URIRef

from semantic_agent_eval.ontologies.synthetic import Concept, Names, Synthetic, invented_words


def share_of_labels(names: Names) -> float:
    """How many labels two ontologies share: few invented ones, most of the plain ones."""

    return 0.3 if names == "invented" else 0.7


def without_some(rng: random.Random, world: Synthetic, share: float) -> Synthetic:
    """Leave some classes out, chosen by chance; never the root or a class directly below it."""

    below_the_top = [c.iri for c in world.concepts if len(c.features) > 1]
    return without(world, set(rng.sample(below_the_top, round(len(below_the_top) * share))))


def without(world: Synthetic, gone: Collection[URIRef]) -> Synthetic:
    """Leave these classes out. A class whose superclass is gone goes to the next one above."""

    def kept_above(concept: Concept) -> URIRef | None:
        parent = concept.parent
        while parent is not None and parent in gone:
            parent = world.concept(parent).parent
        return parent

    kept = tuple(replace(c, parent=kept_above(c)) for c in world.concepts if c.iri not in gone)
    return replace(world, concepts=kept, _by_iri={})


def in_other_words(rng: random.Random, world: Synthetic, name: str, *, same: float) -> Synthetic:
    """Make an ontology called ``name`` that says the same in other words.

    Its classes get other labels, but for a share of them; a few of these mislead.
    """

    namespace = Namespace(f"http://example.org/{name}#")
    taken = {c.label for c in world.concepts}
    words = invented_words(rng, taken)
    renamed = [c for c in world.concepts if rng.random() >= same]
    labels = {c.iri: next(words) for c in renamed}
    # False friends: a renamed class gets the label that another renamed class had before.
    misled = rng.sample(renamed, len(renamed) // 8)
    for concept, other in zip(misled, misled[1:] + misled[:1], strict=True):
        if concept != other:
            labels[concept.iri] = other.label

    def moved(iri: URIRef) -> URIRef:
        label = labels.get(iri, world.concept(iri).label)
        return namespace["".join(w.capitalize() for w in label.split())]

    concepts = tuple(
        Concept(
            moved(c.iri),
            labels.get(c.iri, c.label),
            c.features,
            moved(c.parent) if c.parent is not None else None,
        )
        for c in world.concepts
    )
    return Synthetic(name, namespace, concepts, definitions_otherwise=True)
