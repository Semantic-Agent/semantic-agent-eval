"""The material: synthetic ontologies, and what is done to a graph."""

from __future__ import annotations

import random
from pathlib import Path

from rdflib import RDFS, Graph, URIRef

from semantic_agent_eval.ontologies.graphs import (
    Hierarchy,
    Names,
    changes_between,
    classes_of,
    local_name,
    read_graph,
    remove_entity,
    signatures,
    write_graph,
)
from semantic_agent_eval.ontologies.synthetic import make_synthetic
from semantic_agent_eval.settings import ROOT

PIZZA = "http://www.co-ode.org/ontologies/pizza/pizza.owl#"


def test_the_same_seed_gives_the_same_ontology() -> None:
    one, two = (make_synthetic(random.Random(7), size=30, objects=10) for _ in range(2))

    assert signatures(one.graph()) == signatures(two.graph())
    other = make_synthetic(random.Random(8), size=30, objects=10)
    assert signatures(one.graph()) != signatures(other.graph())


def test_a_class_stands_below_another_exactly_if_it_has_all_its_features() -> None:
    """This is what makes the right answers right."""

    for seed in range(5):
        made = make_synthetic(random.Random(seed), size=60)
        hierarchy = Hierarchy.of(made.graph())
        for one in made.concepts:
            by_features = {
                other.iri
                for other in made.concepts
                if other != one and set(other.features) < set(one.features)
            }
            assert set(hierarchy.ancestors(one.iri)) == by_features


def test_no_two_classes_mean_the_same() -> None:
    for names in ("invented", "plain"):
        made = make_synthetic(random.Random(3), size=120, names=names)

        assert len({frozenset(c.features) for c in made.concepts}) == 120
        assert len({c.label for c in made.concepts}) == 120
        assert len({c.definition(otherwise=True) for c in made.concepts}) == 120


def test_an_invented_name_says_nothing_and_the_two_wordings_differ() -> None:
    made = make_synthetic(random.Random(3), size=20)
    deep = next(c for c in made.concepts if len(c.features) > 1)

    assert all(f.value.lower() not in deep.label for f in deep.features)
    assert deep.definition() != deep.definition(otherwise=True)


def test_a_neutral_iri_does_not_hold_the_label() -> None:
    made = make_synthetic(random.Random(3), size=20, neutral=True)

    assert all(c.label.lower() not in c.iri.lower() for c in made.concepts)


def test_a_removed_class_leaves_no_trace_in_pizza() -> None:
    graph = read_graph(ROOT / "data" / "pizza.owl")
    hidden = URIRef(PIZZA + "ParmesanTopping")
    disjoint_before = len(classes_of(graph))

    remove_entity(graph, hidden)

    assert hidden not in graph.all_nodes()
    assert len(classes_of(graph)) == disjoint_before - 1
    # The other cheeses are still disjoint with each other: the list lost one member only.
    text = "\n".join(signatures(graph))
    assert "AllDisjointClasses" in text
    assert any("GorgonzolaTopping" in line and "MozzarellaTopping" in line for line in
               text.splitlines() if "members" in line)  # fmt: skip


def test_the_difference_of_two_graphs_holds_whole_formulas(tmp_path: Path) -> None:
    made = make_synthetic(random.Random(4), size=20, axioms=True)
    before, after = made.graph(), made.graph()
    concept = next(c for c in made.concepts if made.own_features(c))
    for value in list(after.objects(concept.iri, RDFS.subClassOf)):
        if not isinstance(value, URIRef):
            remove_the(after, concept.iri, value)

    changes = changes_between(before, after)

    assert changes.added == ()
    assert len(changes.removed) == 1
    assert "someValuesFrom" in changes.removed[0]
    # Written and read again, a graph says the same, though its nameless nodes have other names.
    write_graph(before, tmp_path / "a.ttl")
    assert changes_between(before, read_graph(tmp_path / "a.ttl")).added == ()


def remove_the(graph: Graph, subject: URIRef, value: object) -> None:
    """Remove a restriction of a class, with what hangs from it."""

    from semantic_agent_eval.ontologies.graphs import remove_statement

    remove_statement(graph, subject, RDFS.subClassOf, value)  # type: ignore[arg-type]


def test_a_thing_is_found_by_any_of_its_names() -> None:
    names = Names(read_graph(ROOT / "data" / "pizza.owl"))

    for said in ("ParmesanTopping", "`parmezan topping`", f"<{PIZZA}ParmesanTopping>", "PARMEZAN"):
        found = names.find(said)
        if said != "`parmezan topping`":  # written in one word in Pizza
            assert found == PIZZA + "ParmesanTopping", said
    assert names.find("no such thing") is None


def test_the_last_part_of_an_iri() -> None:
    assert local_name("http://example.org/a#Vessel") == "Vessel"
    assert local_name("http://example.org/a/Vessel/") == "Vessel"
