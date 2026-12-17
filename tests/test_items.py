"""The items: are the right answers right, and does nothing give them away?"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from rdflib import OWL, RDFS, URIRef

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import Item, load_set, save_set
from semantic_agent_eval.ontologies.graphs import Hierarchy, Names, label_of, read_graph
from semantic_agent_eval.ontologies.sources import Source
from semantic_agent_eval.ontologies.synthetic import Names as NameStyle
from semantic_agent_eval.ontologies.synthetic import Synthetic
from semantic_agent_eval.settings import ROOT
from semantic_agent_eval.tasks import TASKS
from semantic_agent_eval.tasks.asking import answers, questions_about
from semantic_agent_eval.tasks.base import Making, answer_line, listed
from semantic_agent_eval.tasks.quality import misspelled
from semantic_agent_eval.tasks.sparql import query_in, run_safely


def making(
    folder: Path, *, source: Source = "synthetic", names: NameStyle = "invented", **other: Any
) -> Making:
    """Say what items are made from."""

    values = {"seed": 5, "count": 12, "size": 40, "language": "pt", **other}
    return Making(folder=folder, source=source, names=names, root=ROOT, crm=None, **values)


def made(task: str, folder: Path, **wanted: Any) -> list[Item]:
    """Make the items of a task."""

    return list(TASKS[task].make(making(folder, **wanted)))


@pytest.mark.parametrize("task", list(TASKS))
def test_every_task_makes_the_same_items_again(task: str, tmp_path: Path) -> None:
    source: Source = TASKS[task].sources[0]

    first = made(task, tmp_path / "a", source=source, count=6)
    second = made(task, tmp_path / "b", source=source, count=6)

    assert first == second
    assert len({item.id for item in first}) == len(first) > 0
    for item in first:
        for file in item.ontologies.values():
            assert (tmp_path / "a" / file).is_file()


@pytest.mark.parametrize("task", list(TASKS))
def test_no_answer_scores_nothing(task: str, tmp_path: Path) -> None:
    for item in made(task, tmp_path, source=TASKS[task].sources[0], count=6):
        assert TASKS[task].score(item, {})[TASKS[task].main] == 0.0


def test_a_hidden_class_is_gone_and_its_place_is_still_there(tmp_path: Path) -> None:
    for source in ("synthetic", "pizza"):
        for item in made("placement", tmp_path, source=source):
            if item.kind != "new concept":
                continue
            ((name, file),) = item.ontologies.items()
            graph = read_graph(tmp_path / file)
            label = item.goal.split("'")[1]
            assert Names(graph).find(label) is None, name
            assert (URIRef(item.gold["superclass"]), None, None) in graph
            if source == "synthetic":  # a real name may hold that of its superclass
                assert label_of(graph, URIRef(item.gold["superclass"])) not in item.goal


def test_a_hidden_statement_is_gone_and_its_classes_are_not(tmp_path: Path) -> None:
    items = made("completion", tmp_path, source="pizza")

    assert Counter(item.kind for item in items) == {"subclass": 4, "superclass": 4, "neither": 4}
    for item in items:
        hierarchy = Hierarchy.of(read_graph(tmp_path / item.ontologies["pizza"]))
        one, two = (URIRef(iri) for iri in item.setup["pair"])
        assert two not in hierarchy.ancestors(one)
        assert one not in hierarchy.ancestors(two)


def test_a_class_defined_by_a_formula_is_never_the_wrong_answer(tmp_path: Path) -> None:
    """Margherita is a CheeseyPizza, though Pizza does not say so: "neither" would be wrong."""

    items = made("completion", tmp_path, source="pizza", count=90)
    graph = read_graph(ROOT / "data" / "pizza.owl")

    for item in items:
        if item.kind == "neither":
            other = URIRef(item.setup["pair"][1])
            assert (other, OWL.equivalentClass, None) not in graph


def test_no_label_looks_misspelled_by_itself(tmp_path: Path) -> None:
    base = next(making(tmp_path, size=100).synthetic(axioms=True))
    labels = {str(o) for o in base.graph().objects(None, RDFS.label)}

    assert "small size" in labels or "large size" in labels
    assert not {"smallsize", "largesize"} & labels


def test_the_reference_alignment_pairs_what_means_the_same(tmp_path: Path) -> None:
    (item,) = made("matching", tmp_path, count=1)
    first, second = (read_graph(tmp_path / f) for f in item.ontologies.values())
    pairs = [tuple(URIRef(i) for i in line.split(" = ")) for line in item.gold["pairs"]]

    same_label = [a for a, b in pairs if label_of(first, a) == label_of(second, b)]
    assert 0 < len(same_label) < len(pairs) / 2  # few names agree
    # False friends: a label that stands in both, for two different things.
    by_label = {label_of(second, b): b for _, b in pairs}
    partner: dict[URIRef, URIRef] = {a: b for a, b in pairs}
    misleading = [
        a for a, b in pairs if by_label.get(label_of(first, a), b) != partner[a]
    ]  # fmt: skip
    assert misleading
    # Nothing but the pairs can be told from the IRIs: the two ontologies share none.
    assert not set(first.all_nodes()) & set(second.all_nodes()) & {a for p in pairs for a in p}


def test_the_reference_queries_agree_with_how_the_ontology_was_made(tmp_path: Path) -> None:
    """The right answers come from queries. Here they are worked out without one."""

    asking = making(tmp_path, seed=9)
    base = next(asking.synthetic(axioms=True, objects=40))
    seen: Counter[str] = Counter()
    for question, right in questions_about(asking, base):
        expected = by_hand(base, question.kind, question.query)
        if expected is not None:
            assert set(right) == expected, question.asked
            seen[question.kind] += 1
        if sum(seen.values()) > 60:
            break
    assert len(seen) == 8


def by_hand(base: Synthetic, kind: str, query: str) -> set[str] | None:
    """Work the answer out from the features of the classes."""

    named = [URIRef(part.split(">")[0]) for part in query.split("<")[1:] if part.startswith("http")]
    classes = {c.iri: c for c in base.concepts}
    top = next((classes[i] for i in named if i in classes), None)
    site = next((i for i in named if i in dict(base.sites)), None)
    below = {c.iri for c in base.concepts if top and set(top.features) <= set(c.features)}
    if kind == "direct subclasses":
        return {str(c.iri) for c in base.concepts if top and c.parent == top.iri}
    if kind == "all below":
        return {str(i) for i in below} - {str(named[0])}
    if kind == "feature":
        value = query.split("someValuesFrom :")[1].split()[0]
        return {str(c.iri) for c in base.concepts if any(f.value == value for f in c.features)}
    if kind == "objects of a kind":
        return {str(o.iri) for o in base.objects if o.kind in below}
    if kind == "objects at a site":
        return {str(o.iri) for o in base.objects if o.site == site}
    if kind == "kind and site":
        return {str(o.iri) for o in base.objects if o.kind in below and o.site == site}
    if kind == "not recorded":
        return {str(o.iri) for o in base.objects if o.site is None}
    if kind == "how many":
        return {str(sum(1 for o in base.objects if o.kind in below))}
    return None


def test_claims_of_the_three_kinds_are_what_they_say(tmp_path: Path) -> None:
    for item in made("claims", tmp_path):
        graph = read_graph(tmp_path / item.ontologies["artefacts"])
        hierarchy = Hierarchy.of(graph)
        one, two = (URIRef(i) for i in item.setup["claim"])
        ups = [{c, *hierarchy.ancestors(c)} for c in (one, two)]
        excluded = any(
            (a, OWL.disjointWith, b) in graph or (b, OWL.disjointWith, a) in graph
            for a in ups[0]
            for b in ups[1]
        )
        verdict = "stated" if two in ups[0] else "contradicted" if excluded else "not stated"
        assert verdict == item.kind


def test_errors_are_put_in_and_described(tmp_path: Path) -> None:
    (item,) = made("quality", tmp_path, count=1, size=30)

    kinds = {e["kind"]: e["lines"] for e in item.gold["errors"]}
    assert len(kinds) == 4
    assert [len(kinds[k]) for k in ("missing label", "misspelled label")] == [1, 2]
    assert misspelled("clay vessel") != "clay vessel"
    assert sorted(misspelled("clay vessel")) == sorted("clay vessel")


def test_a_set_is_read_as_it_was_written(tmp_path: Path) -> None:
    items = made("search", tmp_path, count=3)

    save_set(tmp_path, "search", {"seed": 5}, items)
    again = load_set(tmp_path)

    assert list(again.items) == items
    with pytest.raises(EvalError, match="is not a set of items"):
        load_set(tmp_path / "nowhere")


def test_the_line_of_an_answer() -> None:
    assert answer_line("I think so.\n**ANSWER:** a; b") == "a; b"
    assert answer_line("ANSWER: one\n...\nAnswer: two.") == "two."
    assert answer_line("no line at all") is None
    assert listed("a; b ;; none") == ["a", "b"]


def test_the_query_in_an_answer() -> None:
    assert query_in("Here:\n```sparql\nSELECT ?x {}\n```\nDone.") == "SELECT ?x {}"
    assert query_in("select ?x {}") == "select ?x {}"
    assert query_in("I cannot.") == ""


def test_a_query_of_a_model_cannot_leave_this_machine(tmp_path: Path) -> None:
    asking = making(tmp_path)
    base = next(asking.synthetic())
    file = tmp_path / asking.save(base.graph(), "a")

    found, problem = run_safely(file, "SELECT ?s WHERE { ?s a <http://x.org/service> }")
    assert (found, problem) == ([], "")  # the word stands in an IRI only
    for bad in (
        "SELECT ?s { SERVICE <http://x.org/> { ?s ?p ?o } }",
        "SELECT ?s FROM <http://x.org/a> { ?s ?p ?o }",
    ):
        assert "not run" in run_safely(file, bad)[1]
    assert run_safely(file, "SELECT oops")[1]
    assert answers(base.graph(), "SELECT (1 AS ?n) {}") == ["1"]
