"""Quality control: are errors in an ontology found, and put right?

A use case in which two agents work one after the other. Four errors are put into a synthetic
ontology, of four kinds:

* a misspelled label;
* a missing label;
* a superclass that contradicts the definition;
* a restriction that contradicts the definition.

The ``explorer`` is asked to find them, without being told how many there are. What it answers
goes to the ``editor``, which corrects it. The right answer is the ontology as it was before.

The baseline finds what a query can find: the missing labels.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

from rdflib import OWL, RDF, RDFS, Graph, Literal

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import mean, overlap
from semantic_agent_eval.ontologies.graphs import changes_between
from semantic_agent_eval.ontologies.synthetic import FACETS, Concept, Synthetic
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import (
    BASELINE,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
    found_things,
)
from semantic_agent_eval.tasks.changing import as_lines, let_the_editor

_WITHOUT_A_LABEL = """CONSTRUCT { ?c a owl:Class } WHERE { ?c a owl:Class .
FILTER(isIRI(?c)) FILTER NOT EXISTS { ?c rdfs:label ?l . FILTER(lang(?l) = "en") } }"""


@dataclass(frozen=True)
class Error:
    """One error that was put in: in which class, of what kind, and what changed."""

    thing: str
    kind: str
    lines: list[str]  # what has to change to put it right


class Quality(Task):
    """See the top of this file."""

    name = "quality"
    group = "use case"
    question = "Are errors in an ontology found, and put right without harm?"
    done_by = "agents explorer and editor"
    limits = Limits(steps=60, seconds=1800)
    size = 30
    by_a_line = True
    main = "repaired"
    enough: ClassVar[dict[str, float]] = {"repaired": 0.75}

    def make(self, making: Making) -> Iterator[Item]:
        """Put four errors into a new ontology for each item."""

        for number, base in zip(
            range(1, making.count + 1), _each_once(making.synthetic(axioms=True)), strict=False
        ):
            graph = base.graph()
            errors = _put_errors_in(making, base, graph)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(graph, item_id)},
                f"Check the ontology {base.name} for errors. Look at every class. An error is: a "
                "label that is misspelled, a class without an English label, a superclass that "
                "contradicts the definition of the class, or a restriction that contradicts it. "
                "Name each class that has an error, and say what is wrong and what would be right. "
                + ask_for_a_line("the names of these classes, separated by semicolons"),
                {"errors": [vars(error) for error in errors]},
            )

    def perform(self, work: Work) -> Answer:
        """Let the explorer find and the editor correct."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        names = work.names(name)
        if work.condition == BASELINE:
            work.project.run("block", "get", name, "--query", _WITHOUT_A_LABEL, must_work=False)
            found = [iri for block in work.project.blocks() for iri in block["about"]]
            return Answer({"found": found, "lines": []})

        seen = work.project.run_agent("explorer", work.item.goal, work.the_model(), work.limits)
        report = str(seen.result.get("answer", ""))
        line = answer_line(report)
        things, unknown = found_things(line, names)
        if seen.outcome != "finished" or (line is not None and not things):
            return Answer({"found": [], "unknown": unknown, "lines": []}, (seen,))
        # (Without the line it is not known which classes it named, but the editor can read it.)
        edited = let_the_editor(
            work,
            name,
            f"Correct the errors in the ontology {name} that a colleague has found, and change "
            f"nothing else. Their report:\n\n{report}",
        )
        return Answer(
            {
                "found": things,
                "unknown": unknown,
                "lines": edited.lines,
                "refused": edited.refused,
            },
            (seen, edited.run),
        )

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"found": [error["thing"] for error in item.gold["errors"]]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """How many errors were found, how many put right, and how much else was changed?"""

        errors = item.gold["errors"]
        lines = set(given.get("lines", []))
        found = overlap(given.get("found", []), [e["thing"] for e in errors])
        wanted = {line for e in errors for line in e["lines"]}
        return {
            "repaired": mean([float(set(e["lines"]) <= lines) for e in errors]),
            **found.as_scores(),
            "other_changes": float(len(lines - wanted)),
        }

    def done(self, scores: Scores) -> bool:
        """Three of the four errors put right, and nothing else changed."""

        return super().done(scores) and scores["other_changes"] == 0


def _each_once(bases: Iterator[Synthetic]) -> Iterator[Synthetic]:
    """Take each ontology once: one item spoils the whole of it."""

    last = None
    for base in bases:
        if base is not last:
            yield base
        last = base


def _put_errors_in(making: Making, base: Synthetic, graph: Graph) -> list[Error]:
    """Put one error of each kind into four classes that have nothing to do with each other."""

    rng = making.rng
    fitting = [c for c in base.concepts if len(c.features) > 1 and base.own_features(c)]
    leaves = [c for c in fitting if not base.children(c.iri)]
    moved = rng.choice(leaves)
    others = rng.sample([c for c in fitting if c != moved], 3)
    errors = []
    for kind, concept in zip(
        ("wrong superclass", "misspelled label", "missing label", "wrong restriction"),
        (moved, *others),
        strict=True,
    ):
        right = Graph() + graph
        _spoil(making, base, graph, concept, kind)
        errors.append(Error(str(concept.iri), kind, as_lines(changes_between(graph, right))))
    return errors


def _spoil(making: Making, base: Synthetic, graph: Graph, concept: Concept, kind: str) -> None:
    rng = making.rng
    label = Literal(concept.label, lang="en")
    if kind == "wrong superclass":
        elsewhere = [
            c for c in base.concepts if c.features and c.features[0] != concept.features[0]
        ]
        graph.remove((concept.iri, RDFS.subClassOf, concept.parent))
        graph.add((concept.iri, RDFS.subClassOf, rng.choice(elsewhere).iri))
    elif kind == "missing label":
        graph.remove((concept.iri, RDFS.label, label))
    elif kind == "misspelled label":
        graph.remove((concept.iri, RDFS.label, label))
        graph.add((concept.iri, RDFS.label, Literal(misspelled(concept.label), lang="en")))
    else:
        feature = base.own_features(concept)[0]
        others = [f for f in FACETS[feature.facet] if f != feature]
        # A value that the ontology has, if it has another one: an unknown one would stand out.
        known = [f for f in others if (base.namespace[f.value], RDF.type, OWL.Class) in graph]
        wrong = rng.choice(known or others)
        for node in list(graph.objects(concept.iri, RDFS.subClassOf)):
            if (node, OWL.someValuesFrom, base.namespace[feature.value]) in graph:
                graph.remove((node, OWL.someValuesFrom, None))
                graph.add((node, OWL.someValuesFrom, base.namespace[wrong.value]))


def misspelled(label: str) -> str:
    """Swap two neighbouring letters in the middle of the longest word."""

    word = max(label.split(), key=len)
    for i in range(len(word) // 2, 0, -1):
        if word[i] != word[i - 1]:
            return label.replace(word, word[: i - 1] + word[i] + word[i - 1] + word[i + 1 :])
    return label + "e"
