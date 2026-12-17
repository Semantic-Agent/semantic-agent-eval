"""Labels: can missing labels in another language be filled in?

The labels of some classes in one language are taken out of a real ontology, and the ``editor`` is
asked to add them again. The right answers are the labels that were there. CIDOC-CRM has labels in
seven languages, Pizza in two.

A good translation may differ from the one that was hidden, so ``exact`` is strict, and
``likeness`` says how near it is in writing. The baseline copies the English label.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any, ClassVar

from rdflib import RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import likeness, mean
from semantic_agent_eval.ontologies.graphs import classes_of, label_of
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import BASELINE, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.changing import let_the_editor

# How many classes one item asks about: one run of the editor deals with them together.
CLASSES = 5
LANGUAGES = {
    "de": "German", "fr": "French", "pt": "Portuguese", "el": "Greek", "ru": "Russian",
    "zh": "Chinese",
}  # fmt: skip


class Labels(Task):
    """See the top of this file."""

    name = "labels"
    group = "use case"
    question = "Are missing labels in another language filled in as experts wrote them?"
    done_by = "agent editor"
    sources = ("pizza", "crm")
    limits = Limits(steps=40, seconds=1200)
    main = "exact"
    # Not "exact": many a good translation is another word than the one that was hidden.
    enough: ClassVar[dict[str, float]] = {"likeness": 0.6}
    in_a_language = True

    def make(self, making: Making) -> Iterator[Item]:
        """Hide the labels of five classes for each item."""

        language = making.language
        if language not in LANGUAGES:
            raise EvalError(f"--language is one of {', '.join(LANGUAGES)}, not '{language}'.")
        have = [
            c
            for c in classes_of(making.real)
            if _labels(making.real, c, language) and _labels(making.real, c, "en")
        ]
        if len(have) < CLASSES:
            raise EvalError(
                f"{making.source} has too few classes with a label in '{language}'. Pizza has "
                "'pt'; CIDOC-CRM has de, fr, pt, el, ru and zh."
            )
        making.rng.shuffle(have)
        groups = [have[i : i + CLASSES] for i in range(0, len(have) - CLASSES + 1, CLASSES)]
        name, speaks = making.source, LANGUAGES[language]
        for number, group in enumerate(groups[: making.count], start=1):
            graph = deepcopy(making.real)
            gold = {str(c): _labels(graph, c, language) for c in group}
            for thing in group:
                for predicate in (RDFS.label, SKOS.prefLabel, SKOS.altLabel):
                    for old in list(graph.objects(thing, predicate)):
                        if isinstance(old, Literal) and old.language == language:
                            graph.remove((thing, predicate, old))
            item_id = f"{self.name}-{number:03d}"
            called = "; ".join(f"'{label_of(graph, c)}' <{c}>" for c in group)
            yield Item(
                item_id,
                speaks,
                {name: making.save(graph, item_id)},
                f"These classes of the ontology {name} have no {speaks} label: {called}. Give "
                f"each of them one {speaks} label (rdfs:label, language tag {language}), written "
                "as the ontology writes its other labels. Change nothing else.",
                {"labels": gold},
                {"language": language, "english": {str(c): label_of(graph, c) for c in group}},
            )

    def perform(self, work: Work) -> Answer:
        """Let the editor add the labels, or copy the English ones."""

        if work.condition == BASELINE:
            english = work.item.setup["english"]
            return Answer({"labels": {thing: [label] for thing, label in english.items()}})
        work.add_ontologies()
        (name,) = work.item.ontologies
        edited = let_the_editor(work, name, work.item.goal)
        language = work.item.setup["language"]
        added = {
            thing: _labels(edited.after, URIRef(thing), language)
            for thing in work.item.gold["labels"]
        }
        return Answer(
            {"labels": added, "changes": len(edited.lines), "refused": edited.refused},
            (edited.run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """How many labels are the hidden ones, and how like them are the others?"""

        exact, alike = [], []
        for thing, right in item.gold["labels"].items():
            answered = given.get("labels", {}).get(thing, [])[:1]
            near = max((likeness(a, r) for a in answered for r in right), default=0.0)
            alike.append(near)
            exact.append(float(near > 0.9999))
        return {"exact": mean(exact), "likeness": mean(alike)}


def _labels(graph: Graph, thing: URIRef, language: str) -> list[str]:
    """Return the labels of a thing in a language: rdfs:label first, then skos:prefLabel."""

    return [
        str(o)
        for predicate in (RDFS.label, SKOS.prefLabel)
        for o in sorted(o for o in graph.objects(thing, predicate) if isinstance(o, Literal))
        if o.language == language
    ]
