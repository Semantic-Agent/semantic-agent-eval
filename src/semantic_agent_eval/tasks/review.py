"""Review: are proposals refused when they should be, and only then? No model is asked.

Two proposals are made from the same state of an ontology. The first is accepted, and then the
second is tried. The rule of the tool: a proposal can be accepted only while the ontology still
says what the proposal was made from. So:

* ``conflict``: both change the same label, each in its own way. The second must be refused;
* ``same class``: the first changes the label, the second adds a definition to the same class.
  They do not contradict each other, but the second was made from a class that has changed since,
  so it must be refused too. ``needless`` counts these: it is the price of a rule that looks at
  the whole of what a proposal was made from;
* ``other class``: the two are about different classes. The second must go through.

After it, ``semantic-agent check`` must find the ontology to be what its records say.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import classes_of, label_of, read_graph
from semantic_agent_eval.ontologies.synthetic import invented_words
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.base import Answer, Making, Scores, Task, Work
from semantic_agent_eval.tool import CommandFailed

CONFLICT, SAME, OTHER = "conflict", "same class", "other class"


class Review(Task):
    """See the top of this file."""

    name = "review"
    group = "function"
    question = "Is a proposal refused when its evidence has changed, and only then?"
    done_by = "commands propose and proposal"
    sources = ("synthetic", "pizza", "crm")
    limits = Limits(steps=0, seconds=0)
    main = "as_wanted"
    conditions: ClassVar[dict[str, bool]] = {"tool": False}

    def make(self, making: Making) -> Iterator[Item]:
        """Choose two classes for each item."""

        bases = making.synthetic()
        words = invented_words(making.rng)
        for number in range(1, making.count + 1):
            if making.source == "synthetic":
                base = next(bases)
                name, graph = base.name, base.graph()
            else:
                name, graph = making.source, making.real
            labelled = [c for c in classes_of(graph) if len(list(graph.objects(c, RDFS.label))) > 0]
            one, two = making.rng.sample(labelled, 2)
            kind = (CONFLICT, SAME, OTHER)[(number - 1) % 3]
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                kind,
                {name: making.save(graph, item_id)},
                f"Accept two proposals, one after the other ({kind}).",
                {"refused": kind == CONFLICT},
                {
                    "first": str(one),
                    "second": str(two if kind == OTHER else one),
                    "label": next(words),
                    "other_label": next(words),
                },
            )

    def perform(self, work: Work) -> Answer:
        """Make both proposals, accept the first, and try the second."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        setup = work.item.setup
        graph = read_graph(work.set_folder / work.item.ontologies[name])
        first, second = URIRef(setup["first"]), URIRef(setup["second"])
        made = [
            work.project.propose_replace(
                work.project.block_about(name, first), _relabelled(graph, first, setup["label"])
            )
        ]
        block = work.project.block_about(name, second)
        if work.item.kind == CONFLICT:
            rewrite = _relabelled(graph, second, setup["other_label"])
        else:
            rewrite = _defined(graph, second, f"What is called {setup['other_label']}.")
        made.append(work.project.propose_replace(block, rewrite))

        said = [work.project.accept(proposal) for proposal in made]
        try:
            work.project.run("check")
            consistent = True
        except CommandFailed:
            consistent = False
        return Answer(
            {"first_refused": said[0] or "", "refused": said[1] or "", "consistent": consistent}
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Was the second one refused exactly if the rule says so?"""

        went_well = given.get("consistent", False) and not given.get("first_refused", "?")
        refused = bool(given.get("refused"))
        return {
            "as_wanted": float(went_well and refused == (item.kind != OTHER)),
            "refused": float(refused),
            "needless": float(refused and item.kind == SAME),
            "consistent": float(bool(given.get("consistent"))),
        }


def _relabelled(graph: Graph, thing: URIRef, label: str) -> str:
    """Write what the ontology says about a class, with another English label."""

    about = _about(graph, thing)
    old = label_of(graph, thing)
    about.remove((thing, RDFS.label, Literal(old, lang="en")))
    about.add((thing, RDFS.label, Literal(label, lang="en")))
    return about.serialize(format="turtle")


def _defined(graph: Graph, thing: URIRef, meant: str) -> str:
    """Write what the ontology says about a class, with one more definition."""

    about = _about(graph, thing)
    about.add((thing, SKOS.definition, Literal(meant, lang="en")))
    return about.serialize(format="turtle")


def _about(graph: Graph, thing: URIRef) -> Graph:
    """Return the statements about a class, with the formulas that hang from it."""

    return graph.cbd(thing)
