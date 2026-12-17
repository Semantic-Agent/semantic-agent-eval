"""Guide: is a newcomer's guide to an ontology written, with nothing in it that is not there?

The assistant, in ``-p`` mode, writes a guide to an ontology into a file of the project, and puts
the IRI after each class it names. What a program can check is checked:

* ``written``: the file is there;
* ``grounded``: the share of the IRIs in it that the ontology has;
* ``complete``: the share of the classes directly below the top one that it names.

Whether the guide reads well, and whether each sentence is true, a person has to judge.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import read_graph
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work

FILE = "guide.md"


class Guide(Task):
    """See the top of this file."""

    name = "guide"
    group = "downstream"
    question = "Is a guide to an ontology written that names only what is there?"
    done_by = "semantic-agent -p"
    size = 30
    main = "complete"
    enough: ClassVar[dict[str, float]] = {"written": 1.0, "grounded": 1.0, "complete": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Ask for a guide to a new ontology for each item."""

        bases = making.synthetic(axioms=True, objects=15)
        for number in range(1, making.count + 1):
            base = next(bases)
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(base.graph(), item_id)},
                f"Write a guide of about one page to the ontology {base.name}, for a new member of "
                f"our team, into the file {FILE} of this project. It says what the ontology is "
                "about, names every class directly below the top one and says in a sentence what "
                "it means, and explains the properties. After the name of each class or property "
                "put its full IRI in angle brackets, such as <http://example.org/x#Y>.",
                {"top": [str(c.iri) for c in base.children(base.concepts[0].iri)]},
            )

    def perform(self, work: Work) -> Answer:
        """Let the assistant write, and look up what the file names."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        run = work.project.ask_assistant(work.item.goal, work.the_model(), work.limits)
        file = work.project.folder / FILE
        text = file.read_text(encoding="utf-8") if file.is_file() else ""
        graph = read_graph(work.set_folder / work.item.ontologies[name])
        known = {str(term) for triple in graph for term in triple}
        named = sorted(set(re.findall(r"<(https?://[^>\s]+)>", text)))
        return Answer(
            {
                "written": bool(text.strip()),
                "named": [iri for iri in named if iri in known],
                "made_up": [iri for iri in named if iri not in known],
            },
            (run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it there, is it true to the ontology, and is every top class in it?"""

        named, made_up = given.get("named", []), given.get("made_up", [])
        top = item.gold["top"]
        return {
            "written": float(given.get("written", False)),
            "grounded": len(named) / (len(named) + len(made_up)) if named else 0.0,
            "complete": len(set(named) & set(top)) / len(top),
        }
