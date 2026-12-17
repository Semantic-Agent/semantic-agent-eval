"""Upkeep: when an ontology changes, is what is affected judged again, and nothing else?

Two ontologies are matched by judgments (``alignment match --method judgments``): a model is asked
about every class that has candidates, and each answer is kept. Then a class of the second gets
another definition, and the two are matched again. The class is one that stood in a question of
the first time, so that there is something to ask again.

What the tool should do: ask again the questions in which that class stood, because what the model
was shown has changed; and use the kept answers for all the others. ``only_affected`` says whether
it did exactly that, ``spared`` is the share of the first questions that were not asked again, and
``kept_up`` says whether the second alignment is as good as the first.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, ClassVar

from rdflib import Literal, URIRef
from rdflib.namespace import SKOS

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.graphs import read_graph
from semantic_agent_eval.project import AgentRun, judged
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import FIRST, SECOND, written
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.matching import Matching
from semantic_agent_eval.tool import CommandFailed


class Upkeep(Task):
    """See the top of this file."""

    name = "upkeep"
    group = "use case"
    question = "After a change, is only what is affected judged again?"
    done_by = "command alignment match --method judgments"
    size = 20
    limits = Limits(steps=0, seconds=1800)
    main = "only_affected"
    enough: ClassVar[dict[str, float]] = {"only_affected": 1.0, "kept_up": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Take the items of ``matching``. Which class changes is seen when it is run."""

        for number, item in enumerate(Matching().make(making), start=1):
            yield replace(
                item,
                id=f"{self.name}-{number:03d}",
                goal=f"Match {FIRST} with {SECOND}, change one class, and match them again.",
            )

    def perform(self, work: Work) -> Answer:
        """Match, change, and match again; count the questions of each time."""

        work.add_ontologies()
        project, limits = work.project, work.limits
        words = ["alignment", "match", FIRST, SECOND, "--method", "judgments"]
        words += work.the_model().words()
        try:
            project.run(*words, timeout=limits.seconds)
            first = project.judgments()
            before = written(project.alignments())
            changed, affected = _in_a_question(first)
            if changed:
                self._change(work, changed)
                project.run(*words, timeout=limits.seconds)
        except CommandFailed as error:
            return Answer({}, (AgentRun("error", {}, "", problem=error.said),))
        every = project.judgments()
        return Answer(
            {
                "asked": len(first),
                "affected": affected,
                "asked_again": len(every) - len(first),
                "before": before,
                "after": written(project.alignments()),
            },
            (judged(every),),
        )

    @staticmethod
    def _change(work: Work, changed: str) -> None:
        """Say the definition of one class more fully. What the class means stays the same."""

        thing = URIRef(changed)
        about = read_graph(work.set_folder / work.item.ontologies[SECOND]).cbd(thing)
        meant = str(about.value(thing, SKOS.definition))
        about.remove((thing, SKOS.definition, None))
        fuller = Literal(f"{meant} The collection has several of them.", lang="en")
        about.add((thing, SKOS.definition, fuller))
        project = work.project
        proposal = project.propose_replace(
            project.block_about(SECOND, str(thing)), about.serialize(format="turtle")
        )
        said = project.accept(proposal)
        assert said is None, f"the change of the evaluation was refused: {said}"

    def void(self, made_with: dict[str, Any], given: dict[str, Any]) -> str:
        """Where the changed class stood in no question, nothing could be asked again."""

        if not given or given.get("affected"):
            return ""
        return (
            "the class that was changed stood in no question, so nothing could be asked again: "
            "run it again with --again void"
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Were the affected questions asked again, and no others? Is the result as good?"""

        right, asked = item.gold["pairs"], given.get("asked", 0)
        again, affected = given.get("asked_again", 0), given.get("affected", 0)
        before = overlap(given.get("before", []), right).f1
        after = overlap(given.get("after", []), right).f1
        return {
            "only_affected": float(bool(affected) and again == affected),
            "spared": 1 - again / asked if asked else 0.0,
            "kept_up": float(bool(asked) and after >= before - 0.05),
            "f1": after,
        }


def _in_a_question(judgments: list[dict[str, Any]]) -> tuple[str, int]:
    """Choose a class of the second ontology that a question showed; say in how many it stood."""

    shown = [re.findall(rf"<(http://example\.org/{SECOND}#\w+)>", j["question"]) for j in judgments]
    every = sorted({iri for iris in shown for iri in iris})
    if not every:
        return "", 0
    # The one that stood in most questions, so that more than one answer depends on it.
    changed = max(every, key=lambda iri: sum(iri in iris for iris in shown))
    return changed, sum(changed in iris for iris in shown)
