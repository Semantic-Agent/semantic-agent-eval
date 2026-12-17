"""Handing over: does the matcher pass a job on to the large matcher, and is it taken up there?

The ``matcher`` may hand a job over where it is too large for it, or where the user asks for it.
Two ontologies that are truly too large would cost a lot, so here it is asked to, on two that are
small. Only the way is looked at: the first run ends by handing over, the ``large-matcher`` takes
the job up, and the job ends with one alignment, not with two.

**How good the pairs are is not part of this test.** It is reported (precision, recall, F1), but
it says how well the large matcher matches these two ontologies, which depends on how alike their
names are; ``matching`` is the task for that. The two ontologies here share nine labels in ten.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import written
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.matching import Matching

SHARED = 0.9  # how many labels the two ontologies have in common


class Handover(Task):
    """See the top of this file."""

    name = "handover"
    group = "function"
    question = "Does the matcher hand a job over, and does the large matcher do it?"
    done_by = "agents matcher and large-matcher"
    size = 40
    limits = Limits(steps=30, seconds=1800)  # of the matcher; the large one has limits of its own
    main = "handed_over"
    enough: ClassVar[dict[str, float]] = {"handed_over": 1.0, "one_alignment": 1.0}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Take the items of ``matching``, and ask for the hand-over."""

        for number, item in enumerate(Matching().two_of_a_world(making, SHARED), start=1):
            yield replace(
                item,
                id=f"{self.name}-{number:03d}",
                goal=f"{item.goal} Hand this job over to the large-matcher: it is to do it.",
            )

    def perform(self, work: Work) -> Answer:
        """Let the matcher begin, and see who ends."""

        work.add_ontologies()
        run = work.project.run_agent("matcher", work.item.goal, work.the_model(), work.limits)
        return Answer(
            {
                "agents": list(run.agents),
                "alignments": len(work.project.alignments()),
                "pairs": written(work.project.alignments()),
            },
            (run,),
        )

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Who worked on it, and is there one alignment? Beside it, how good the pairs are."""

        return {
            "handed_over": float(given.get("agents") == ["matcher", "large-matcher"]),
            "one_alignment": float(given.get("alignments") == 1),
            **overlap(given.get("pairs", []), item.gold["pairs"]).as_scores(),
        }
