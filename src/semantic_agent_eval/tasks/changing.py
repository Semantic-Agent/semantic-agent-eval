"""What the tasks share in which an agent changes an ontology: ``editing``, ``quality`` and others.

The agent, the ``editor`` or the assistant in ``-p`` mode, only proposes. The evaluation then plays
the user and accepts every proposal of the run, in the order in which they were made. What changed
in the ontology is written as lines, "+" for a statement that came in and "-" for one that went
out, and these are held against the lines that were wanted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdflib import Graph

from semantic_agent_eval.ontologies.graphs import Changes, changes_between
from semantic_agent_eval.project import AgentRun
from semantic_agent_eval.tasks.base import Work


@dataclass(frozen=True)
class Edited:
    """What came of one run of the agent."""

    run: AgentRun
    lines: list[str]  # what changed in the ontology
    refused: list[str]  # for each proposal that could not be accepted, what the tool said
    after: Graph
    waited: bool  # whether every proposal was still open when the run ended


def let_the_editor(work: Work, ontology: str, goal: str) -> Edited:
    """Run the editor, accept what it proposed, and say what changed."""

    before = work.project.ontology(ontology)
    run = work.project.run_agent("editor", goal, work.the_model(), work.limits)
    return _accepted(work, ontology, before, run, work.project.proposals(run.caller or "nobody"))


def let_the_assistant(work: Work, ontology: str, goal: str) -> Edited:
    """Give the assistant the task in -p mode, accept what it proposed, and say what changed."""

    known = {p["id"] for p in work.project.proposals()}
    before = work.project.ontology(ontology)
    run = work.project.ask_assistant(goal, work.the_model(), work.limits)
    made = [p for p in work.project.proposals() if p["id"] not in known]
    return _accepted(work, ontology, before, run, made)


def _accepted(
    work: Work, ontology: str, before: Graph, run: AgentRun, made: list[dict[str, Any]]
) -> Edited:
    """Accept the proposals of a run, and compare the ontology with what it was."""

    waited = all(p["status"] == "proposed" for p in made)
    refused = [said for p in made if (said := work.project.accept(p["id"])) is not None]
    after = work.project.ontology(ontology)
    return Edited(run, as_lines(changes_between(before, after)), refused, after, waited)


def as_lines(changes: Changes) -> list[str]:
    """Write changes as lines: "+ ..." and "- ..."."""

    return [f"+ {line}" for line in changes.added] + [f"- {line}" for line in changes.removed]
