"""The tasks, one file for each. ``TASKS`` holds them all, by name.

To add a task: write a file with a class that derives from ``Task`` (see ``base.py``), and name
it in the list below. Everything else (the command, the runner, the report) finds it here.
"""

from __future__ import annotations

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.tasks.base import Task
from semantic_agent_eval.tasks.claims import Claims
from semantic_agent_eval.tasks.columns import Columns
from semantic_agent_eval.tasks.completion import Completion
from semantic_agent_eval.tasks.control import Control
from semantic_agent_eval.tasks.definitions import Definitions
from semantic_agent_eval.tasks.editing import Editing
from semantic_agent_eval.tasks.export import Export
from semantic_agent_eval.tasks.guide import Guide
from semantic_agent_eval.tasks.handover import Handover
from semantic_agent_eval.tasks.labels import Labels
from semantic_agent_eval.tasks.languages import Languages
from semantic_agent_eval.tasks.matching import Matching
from semantic_agent_eval.tasks.memory import Memory
from semantic_agent_eval.tasks.nightly import Nightly
from semantic_agent_eval.tasks.placement import Placement
from semantic_agent_eval.tasks.quality import Quality
from semantic_agent_eval.tasks.questions import Questions
from semantic_agent_eval.tasks.records import Records
from semantic_agent_eval.tasks.relations import Relations
from semantic_agent_eval.tasks.release import Release
from semantic_agent_eval.tasks.requirements import Requirements
from semantic_agent_eval.tasks.retiring import Retiring
from semantic_agent_eval.tasks.reuse import Reuse
from semantic_agent_eval.tasks.review import Review
from semantic_agent_eval.tasks.search import Search
from semantic_agent_eval.tasks.sparql import Sparql
from semantic_agent_eval.tasks.thesaurus import Thesaurus
from semantic_agent_eval.tasks.upkeep import Upkeep

TASKS: dict[str, Task] = {
    task.name: task
    for task in (
        # What the tool's functions and agents are for.
        Placement(),
        Thesaurus(),
        Completion(),
        Matching(),
        Relations(),
        Handover(),
        Export(),
        Editing(),
        Review(),
        Control(),
        Records(),
        # Use cases: several functions together.
        Quality(),
        Nightly(),
        Labels(),
        Definitions(),
        Retiring(),
        Release(),
        Languages(),
        Upkeep(),
        Requirements(),
        Reuse(),
        Memory(),
        # Downstream: an ontology is used, not changed.
        Questions(),
        Sparql(),
        Claims(),
        Search(),
        Columns(),
        Guide(),
    )
}


def task_called(name: str) -> Task:
    """Return the task of this name."""

    if name not in TASKS:
        raise EvalError(f"There is no task '{name}'. The tasks: {', '.join(TASKS)}.")
    return TASKS[name]
