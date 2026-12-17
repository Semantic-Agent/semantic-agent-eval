"""Does it work? One table over all results, with yes, partly or no for each kind of item.

A report says how well a task was done. This table asks less: was it done? An item counts as done
if its scores reach what its task calls enough (``Task.enough`` in ``tasks/base.py``); for most
tasks that is a wholly right answer, and for matching an F1 of 0.8.

* ``yes``: every run was done;
* ``partly``: some were;
* ``no``: none was: the tool did not do what it should;
* ``read it``: what was not done is an answer that no program can read, because it lacks the line
  it was to end with. It may be right: the answers stand below the table, beside the right ones.
  Once a person has read one (``semantic-agent-eval read``), it counts as what was found, and is
  named under the table.

**A "no" is only ever about the tool.** Where the test itself was at fault, a run says nothing,
neither good nor bad: it is not in the table, and is named below it with the reason.

Only what is evaluated is shown, and not what it is compared with: no baselines, and of ``memory``
only the condition with the memory.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.report import Report, report_on
from semantic_agent_eval.tasks import TASKS, task_called


@dataclass(frozen=True)
class Line:
    """One kind of item in one set, done by one system."""

    task: str
    items: str  # the name of the set
    kind: str
    by: str  # the model, or "no-model" for a command that asks none
    done: int
    runs: int
    unread: int = 0  # answers that a person has to read

    @property
    def verdict(self) -> str:
        """Say whether it works."""

        if self.done == self.runs:
            return "yes"
        if self.unread and self.done + self.unread == self.runs:
            return "read it"
        return "partly" if self.done else "no"


def lines_of(report: Report) -> list[Line]:
    """Count the runs of a set that were done, for each kind of item and each model."""

    task = task_called(report.items.task)
    counted: dict[tuple[str, str], list[bool]] = defaultdict(list)
    unread: Counter[tuple[str, str]] = Counter()
    for one in report.scored:
        by, _, condition = one.system.partition(" / ")
        if condition == task.evaluated():
            counted[by, one.kind].append(task.done(one.scores))
            unread[by, one.kind] += bool(one.unread)
    return [
        Line(task.name, report.items.name, kind, by, sum(done), len(done), unread[by, kind])
        for (by, kind), done in sorted(counted.items())
    ]


def overview(results: Path, items: Path) -> str:
    """Write the table over every set that has results, in the order of the tasks."""

    folders = sorted(f for f in results.iterdir() if any(f.glob("*/results.jsonl")))
    if not folders:
        raise EvalError(f"There are no results in {results}.")
    reports = [report_on(folder, items) for folder in folders]
    found = [line for report in reports for line in lines_of(report)]
    order = list(TASKS)
    found.sort(key=lambda line: (order.index(line.task), line.items, line.by, line.kind))
    left_out = sum(sum(why.values()) for report in reports for why in report.left_out.values())
    tried = {line.task for line in found}
    text = [
        "# Does it work?",
        "",
        "| Task | Set | Kind of item | By | Done | Works |",
        "|---|---|---|---|---:|---|",
        *(
            f"| {x.task} | {x.items} | {x.kind} | {x.by} | {x.done} of {x.runs} | **{x.verdict}** |"
            for x in found
        ),
        "",
        "What counts as done: "
        + "; ".join(f"{t}: {_enough(t)}" for t in order if t in tried)
        + ".",
    ]
    read = [
        f"- {one.item} ({report.items.name}, {one.system}): read by {one.read_by}, "
        f"{'right' if task_called(report.items.task).done(one.scores) else 'wrong'}"
        for report in reports
        for one in report.scored
        if one.read_by
    ]
    if read:
        text += [
            "",
            "## Read by a person",
            "",
            'The answer lacks the line "ANSWER: ...", so a person read it. It counts as what was '
            "found.",
            "",
            *read,
        ]
    to_read = [line for report in reports for line in _to_read(report)]
    if to_read:
        text += [
            "",
            "## Read these yourself",
            "",
            'The answer lacks the line "ANSWER: ..." that the program reads. Is it right? Say so '
            "with: semantic-agent-eval read SET ITEM --model NAME --right (or --wrong)",
            "",
            *to_read,
        ]
    not_counted = [
        f"- {task_called(report.items.task).name}, {report.items.name}, {system}: "
        f"{n} {'run' if n == 1 else 'runs'}. "
        f"{reason[0].upper()}{reason[1:]}."
        for report in reports
        for system, why in report.not_counted.items()
        for reason, n in why.items()
    ]
    if not_counted:
        text += [
            "",
            "## Not counted: the test was at fault",
            "",
            "These runs say nothing about the tool, so they are neither a yes nor a no.",
            "",
            *not_counted,
        ]
    missing = [name for name in order if name not in tried]
    if missing:
        text += ["", f"Not tried yet: {', '.join(missing)}."]
    if left_out:
        text += ["", f"Left out: {left_out} runs that failed by no fault of the agent."]
    return "\n".join(text) + "\n"


def _to_read(report: Report) -> list[str]:
    """Write each answer that no program can read, beside the question and the right answer."""

    known = {item.id: item for item in report.items.items}
    evaluated = task_called(report.items.task).evaluated()
    return [
        f"- **{one.item}** ({report.items.name}, {one.system})\n"
        f"  - asked: {known[one.item].goal}\n"
        f"  - right: {json.dumps(known[one.item].gold, ensure_ascii=False)}\n"
        f"  - said: {' '.join(one.unread.split())}"
        for one in report.scored
        if one.unread and one.system.endswith(f" / {evaluated}")
    ]


def _enough(name: str) -> str:
    task = task_called(name)
    wanted = task.enough or {task.main: 1.0}
    return ", ".join(
        f"{score} {'1' if least == 1 else f'at least {least:g}'}" for score, least in wanted.items()
    )
