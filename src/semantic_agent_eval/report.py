"""Turns answers into scores, and scores into tables.

Nothing is run here: the items and the answers are read again, so a report can be made anew at any
time, also after a score has been changed.

**How the numbers are made.** Each answer gets its scores. The repeats of an item are averaged
first, and then the items: an item counts once, however often it was run. The interval after a mean
is the 95% interval over the items. A run that ended without an answer scores as a wrong answer; it
is counted too, so that one can see how many there are. An answer that lacks the line a program
reads scores as a wrong one, until a person has read it (``semantic-agent-eval read``): then it
scores as what the person found, and the report names it. What failed through no doing of the agent
(``fault``, ``error``) is left out of the scores, and counted. So is a run in which the test itself
was at fault (``Task.void``): it says nothing about the tool, neither good nor bad.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import ItemSet, load_set
from semantic_agent_eval.measures import Comparison, compare, interval, mean, spread
from semantic_agent_eval.runner import FAULTS, as_read, read_readings, read_results
from semantic_agent_eval.tasks import task_called


@dataclass(frozen=True)
class Scored:
    """One answer with its scores."""

    item: str
    kind: str
    system: str  # the model and the condition, as a table shows them
    repeat: int
    scores: dict[str, float]
    tokens_in: int
    tokens_out: int
    steps: int
    seconds: float
    # What the agent said, if it was to end with a line for the program and did not. Such an answer
    # scores as a wrong one, but it may well be right: a person has to read it.
    unread: str = ""
    read_by: str = ""  # who read an answer that lacked its line, if somebody did


@dataclass(frozen=True)
class Row:
    """One system in a table: what it reached, over how many items, and what it used."""

    system: str
    items: int
    runs: int
    means: dict[str, float]
    main: tuple[float, float]  # the interval of the main score
    over_repeats: float  # how far the main score of an item moves between repeats
    tokens: float  # for each run
    seconds: float


@dataclass(frozen=True)
class Report:
    """The results of one set of items, with every model that worked on it."""

    items: ItemSet
    scored: tuple[Scored, ...]
    left_out: dict[str, Counter[str]]  # for each system, the runs that failed by no fault of it
    # For each system, the runs in which the test was at fault, by the reason.
    not_counted: dict[str, Counter[str]] = field(default_factory=dict)

    def rows(self, scored: Iterable[Scored] | None = None) -> list[Row]:
        """Sum the answers up, a row for each system, the best first."""

        main = task_called(self.items.task).main
        by_system: dict[str, list[Scored]] = defaultdict(list)
        for one in self.scored if scored is None else scored:
            by_system[one.system].append(one)
        rows = []
        for system, answers in by_system.items():
            per_item = _per_item(answers)
            names = list(answers[0].scores) if answers else []
            for one in answers:  # kinds of item may have scores of their own
                names += [name for name in one.scores if name not in names]
            means = {
                name: mean([mean(s[name]) for s in per_item.values() if name in s])
                for name in names
            }
            rows.append(
                Row(
                    system,
                    len(per_item),
                    len(answers),
                    means,
                    interval([mean(s[main]) for s in per_item.values()]),
                    mean([spread(s[main]) for s in per_item.values() if len(s[main]) > 1]),
                    mean([float(a.tokens_in + a.tokens_out) for a in answers]),
                    mean([a.seconds for a in answers]),
                )
            )
        return sorted(rows, key=lambda row: -row.means.get(main, 0.0))

    def by_kind(self) -> dict[str, list[Row]]:
        """Sum the answers up for each kind of item."""

        kinds = sorted({one.kind for one in self.scored})
        return {kind: self.rows(s for s in self.scored if s.kind == kind) for kind in kinds}

    def against(self, first: str, second: str) -> Comparison | None:
        """Compare two systems on the items that both have answered."""

        main = task_called(self.items.task).main
        one = _per_item([s for s in self.scored if s.system == first])
        two = _per_item([s for s in self.scored if s.system == second])
        both = sorted(one.keys() & two.keys())
        if not both:
            return None
        return compare([mean(one[i][main]) for i in both], [mean(two[i][main]) for i in both])


def _per_item(answers: Sequence[Scored]) -> dict[str, dict[str, list[float]]]:
    """Gather the scores of each item over its repeats."""

    gathered: dict[str, dict[str, list[float]]] = {}
    for one in answers:
        for name, value in one.scores.items():
            gathered.setdefault(one.item, {}).setdefault(name, []).append(value)
    return gathered


def make_report(items: ItemSet, folders: Iterable[Path]) -> Report:
    """Score every answer in the folders of a set."""

    task = task_called(items.task)
    known = {item.id: item for item in items.items}
    scored: list[Scored] = []
    left_out: dict[str, Counter[str]] = {}
    not_counted: dict[str, Counter[str]] = {}
    for folder in sorted(folders):
        readings = read_readings(folder)
        for result in read_results(folder / "results.jsonl"):
            system = f"{folder.name} / {result['condition']}"
            if result["outcome"] in FAULTS:
                left_out.setdefault(system, Counter())[result["outcome"]] += 1
                continue
            item = known.get(result["item"])
            if item is None:
                raise EvalError(
                    f"{folder} holds an answer to '{result['item']}', which the set does not "
                    "have: it was made again with other values. Use the set the answers are for."
                )
            why_void = task.void(items.made_with, result["given"])
            if why_void:
                not_counted.setdefault(system, Counter())[why_void] += 1
                continue
            given, unread, read_by = as_read(task, item, result, readings)
            runs = result["runs"]
            scored.append(
                Scored(
                    item.id,
                    item.kind,
                    system,
                    result["repeat"],
                    task.score(item, given),
                    sum(r["tokens_in"] for r in runs),
                    sum(r["tokens_out"] for r in runs),
                    sum(r["steps"] for r in runs),
                    sum(r["seconds"] for r in runs),
                    unread,
                    read_by,
                )
            )
    # In the order of the items, whatever order the runs ended in: an interval is worked out by
    # drawing, and the same answers must give the same one.
    scored.sort(key=lambda one: (one.system, one.item, one.repeat))
    return Report(items, tuple(scored), left_out, not_counted)


def report_on(results: Path, items_folder: Path) -> Report:
    """Make the report of ``results/SET``, whose folders are the models."""

    folders = [f for f in results.iterdir() if (f / "results.jsonl").is_file()]
    if not folders:
        raise EvalError(f"There are no results in {results}.")
    about = json.loads((folders[0] / "about.json").read_text(encoding="utf-8"))
    return make_report(load_set(items_folder / about["set"]), folders)


# ----- as text ---------------------------------------------------------------------------


def as_markdown(report: Report) -> str:
    """Write a report as Markdown: the table, the kinds, the comparison, what was left out."""

    task = task_called(report.items.task)
    lines = [
        f"# {task.name}: {report.items.name}",
        "",
        task.question,
        "",
        f"{len(report.items.items)} items; done by: {task.done_by}. Made with: "
        + ", ".join(f"{k} {v}" for k, v in report.items.made_with.items())
        + ".",
        "",
        *_table(report.rows(), task.main),
        "",
        "The interval is that of the mean over the items (95%). An item that was run several "
        "times counts once; `±` is how far its score moves between repeats.",
    ]
    kinds = report.by_kind()
    if len(kinds) > 1:
        systems = [row.system for row in report.rows()]
        lines += [
            "",
            f"## {task.main}, by kind of item",
            "",
            "| Kind | " + " | ".join(systems) + " |",
            "|---|" + "---:|" * len(systems),
        ]
        for kind, rows in kinds.items():
            found = {row.system: row for row in rows}
            cells = [
                f"{found[s].means[task.main]:.2f} ({found[s].items})" if s in found else "-"
                for s in systems
            ]
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
        lines += ["", "In brackets: how many items."]
    lines += _comparisons(report)
    unread = [one for one in report.scored if one.unread]
    if unread:
        lines += [
            "",
            "## To be read by a person",
            "",
            'These answers lack the line "ANSWER: ...", so no program can read them. They are '
            "scored as wrong, but may be right.",
            "",
            *(f"- {one.item}, {one.system}: {' '.join(one.unread.split())}" for one in unread),
        ]
    read = [one for one in report.scored if one.read_by]
    if read:
        lines += [
            "",
            "## Read by a person",
            "",
            'These answers lack the line "ANSWER: ...". A person read them, and the scores are '
            "those of what was found.",
            "",
            *(f"- {one.item}, {one.system}: read by {one.read_by}" for one in read),
        ]
    if report.not_counted:
        lines += ["", "## Not counted: the test was at fault", ""]
        for system, why in report.not_counted.items():
            lines += [
                f"- {system}, {n} {'run' if n == 1 else 'runs'}: {reason}."
                for reason, n in why.items()
            ]
    if report.left_out:
        lines += ["", "## Left out of the scores", ""]
        for system, why in report.left_out.items():
            said = ", ".join(f"{n} ended with '{outcome}'" for outcome, n in why.items())
            lines.append(f"- {system}: {said}. `--again errors` does them again.")
    return "\n".join(lines) + "\n"


def _table(rows: list[Row], main: str) -> list[str]:
    names = list(dict.fromkeys(name for row in rows for name in row.means if name != main))
    lines = [
        f"| System | Items | Runs | {main} | 95% | ± | "
        + " | ".join(names)
        + (" | " if names else "")
        + "tokens | seconds |",
        "|---|" + "---:|" * (len(names) + 7),
    ]
    for row in rows:
        cells = [f"{row.means[n]:.2f}" if n in row.means else "-" for n in names]
        low, high = row.main
        lines.append(
            f"| {row.system} | {row.items} | {row.runs} | **{row.means.get(main, 0):.2f}** | "
            f"{low:.2f} to {high:.2f} | {row.over_repeats:.2f} | "
            + " | ".join(cells)
            + (" | " if cells else "")
            + f"{row.tokens:,.0f} | {row.seconds:.0f} |"
        )
    return lines


def _comparisons(report: Report) -> list[str]:
    """Hold the best system against each of the others."""

    rows = report.rows()
    if len(rows) < 2:
        return []
    best = rows[0].system
    lines = ["", f"## {best}, against the others", ""]
    lines += [
        "| Against | Items | Difference | 95% | Better on | Worse on | Chance |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows[1:]:
        found = report.against(best, row.system)
        if found is not None:
            lines.append(
                f"| {row.system} | {found.items} | {found.difference:+.2f} | "
                f"{found.low:+.2f} to {found.high:+.2f} | {found.better} | {found.worse} | "
                f"{found.chance:.3f} |"
            )
    return [
        *lines,
        "",
        "Item by item. `Chance` is how likely so uneven a split of better and worse would be if "
        "neither were better (sign test).",
    ]


def as_tsv(report: Report) -> str:
    """Write every scored answer as a line, for a program or a spreadsheet."""

    names = list(dict.fromkeys(name for one in report.scored for name in one.scores))
    head = ["item", "kind", "system", "repeat", *names, "tokens_in", "tokens_out", "steps"]
    lines = ["\t".join([*head, "seconds"])]
    for one in report.scored:
        values = [f"{one.scores[n]:.4f}" if n in one.scores else "" for n in names]
        costs = [str(one.tokens_in), str(one.tokens_out), str(one.steps), f"{one.seconds:.1f}"]
        lines.append("\t".join([one.item, one.kind, one.system, str(one.repeat), *values, *costs]))
    return "\n".join(lines) + "\n"
