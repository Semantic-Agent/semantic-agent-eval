"""Goes through a set of items, and keeps what came of each.

The folder of one evaluation::

    results/placement-synthetic-invented-s1/claude@medium/
        about.json       which set, which model, which version of the tool
        results.jsonl    one line for each item, condition and repeat
    readings.jsonl   what a person found, for answers that no program can read (the command "read")
        work/            the project of every run, to look into

**It can be stopped at any time.** Every answer is written as soon as it is there. Started again
with the same words, it passes over what is done and goes on. A run that ended in an error of the
evaluation, or for which the model could not be reached, is done again with ``--again errors``;
one whose answer no program can read, with ``--again unread``; one in which the test was at fault,
with ``--again void``; and any run, whatever came of it, with ``--again all``.

**Every run is kept apart.** A condition of an item gets a project of its own, so runs can go side
by side (``--jobs``).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import traceback
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from semantic_agent_eval import __version__
from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import Item, ItemSet
from semantic_agent_eval.project import Model, Project
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks import task_called
from semantic_agent_eval.tasks.base import Task, Work, answer_line
from semantic_agent_eval.tool import CommandFailed, Tool

# The folder of the conditions that ask no model.
WITHOUT_A_MODEL = "no-model"

# How a run can end that says nothing about the agent: it is worth doing again.
FAULTS = ("error", "no record", "fault")


@dataclass(frozen=True)
class Job:
    """One run: an item, in a condition, for the n-th time."""

    item: Item
    condition: str
    repeat: int

    @property
    def key(self) -> tuple[str, str, int]:
        """What tells it from every other run of the evaluation."""

        return (self.item.id, self.condition, self.repeat)


@dataclass(frozen=True)
class Evaluation:
    """A set of items, worked on with one model (or without one), in a folder."""

    items: ItemSet
    folder: Path
    tool: Tool
    models_file: Path
    model: Model | None
    limits: Limits

    @property
    def results_file(self) -> Path:
        """Where the answers are kept."""

        return self.folder / "results.jsonl"

    def jobs(
        self, repeats: int, only_first: int | None = None, of_each: int | None = None
    ) -> list[Job]:
        """Return every run of this evaluation, in the order of the items.

        ``only_first``: no more than the first so many items. ``of_each``: no more than so many
        items of each kind, the first ones; with 1, every kind is tried once.

        With a model, the conditions that ask one; without, the others, once each: they give the
        same answer every time.
        """

        task = task_called(self.items.task)
        with_model = self.model is not None
        conditions = [name for name, asks in task.conditions.items() if asks == with_model]
        taken: Counter[str] = Counter()
        chosen = []
        for item in self.items.items[:only_first]:
            taken[item.kind] += 1
            if of_each is None or taken[item.kind] <= of_each:
                chosen.append(item)
        return [
            Job(item, condition, repeat)
            for item in chosen
            for condition in conditions
            for repeat in range(1, (repeats if with_model else 1) + 1)
        ]

    def open_jobs(self, jobs: Iterable[Job], *, again: str = "") -> list[Job]:
        """Leave out the runs that are done.

        ``again="errors"`` does those again that failed through no fault of the agent,
        ``again="unread"`` those whose answer no program can read, ``again="void"`` those in
        which the test was at fault, and ``again="all"`` every one of them. Of a run that was
        done twice, the later answer counts.
        """

        task = task_called(self.items.task)
        if again == "all":
            return list(jobs)

        def is_done(result: dict[str, Any]) -> bool:
            if again == "errors":
                return result["outcome"] not in FAULTS
            if again == "void":
                return not task.void(self.items.made_with, result["given"])
            return not (again == "unread" and task.by_a_line and unread_answer(result))

        done = {
            (r["item"], r["condition"], r["repeat"])
            for r in read_results(self.results_file)
            if is_done(r)
        }
        return [job for job in jobs if job.key not in done]

    def run(self, jobs: list[Job], *, at_once: int, tell: Callable[[str], None]) -> None:
        """Do the runs, some side by side, and keep what came of each."""

        self.folder.mkdir(parents=True, exist_ok=True)
        self._write_about()
        writing = threading.Lock()
        with ThreadPoolExecutor(max_workers=at_once) as pool:
            waiting = {pool.submit(self._one, job): job for job in jobs}
            try:
                for number, future in enumerate(as_completed(waiting), start=1):
                    result = future.result()
                    with writing, self.results_file.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    tell(f"[{number}/{len(jobs)}] {in_one_line(result)}")
            except BaseException:
                # Ctrl-C, or a setting that is wrong: nothing new is begun.
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def _one(self, job: Job) -> dict[str, Any]:
        """Do one run in a project of its own, and return its line."""

        task = task_called(self.items.task)
        place = self.folder / "work" / job.item.id / job.condition.replace(" ", "-")
        began = datetime.now(UTC)
        line: dict[str, Any] = {
            "item": job.item.id,
            "kind": job.item.kind,
            "condition": job.condition,
            "repeat": job.repeat,
            "started_at": began.isoformat(timespec="seconds"),
        }
        try:
            project = Project.new(place / f"rep{job.repeat}", self.tool, self.models_file)
            answer = task.perform(
                Work(job.item, self.items.folder, project, job.condition, self.model, self.limits)
            )
        except EvalError:
            raise  # a setting is wrong: every other run would fail in the same way
        except CommandFailed as error:
            return {**line, "outcome": "fault", "given": {}, "problem": str(error), "runs": []}
        except Exception:  # a bug of the evaluation must not lose the runs that went well
            return {
                **line,
                "outcome": "fault",
                "given": {},
                "problem": traceback.format_exc(),
                "runs": [],
            }
        runs = [
            {k: v for k, v in asdict(run).items() if k not in ("caller", "calls")}
            for run in answer.runs
        ]
        bad = next((r["outcome"] for r in runs if r["outcome"] != "finished"), "finished")
        return {
            **line,
            "outcome": bad,
            "given": answer.given,
            "problem": next((r["problem"] for r in runs if r["problem"]), ""),
            # Whether the line was there that an answer in words is to end with.
            "read": bool(runs) and answer_line(_first_said(runs)) is not None,
            "runs": runs,
        }

    def _write_about(self) -> None:
        about = {
            "set": self.items.name,
            "task": self.items.task,
            "made_with": self.items.made_with,
            "model": asdict(self.model) if self.model else None,
            "limits": asdict(self.limits),
            "semantic_agent": self.tool.version(),
            "wheel": self.tool.wheel(),
            "semantic_agent_eval": __version__,
        }
        file = self.folder / "about.json"
        if file.is_file():
            before = json.loads(file.read_text(encoding="utf-8"))
            must_agree = ("limits", "semantic_agent", "wheel", "made_with")
            changed = [k for k in must_agree if before.get(k) != about[k]]
            if changed:
                raise EvalError(
                    f"{self.folder} holds results with other values of: {', '.join(changed)}. "
                    "They cannot be mixed. Move that folder away, or give --name."
                )
            return
        file.write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")


def read_results(file: Path) -> list[dict[str, Any]]:
    """Read the lines of an evaluation. Of a run that was done again, only the last one counts."""

    if not file.is_file():
        return []
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result = json.loads(line)
            latest[(result["item"], result["condition"], result["repeat"])] = result
    return list(latest.values())


def unread_answer(result: dict[str, Any]) -> str:
    """Return the words of an answer that lacks the line it was to end with; else "".

    Where two agents work one after the other, it is the first that is asked for the line.
    """

    if result["outcome"] != "finished" or not result["runs"]:
        return ""
    said = _first_said(result["runs"])
    # Results of before 18 December 2026 do not say whether the line was read. At that time it was
    # read only where it stood by itself.
    read = result.get("read", _BY_ITSELF.search(said) is not None)
    return "" if read else said


def _first_said(runs: list[dict[str, Any]]) -> str:
    return str(runs[0]["result"].get("answer") or runs[0]["answer"])


_BY_ITSELF = re.compile(r"^[\s*_>`#-]*ANSWER\s*[*_`]*\s*:", re.IGNORECASE | re.MULTILINE)


# ----- what a person read -------------------------------------------------------------------

READINGS = "readings.jsonl"


def fingerprint_of(result: dict[str, Any]) -> str:
    """Return a short fingerprint of what the first agent of a run said."""

    said = _first_said(result["runs"]) if result["runs"] else ""
    return hashlib.sha256(said.encode()).hexdigest()[:12]


def read_readings(folder: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Read what a person found, for the answers of one results folder that no program can read.

    The last reading of a run counts. A reading holds the fingerprint of the answer it is about:
    if the run is done again, the answer is another one, and the reading no longer counts.
    """

    file = folder / READINGS
    if not file.is_file():
        return {}
    found = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            reading = json.loads(line)
            found[reading["item"], reading["condition"], reading["repeat"]] = reading
    return found


def as_read(
    task: Task, item: Item, result: dict[str, Any], readings: dict[Any, dict[str, Any]]
) -> tuple[dict[str, Any], str, str]:
    """Return the answer of a run as it counts: what was given, the words that no program can
    read (or ""), and who read them (or "").

    Where a person read an answer without its line and found it right, the right values stand
    where the program could read nothing. Where the person found it wrong, it stays as it is, and
    is no longer waiting to be read.
    """

    unread = unread_answer(result) if task.by_a_line else ""
    key = (result["item"], result["condition"], result["repeat"])
    reading = readings.get(key)
    if not unread or reading is None or reading["answer"] != fingerprint_of(result):
        return result["given"], unread, ""
    given = {**result["given"], **task.right_line(item)} if reading["right"] else result["given"]
    return given, "", reading["by"]


def write_reading(folder: Path, result: dict[str, Any], *, right: bool, by: str) -> None:
    """Keep what a person found about one answer."""

    reading = {
        "item": result["item"],
        "condition": result["condition"],
        "repeat": result["repeat"],
        "answer": fingerprint_of(result),
        "right": right,
        "by": by,
        "on": datetime.now(UTC).date().isoformat(),
    }
    with (folder / READINGS).open("a", encoding="utf-8") as file:
        file.write(json.dumps(reading, ensure_ascii=False) + "\n")


def in_one_line(result: dict[str, Any]) -> str:
    """Say what came of a run, for whoever watches."""

    steps = sum(run["steps"] for run in result["runs"])
    used = sum(run["tokens_in"] + run["tokens_out"] for run in result["runs"])
    cost = f", {steps} steps, {used:,} tokens" if result["runs"] else ""
    problem = result["problem"].strip().splitlines()
    why = f": {problem[-1][:160]}" if problem and result["outcome"] != "finished" else ""
    return (
        f"{result['item']} ({result['kind']}), {result['condition']}, "
        f"repeat {result['repeat']}: {result['outcome']}{cost}{why}"
    )
