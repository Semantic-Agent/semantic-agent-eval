"""What every task has in common.

A task answers four questions, one method each:

* ``make``     what are the items, and what is the right answer of each?
* ``perform``  how is an item worked on, in a project of its own?
* ``score``    how good is an answer? It only looks at the item and at what was answered, so
  scores can be worked out again without any run.
* ``conditions``  in which ways is each item worked on, and which of them ask a model?

Most tasks have two conditions: ``agent``, which asks a model, and ``baseline``, which does not
and shows what can be had without one.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, ClassVar

from rdflib import Graph

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import Names, read_graph, write_graph
from semantic_agent_eval.ontologies.sources import Source, real_ontology
from semantic_agent_eval.ontologies.synthetic import Names as NameStyle
from semantic_agent_eval.ontologies.synthetic import Synthetic, make_synthetic
from semantic_agent_eval.project import AgentRun, Model, Project
from semantic_agent_eval.settings import Limits

# The two conditions most tasks have.
AGENT, BASELINE = "agent", "baseline"

Scores = dict[str, float]


@dataclass(frozen=True)
class Making:
    """What a set of items is made from."""

    folder: Path  # the folder of the set: the ontology files go into its ontologies/
    source: Source
    names: NameStyle  # of the synthetic ontologies
    seed: int
    count: int  # how many items
    size: int  # how many classes a synthetic ontology has
    language: str  # for the tasks that are about another language
    root: Path  # the folder of this repository
    crm: Path | None

    @cached_property
    def rng(self) -> random.Random:
        """The one source of chance: with the same seed the same set is made."""

        return random.Random(f"{self.seed}-{self.source}-{self.names}")

    @cached_property
    def real(self) -> Graph:
        """The real ontology of the set: Pizza or CIDOC-CRM."""

        return real_ontology(self.source, self.root, self.crm)

    def synthetic(self, **wanted: Any) -> Iterator[Synthetic]:
        """Go on making synthetic ontologies, each used for five items.

        Items of one ontology are alike. With a new one every five items, a result does not
        rest on the luck of a single ontology.
        """

        wanted = {"size": self.size, "names": self.names, **wanted}
        while True:
            one = make_synthetic(self.rng, **wanted)
            for _ in range(5):
                yield one

    def save(self, graph: Graph, name: str) -> str:
        """Write an ontology of the set, and return its path within the set's folder."""

        write_graph(graph, self.folder / "ontologies" / f"{name}.ttl")
        return f"ontologies/{name}.ttl"


@dataclass(frozen=True)
class Work:
    """One item to be worked on: where, in which condition, and with which model."""

    item: Item
    set_folder: Path
    project: Project
    condition: str
    model: Model | None  # None in a condition that asks no model
    limits: Limits

    def add_ontologies(self) -> None:
        """Take the ontologies of the item into the project."""

        for name, file in self.item.ontologies.items():
            self.project.add(name, (self.set_folder / file).resolve())

    def names(self, ontology: str) -> Names:
        """Return what finds the things of an ontology by the names an agent gives them."""

        return names_in(self.set_folder / self.item.ontologies[ontology])

    def the_model(self) -> Model:
        """Return the model, in a condition that has one."""

        assert self.model is not None, f"the condition '{self.condition}' needs a model"
        return self.model


@lru_cache(maxsize=64)
def names_in(file: Path) -> Names:
    """Read the names of an ontology file, once for each file."""

    return Names(read_graph(file))


@dataclass(frozen=True)
class Answer:
    """What came of an item: the answer in the form the task wants, and the runs behind it."""

    given: dict[str, Any]
    runs: tuple[AgentRun, ...] = field(default=())


class Task(ABC):
    """A task. See the top of this file."""

    name: ClassVar[str]
    group: ClassVar[str]  # "function", "use case" or "downstream"
    question: ClassVar[str]  # what the task finds out, in one sentence
    done_by: ClassVar[str]  # the agent or command that is evaluated
    sources: ClassVar[tuple[Source, ...]] = ("synthetic",)
    by_a_line: ClassVar[bool] = False  # whether the answer is read from a line "ANSWER: ..."
    in_a_language: ClassVar[bool] = False  # whether --language says something to it
    size: ClassVar[int] = 40  # of a synthetic ontology, unless the user says otherwise
    limits: ClassVar[Limits] = Limits(steps=30, seconds=900)
    main: ClassVar[str]  # the score that counts most
    # From which scores on an item counts as done, for the question "does it work?". Every score
    # named here must be reached; unless a task says otherwise, the main one must be 1.
    enough: ClassVar[dict[str, float]] = {}
    # The conditions, and whether each asks a model.
    conditions: ClassVar[dict[str, bool]] = {AGENT: True, BASELINE: False}

    @abstractmethod
    def make(self, making: Making) -> Iterable[Item]:
        """Make the items of a set."""

    @abstractmethod
    def perform(self, work: Work) -> Answer:
        """Work on one item in one condition. The project is new and empty."""

    @abstractmethod
    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Hold an answer against the right one. An empty answer scores as a wrong one."""

    def done(self, scores: Scores) -> bool:
        """Say whether an item with these scores was done: yes or no."""

        wanted = self.enough or {self.main: 1.0}
        # (A kind of item that does not have a score is not held to it.)
        return all(scores[name] >= least - 1e-9 for name, least in wanted.items() if name in scores)

    def right_line(self, item: Item) -> dict[str, Any]:
        """Return what the line "ANSWER: ..." gives when it holds the right answer.

        Used where a person has read an answer that lacks the line, and found it right: these
        values take the place of what the program could not read. Only for a task that reads
        such a line (``by_a_line``).
        """

        raise NotImplementedError(f"{self.name} reads no line")

    def void(self, made_with: dict[str, Any], given: dict[str, Any]) -> str:
        """Say why a run shows nothing about the tool, if the test itself was at fault; else "".

        Such a run is neither a yes nor a no. It is left out of the scores, and named with its
        reason.
        """

        return ""

    def evaluated(self) -> str:
        """Return the condition that the tool is judged by: the others are there to compare."""

        return next(iter(self.conditions))


# ----- answers in words ------------------------------------------------------------------

# An agent answers in sentences. So that a program can read what it found, it is asked to end
# with one line of this form. What it says before that is kept, and not scored. Some models write
# the word at the end of a paragraph: in capital letters it counts there too.
_LINE = re.compile(
    r"(?:^[\s*_>`#-]*(?i:ANSWER)|(?<=\s)[*_`]*ANSWER)\s*[*_`]*\s*:\s*(.*)$", re.MULTILINE
)


def ask_for_a_line(what: str) -> str:
    """Return the sentence that asks for the line."""

    return f'End your answer with one line that begins with "ANSWER:" and holds {what}.'


def answer_line(text: str) -> str | None:
    """Return what the last line of this form holds, or None if there is none."""

    found = _LINE.findall(text)
    return found[-1].strip("*_` \t\r") if found else None


def listed(line: str | None) -> list[str]:
    """Split a line of names at its semicolons. "none" is the empty list."""

    names = [name.strip() for name in (line or "").split(";")]
    return [name for name in names if name and name.casefold() not in ("none", "(none)", "-")]


def found_things(line: str | None, names: Names) -> tuple[list[str], list[str]]:
    """Return the IRIs of the things a line names, and the names that name nothing."""

    things, unknown = [], []
    for name in listed(line):
        iri = names.find(name)
        if iri is None:
            unknown.append(name)
        else:
            things.append(iri)
    return list(dict.fromkeys(things)), unknown


def first_class(said: str) -> str | None:
    """Return the first class in what "search" or "subsumption superclasses" printed."""

    found = re.search(r"^\s*[\d.]+\s+class\s+(\S+)", said, re.MULTILINE)
    return found[1] if found else None
