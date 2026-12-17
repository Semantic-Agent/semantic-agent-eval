"""A semantic-agent project for one run, and what the evaluation does in it.

Every run gets a new project. It stands by itself: the user's own settings, models and notes are
switched off in its manifest, and it has a copy of ``config/models.toml``. So two runs share
nothing, and one that goes wrong spoils no other.

The evaluation plays the user here: it adds the ontologies and, where a task asks for it, accepts
what the agent proposed, under the name "evaluation". The agent never decides.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdflib import Graph

from semantic_agent_eval.ontologies.graphs import read_graph
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tool import CommandFailed, Tool, last_words

# Who the evaluation is, in the records of a project.
NAME = "evaluation"

_MANIFEST = f"""\
# Written by semantic-agent-eval. The project stands by itself: nothing of the user's is read.
[system]
system_workspace = false

[you]
name = "{NAME}"
"""


_ENDPOINT = """
[endpoints.memory]
kind = "managed"
engine = "oxigraph"
port = {port}
"""


@dataclass(frozen=True)
class Model:
    """Which model answers, and how hard it thinks (None: as config/models.toml says)."""

    name: str
    effort: str | None = None

    @property
    def label(self) -> str:
        """A name for folders and tables: ``claude`` or ``claude@high``."""

        base = re.sub(r"[^A-Za-z0-9._-]+", "-", self.name)
        return f"{base}@{self.effort}" if self.effort else base

    def words(self) -> list[str]:
        """The options that name it on a command."""

        return ["--model", self.name, *(["--effort", self.effort] if self.effort else [])]


@dataclass(frozen=True)
class AgentRun:
    """What became of one run of an agent, read from its record."""

    outcome: str  # "finished", "step limit", ... ; "no record" if the tool left none
    result: dict[str, Any]  # what the agent handed in; empty if it handed in nothing
    answer: str  # its last words, for the assistant in -p mode
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    problem: str = ""
    run: str = ""  # the id of the record
    caller: str = ""  # how the run is named in what it made
    agents: tuple[str, ...] = ()  # who worked on it: two, if the job was handed over
    calls: tuple[tuple[str, bool], ...] = ()  # the tools it called, and whether each worked


class Project:
    """One project folder."""

    def __init__(self, folder: Path, tool: Tool, models_file: Path) -> None:
        self.folder = folder
        self.tool = tool
        self.models_file = models_file
        self.space = folder / ".semantic-space"

    @classmethod
    def new(cls, folder: Path, tool: Tool, models_file: Path) -> Project:
        """Make an empty project in ``folder``. What was there before is removed."""

        if folder.exists():
            shutil.rmtree(folder)
        space = folder / ".semantic-space"
        space.mkdir(parents=True)
        (space / "config.toml").write_text(_MANIFEST, encoding="utf-8")
        shutil.copyfile(models_file, space / "models.toml")
        return cls(folder, tool, models_file)

    def another(self, name: str) -> Project:
        """Make a second project for the same run, in a folder of this one. They share nothing."""

        return Project.new(self.folder / name, self.tool, self.models_file)

    def run(self, *words: str, must_work: bool = True, timeout: float = 600) -> str:
        """Run a command of the tool in this project, and return what it printed."""

        ran = self.tool.run(list(words), folder=self.folder, timeout=timeout, must_work=must_work)
        return ran.out

    # ----- what the user does ------------------------------------------------------------

    def add(self, name: str, file: Path) -> None:
        """Take an ontology file into the project."""

        self.run("add", str(file), "--name", name)

    def block_about(self, ontology: str, thing: str) -> str:
        """Take the block about a thing; return its id."""

        return _id("b", self.run("block", "get", ontology, "--about", thing))

    def propose_replace(self, block: str, turtle: str, note: str = "") -> str:
        """Propose to replace a block by a rewritten one; return the proposal's id."""

        file = self._text(turtle, ".ttl")
        noted = ["--note", note] if note else []
        return _id("p", self.run("propose", "replace", block, str(file), *noted))

    def propose_add(self, ontology: str, turtle: str, note: str = "") -> str:
        """Propose to add statements; return the proposal's id."""

        file = self._text(turtle, ".ttl")
        noted = ["--note", note] if note else []
        return _id("p", self.run("propose", "add", ontology, str(file), *noted))

    def accept(self, proposal: str) -> str | None:
        """Accept a proposal. Returns None, or what the tool said if it refused."""

        try:
            self.run("proposal", "accept", proposal, "--by", NAME)
        except CommandFailed as error:
            return error.said
        return None

    def reject(self, proposal: str, reason: str) -> None:
        """Turn a proposal down."""

        self.run("proposal", "reject", proposal, "--reason", reason, "--by", NAME)

    def write_note(self, ontology: str, about: str, text: str, *, verify: bool = True) -> str:
        """Write down a note about a thing, and verify it unless told not to; return its id."""

        said = self.run("block", "write", "--ontology", ontology, "--about", about, "--text", text)
        block = _id("b", said)
        if verify:
            self.run("block", "verify", block, "--by", NAME)
        return block

    def put_file(self, name: str, text: str) -> None:
        """Put a text file into the project folder, where the assistant can read it."""

        (self.folder / name).write_text(text, encoding="utf-8")

    @contextmanager
    def endpoint(self) -> Iterator[None]:
        """Keep the long-term memory running: ``with project.endpoint(): ...``.

        Its server takes a port of its own, so that projects can go side by side.
        """

        with closing(socket.socket()) as finder:
            finder.bind(("127.0.0.1", 0))
            port = finder.getsockname()[1]
        with (self.space / "config.toml").open("a", encoding="utf-8") as manifest:
            manifest.write(_ENDPOINT.format(port=port))
        self.run("endpoint", "up")
        try:
            yield
        finally:
            self.run("endpoint", "down", must_work=False)

    def ontology(self, name: str) -> Graph:
        """Return an ontology as it stands now, with every accepted change."""

        file = self.folder / f"exported-{name}.ttl"
        self.run("export", name, "--to", str(file), "--force")
        return read_graph(file)

    def _text(self, text: str, ending: str) -> Path:
        """Write a text into a file of the project, for a command that reads one."""

        folder = self.folder / "files"
        folder.mkdir(exist_ok=True)
        file = folder / f"{len(list(folder.iterdir())) + 1:03d}{ending}"
        file.write_text(text, encoding="utf-8")
        return file

    # ----- what an agent does ------------------------------------------------------------

    def run_agent(self, agent: str, goal: str, model: Model, limits: Limits) -> AgentRun:
        """Run a specialist on a goal, with a real model, and read its record."""

        words = [
            *("agent", "run", agent, goal, *model.words()),
            *("--max-steps", str(limits.steps), "--max-seconds", str(limits.seconds)),
        ]
        # A run ends by itself at its limit. The time here is only for a tool that hangs.
        ran = self.tool.run(
            words, folder=self.folder, timeout=limits.seconds * 2 + 900, must_work=False
        )
        return self._last_run(ran.error or ran.out)

    def ask_assistant(self, goal: str, model: Model, limits: Limits) -> AgentRun:
        """Give the assistant one task in -p mode, with a real model, and read its record."""

        words = ["-p", goal, "--json", *model.words()]
        ran = self.tool.run(
            [*words, "--steps", str(limits.steps), "--seconds", str(limits.seconds)],
            folder=self.folder,
            timeout=limits.seconds * 2 + 900,
            must_work=False,
        )
        found = self._last_run(ran.error or ran.out)
        try:
            said = json.loads(ran.out)
        except json.JSONDecodeError:
            return found
        outcome = "finished" if said.get("ok") else (said.get("error") or found.outcome)
        return AgentRun(**{**vars(found), "answer": said.get("answer", ""), "outcome": outcome})

    def _last_run(self, said: str) -> AgentRun:
        """Read the record of the run that ended last.

        A matcher may hand its job over: then there are two records, the result is that of the
        second, and the cost is that of both.
        """

        records = [
            json.loads(file.read_text(encoding="utf-8"))
            for file in (self.space / "runs").glob("r-*.json")
        ]
        if not records:
            return AgentRun("no record", {}, "", problem=last_words(said))
        records.sort(key=lambda r: r["started_at"])
        last = records[-1]
        chain = [last]
        while chain[0].get("handed_over_by"):
            before = next((r for r in records if r["id"] == chain[0]["handed_over_by"]), None)
            if before is None:
                break
            chain.insert(0, before)
        steps = [step for record in chain for step in record["steps"]]
        return AgentRun(
            outcome=last["outcome"],
            result=last.get("result") or {},
            answer=steps[-1]["reply"] if steps else "",
            steps=len(steps),
            tokens_in=sum(s["input_tokens"] for s in steps),
            tokens_out=sum(s["output_tokens"] for s in steps),
            seconds=round(
                sum(s["seconds"] + sum(c["seconds"] for c in s["calls"]) for s in steps), 1
            ),
            problem=last.get("problem", ""),
            run=last["id"],
            caller=f"agent {last['agent']}, run {last['id']}",
            agents=tuple(record["agent"] for record in chain),
            calls=tuple((c["name"], bool(c["ok"])) for s in steps for c in s["calls"]),
        )

    # ----- what is in the records --------------------------------------------------------

    def proposals(self, made_by: str = "") -> list[dict[str, Any]]:
        """Return the proposals of the project, the oldest first; or only those of one run."""

        return self._records("proposals", "p-*.json", made_by)

    def alignments(self, made_by: str = "") -> list[dict[str, Any]]:
        """Return the alignments of the project, the oldest first; or only those of one run."""

        return self._records("alignments", "a-*.json", made_by)

    def blocks(self) -> list[dict[str, Any]]:
        """Return the blocks of the project."""

        return [
            json.loads(file.read_text(encoding="utf-8"))
            for file in sorted((self.space / "blocks").glob("b-*.json"))
        ]

    def judgments(self) -> list[dict[str, Any]]:
        """Return the judgments of the project, the oldest first."""

        return self._records("judgments", "j-*.json", "", by="asked_at")

    def _records(
        self, folder: str, pattern: str, made_by: str, by: str = "created_at"
    ) -> list[dict[str, Any]]:
        records = [
            json.loads(file.read_text(encoding="utf-8"))
            for file in (self.space / folder).glob(pattern)
        ]
        kept = [r for r in records if not made_by or r.get("created_by") == made_by]
        return sorted(kept, key=lambda r: str(r[by]))


def judged(judgments: list[dict[str, Any]]) -> AgentRun:
    """Sum up judgments as one run. A judgment is a question to a model, and not an agent."""

    last = judgments[-1]["answer"] if judgments else {}
    return AgentRun(
        "finished",
        last,
        str(last.get("reason", "")),
        steps=sum(j["tries"] for j in judgments),
        tokens_in=sum(j["input_tokens"] for j in judgments),
        tokens_out=sum(j["output_tokens"] for j in judgments),
        seconds=sum(j["seconds"] for j in judgments),
        run=judgments[-1]["id"] if judgments else "",
    )


def _id(letter: str, said: str) -> str:
    """Find the first id of a kind ("b-...", "p-...") in what a command printed."""

    found = re.search(rf"\b{letter}-[0-9a-f]{{10}}\b", said)
    if found is None:
        raise CommandFailed([letter], f"no id in: {said[:200]}")
    return found[0]
