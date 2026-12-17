"""SPARQL: is a question turned into a query that gives the right answer?

The assistant gets a question in one task without a chat (``-p``), may look into the ontology with
its tools, and has to return a query. The query is run here, on the file of the item, and what it
finds is held against what the reference query finds: so a query that is written in another way
and is right counts as right.

A query of a model is not trusted: it is run in a process of its own that is stopped after a
while, and one that would reach another server is not run at all.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.tasks.asking import answers
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work
from semantic_agent_eval.tasks.questions import exact_and_overlap, items_that_ask

SECONDS_FOR_A_QUERY = 60


class Sparql(Task):
    """See the top of this file."""

    name = "sparql"
    group = "downstream"
    question = "Is a question turned into a SPARQL query that gives the right answer?"
    done_by = "semantic-agent -p"
    main = "exact"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Ask for a query in place of an answer."""

        yield from items_that_ask(
            self.name,
            making,
            lambda asked, _number: (
                f"Write one SPARQL SELECT query that answers this question: {asked} The query "
                "selects one variable: the things asked for, or the number. It runs on the "
                "ontology as it is stated, without a reasoner. Look at how the ontology states "
                "such things before you write it. Answer with the query alone, in a code block, "
                "with every prefix it uses declared."
            ),
        )

    def perform(self, work: Work) -> Answer:
        """Let the assistant write a query, and run it."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        run = work.project.ask_assistant(work.item.goal, work.the_model(), work.limits)
        query = query_in(run.answer)
        if not query:
            return Answer({"query": "", "problem": "no query in the answer"}, (run,))
        found, problem = run_safely(work.set_folder / work.item.ontologies[name], query)
        return Answer({"query": query, "answers": found, "problem": problem}, (run,))

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Does the query run, and does it find what is right?"""

        runs = bool(given.get("query")) and not given.get("problem")
        answered = given.get("answers", []) if runs else []
        return {**exact_and_overlap(answered, item.gold["answers"]), "query_runs": float(runs)}


def query_in(text: str) -> str:
    """Return the query in an answer: the last code block that holds a SELECT, or the whole."""

    blocks = re.findall(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.DOTALL)
    holding = [b for b in blocks if re.search(r"\bselect\b", b, re.IGNORECASE)]
    if holding:
        return str(holding[-1]).strip()
    return text.strip() if re.match(r"\s*(prefix|base|select)\b", text, re.IGNORECASE) else ""


def run_safely(ontology: Path, query: str) -> tuple[list[str], str]:
    """Run a query on a file, in a process of its own; return what it found, or the problem."""

    bare = re.sub(r"<[^>]*>|\"[^\"]*\"|#.*", " ", query)
    if re.search(r"\b(service|from|load)\b", bare, re.IGNORECASE):
        return [], "not run: the query would read something other than the ontology"
    try:
        done = subprocess.run(
            [sys.executable, "-m", "semantic_agent_eval.tasks.sparql", str(ontology)],
            input=query,
            capture_output=True,
            text=True,
            timeout=SECONDS_FOR_A_QUERY,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [], f"no end after {SECONDS_FOR_A_QUERY} seconds"
    if done.returncode != 0:
        return [], (done.stderr.strip().splitlines() or ["the query failed"])[-1]
    found: list[str] = json.loads(done.stdout)
    return found, ""


if __name__ == "__main__":  # the process of its own: a query comes in, its answers go out
    from semantic_agent_eval.ontologies.graphs import read_graph

    print(json.dumps(answers(read_graph(Path(sys.argv[1])), sys.stdin.read())))
