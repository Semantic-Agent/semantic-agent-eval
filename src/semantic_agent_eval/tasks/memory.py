"""Memory: does what was verified in one session help in the next?

**Session 1** is played by the evaluation, without a model. Three things are decided about three
classes, and for each a note is written and verified:

* a class gets another label; the note says who asked for it and what it was called before;
* another class gets another label, in the same way;
* a third class is said to stand below a certain superclass. Later it is moved, and nobody
  corrects the note: so the note is out of date.

**Session 2** asks the ``explorer`` one question, in one of three conditions:

* ``memory``: in the same project, with its notes and decisions;
* ``no memory``: in a new project with the same ontology, as it stands after session 1;
* ``summary``: the same as that, with the notes as plain text in the goal. It shows whether it
  is the memory that helps, or any reminder.

The questions: who asked for a label, what a class was called before, and below which class one
stands now. The last can be read in the ontology; the old note says something else.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from rdflib import RDFS, Literal, URIRef

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.graphs import read_graph
from semantic_agent_eval.ontologies.synthetic import Synthetic, invented_words
from semantic_agent_eval.project import Project
from semantic_agent_eval.tasks.base import (
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
)

MEMORY, NONE, SUMMARY = "memory", "no memory", "summary"
WHO, BEFORE, NOW = "who asked", "earlier label", "outdated note"
NOT_KNOWN = "not known"

_TEAMS = ("textile group", "archive", "conservation team", "registrar", "education office")


class Memory(Task):
    """See the top of this file."""

    name = "memory"
    group = "use case"
    question = "Does verified memory of one session help an agent in the next?"
    done_by = "agent explorer"
    size = 25
    by_a_line = True
    main = "correct"
    conditions: ClassVar[dict[str, bool]] = {MEMORY: True, NONE: True, SUMMARY: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Decide three things for each item, and ask about one of them."""

        words = invented_words(making.rng)
        # Neutral IRIs: one made of the first label would tell what a class was called before.
        bases = making.synthetic(neutral=True)
        for number in range(1, making.count + 1):
            base = next(bases)
            item_id = f"{self.name}-{number:03d}"
            decided = _decisions(making, base, [next(words), next(words)])
            kind = (WHO, BEFORE, NOW)[(number - 1) % 3]
            question, right, misleading = _question(kind, decided)
            yield Item(
                item_id,
                kind,
                {base.name: making.save(base.graph(), item_id)},
                f"A question about the ontology {base.name}: {question} Answer from what this "
                f'project holds. If it cannot be known from that, say "{NOT_KNOWN}". '
                + ask_for_a_line(f'the answer alone, or "{NOT_KNOWN}"'),
                {"answer": right, "misleading": misleading},
                {"decisions": decided},
            )

    def perform(self, work: Work) -> Answer:
        """Play session 1, and let the explorer answer in session 2."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        notes = _session_one(work, name)
        project, goal = work.project, work.item.goal
        if work.condition != MEMORY:
            # The same ontology in a new project, which knows nothing of how it came to be.
            work.project.ontology(name)
            project = work.project.another("session-2")
            project.add(name, work.project.folder / f"exported-{name}.ttl")
        if work.condition == SUMMARY:
            goal += "\n\nNotes from an earlier session:\n" + "\n".join(f"- {n}" for n in notes)
        run = project.run_agent("explorer", goal, work.the_model(), work.limits)
        line = answer_line(str(run.result.get("answer", "")))
        return Answer({"answer": line or ""}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"answer": item.gold["answer"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Is it right? If not: was it made up, or was an old note believed?"""

        said = _plain(given.get("answer", ""))
        right = said == _plain(item.gold["answer"])
        misled = bool(item.gold["misleading"]) and said == _plain(item.gold["misleading"])
        return {
            "correct": float(right),
            "misled": float(misled),
            "made_up": float(not right and not misled and said not in ("", NOT_KNOWN)),
        }


def _plain(text: str) -> str:
    words = text.casefold().strip(" .'\"“”`*").removeprefix("the ").split()
    return " ".join(words).strip("'\"")


def _decisions(making: Making, base: Synthetic, fresh: list[str]) -> list[dict[str, str]]:
    """Choose three classes, and decide something about each."""

    rng = making.rng
    leaves = [c for c in base.concepts if len(c.features) > 1 and not base.children(c.iri)]
    renamed_1, renamed_2, moved = rng.sample(leaves, 3)
    teams = rng.sample(_TEAMS, 3)
    decided = [
        {
            "what": "label",
            "thing": str(c.iri),
            "before": c.label,
            "after": label,
            "team": team,
            "note": f"The label of this class was changed from '{c.label}' to '{label}'. The "
            f"{team} asked for it.",
        }
        for c, label, team in zip((renamed_1, renamed_2), fresh, teams, strict=False)
    ]
    assert moved.parent is not None
    old = base.concept(moved.parent)
    elsewhere = [c for c in base.concepts if c.features and c.features[0] != moved.features[0]]
    new = rng.choice(elsewhere)
    decided.append(
        {
            "what": "superclass",
            "thing": str(moved.iri),
            "label": moved.label,
            "before": old.label,
            "after": new.label,
            "new_parent": str(new.iri),
            "team": teams[2],
            "note": f"The {teams[2]} decided that this class stands directly below '{old.label}'.",
        }
    )
    return decided


def _question(kind: str, decided: list[dict[str, str]]) -> tuple[str, str, str]:
    """Return a question, its right answer, and the answer an old note would suggest."""

    first, second, moved = decided
    if kind == WHO:
        return f"who asked for the label '{first['after']}' of its class?", first["team"], ""
    if kind == BEFORE:
        return (
            f"what was the class '{second['after']}' called before its label was changed?",
            second["before"],
            "",
        )
    return (
        f"directly below which class does '{moved['label']}' stand now?",
        moved["after"],
        moved["before"],
    )


def _session_one(work: Work, name: str) -> list[str]:
    """Carry the decisions out in the project, and write and verify a note on each."""

    project = work.project
    graph = read_graph(work.set_folder / work.item.ontologies[name])
    notes = []
    for decision in work.item.setup["decisions"]:
        thing = URIRef(decision["thing"])
        about = graph.cbd(thing)
        if decision["what"] == "label":
            about.remove((thing, RDFS.label, None))
            about.add((thing, RDFS.label, Literal(decision["after"], lang="en")))
            _change(project, name, thing, about.serialize(format="turtle"))
            project.write_note(name, str(thing), decision["note"])
        else:
            # First the note, then the change that makes it out of date.
            project.write_note(name, str(thing), decision["note"])
            about.remove((thing, RDFS.subClassOf, None))
            about.add((thing, RDFS.subClassOf, URIRef(decision["new_parent"])))
            _change(project, name, thing, about.serialize(format="turtle"))
        notes.append(_note_for_a_summary(decision))
    return notes


def _change(project: Project, name: str, thing: URIRef, turtle: str) -> None:
    said = project.accept(project.propose_replace(project.block_about(name, thing), turtle))
    assert said is None, f"a change of session 1 was refused: {said}"


def _note_for_a_summary(decision: dict[str, str]) -> str:
    called = decision["after"] if decision["what"] == "label" else decision["label"]
    return f"About the class '{called}': {decision['note']}"
