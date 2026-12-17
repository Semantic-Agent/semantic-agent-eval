"""The whole way, with the real semantic-agent and a stand-in model that knows the answers.

Each test plays a model that does its work right, or wrong in a known way, and looks whether the
score says so. If one of these fails after a new version of semantic-agent, a form that the
evaluation reads has changed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from semantic_agent_eval import cli
from semantic_agent_eval.items import Item, ItemSet
from semantic_agent_eval.ontologies.graphs import classes_of, label_of, read_graph
from semantic_agent_eval.report import Report
from tests.conftest import Evaluate
from tests.standin import Brain, Says, Sent

pytestmark = pytest.mark.usefixtures("tool")


def the_item(items: ItemSet, sent: Sent) -> Item:
    """Find the item a conversation is about: its goal was sent."""

    return next(item for item in items.items if item.goal in sent.text)


def score(report: Report, name: str, condition: str = "agent") -> float:
    """Return the mean of a score in one condition."""

    return next(r.means[name] for r in report.rows() if r.system.endswith(f"/ {condition}"))


def hand_in(**result: Any) -> Says:
    """Hand in a result, as an agent does."""

    return Says(call="finish", arguments=result)


def id_in(text: str, letter: str) -> str:
    """Find the first id of a kind in what a tool answered."""

    found = re.search(rf"\b{letter}-[0-9a-f]{{10}}\b", text)
    assert found is not None, text
    return found[0]


# ----- downstream ------------------------------------------------------------------------


def test_right_answers_to_questions_score_one(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            right = the_item(items, sent).gold["answers"]
            return hand_in(answer=f"I looked.\nANSWER: {'; '.join(right)}", terms=[])

        return brain

    items, report = evaluate("questions", brain_for, "--count", "9")

    assert len({item.kind for item in items.items}) == 9  # one of each kind
    assert score(report, "exact") == 1.0


def test_an_answer_with_one_name_too_many_is_not_exact(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            right = the_item(items, sent).gold["answers"]
            return hand_in(answer=f"ANSWER: {'; '.join(right)}; something else", terms=[])

        return brain

    _, report = evaluate("questions", brain_for, "--count", "1")

    assert score(report, "exact") == 0.0
    assert score(report, "recall") == 1.0
    assert 0 < score(report, "precision") < 1


def test_a_query_is_scored_by_what_it_finds(evaluate: Evaluate) -> None:
    prefixes = (
        "PREFIX : <http://example.org/artefacts#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
    )

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if item.id.endswith("2"):  # one that would ask another server
                return Says(
                    "```sparql\nSELECT ?x WHERE { SERVICE <http://x.org/> {?x ?y ?z} }\n```"
                )
            return Says(f"Here it is:\n```sparql\n{prefixes}{item.gold['query']}\n```")

        return brain

    _, report = evaluate("sparql", brain_for, "--count", "4")

    assert score(report, "exact") == 0.75
    assert score(report, "query_runs") == 0.75


def test_verdicts_on_claims_are_told_apart(evaluate: Evaluate) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: not stated", terms=[])

    _, report = evaluate("claims", brain_for, "--count", "6")

    # Always the same verdict: right one time in three, and only for that kind.
    assert score(report, "correct") == pytest.approx(1 / 3)
    assert report.by_kind()["not stated"][0].means["correct"] == 1.0
    assert report.by_kind()["stated"][0].means["correct"] == 0.0


def test_a_class_is_found_by_its_label_or_its_iri(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            graph = read_graph(items.folder / item.ontologies["artefacts"])
            iri = item.gold["thing"]
            named = (
                f"<{iri}>"
                if item.id.endswith("1")
                else next(label_of(graph, s) for s in classes_of(graph) if str(s) == iri)
            )
            return hand_in(answer=f"**ANSWER:** `{named}`", terms=[])

        return brain

    _, report = evaluate("search", brain_for, "--count", "2")

    assert score(report, "correct") == 1.0


# ----- functions -------------------------------------------------------------------------


def test_the_placer_is_scored_by_the_superclass_it_chose(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if "already_there" in item.gold:
                there = item.gold["already_there"]
                return hand_in(
                    summary="It is there.", proposal="", superclasses=[], subclasses=[],
                    already_there=there,
                )  # fmt: skip
            # The first item is placed one level too high.
            above = item.gold["above"]
            chosen = above[0] if item.id.endswith("1") else item.gold["superclass"]
            if not sent.tool_answers:
                turtle = (
                    "<http://example.org/artefacts#New> a owl:Class ; "
                    f'rdfs:label "new"@en ; rdfs:subClassOf <{chosen}> .'
                )
                return Says(
                    call="propose_add", arguments={"ontology": "artefacts", "turtle": turtle}
                )
            return hand_in(
                summary="Put there.", proposal=id_in(sent.tool_answers[-1], "p"),
                superclasses=[chosen], subclasses=[], already_there="",
            )  # fmt: skip

        return brain

    items, report = evaluate("placement", brain_for, "--count", "5")

    assert items.items[-1].kind == "already there"
    assert score(report, "correct") == 0.8
    assert score(report, "too_high") == 0.25  # of the four new concepts


def test_a_judgment_is_read_from_its_record(evaluate: Evaluate) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            assert sent.tools == ["answer"]
            return Says(
                call="answer",
                arguments={"relation": "subclass", "sure": True, "confidence": 1, "reason": "So."},
            )

        return brain

    _, report = evaluate("completion", brain_for, "--count", "3")

    assert report.by_kind()["subclass"][0].means["correct"] == 1.0
    assert score(report, "correct") == pytest.approx(1 / 3)
    assert next(iter(report.rows())).tokens == 110


def test_an_alignment_is_scored_pair_by_pair(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if not sent.tool_answers:
                right = [line.split(" = ") for line in item.gold["pairs"]]
                pairs = [{"source": s, "target": t, "reason": "The same."} for s, t in right]
                pairs[0]["relation"] = "narrower"  # one that does not say "the same"
                arguments = {"source": "collection_a", "target": "collection_b", "pairs": pairs}
                return Says(call="save_alignment", arguments=arguments)
            return hand_in(summary="All of them.", alignment=id_in(sent.tool_answers[-1], "a"))

        return brain

    items, report = evaluate("matching", brain_for, "--count", "1", "--size", "12")

    pairs = len(items.items[0].gold["pairs"])
    assert score(report, "recall") == pytest.approx((pairs - 1) / pairs)
    assert score(report, "precision") == pytest.approx((pairs - 1) / pairs)


def test_an_edit_counts_once_it_is_accepted(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            named = re.findall(r"class '(\w+)'", item.goal)[0]
            done = sent.tool_answers
            if item.kind not in ("rename", "add a label"):
                return Says(call="give_up", arguments={"reason": "Not today."})
            if not done:
                about = {"ontology": "artefacts", "entity": named}
                return Says(call="get_block_about", arguments=about)
            if len(done) == 1:
                label = re.findall(r"(?:by|German label) '(\w+)'", item.goal)[0]
                turtle = done[0][done[0].index("@prefix") :]
                old = f'rdfs:label "{named}"@en'
                assert old in turtle
                new = (
                    f'rdfs:label "{label}"@en' if item.kind == "rename" else f'{old} , "{label}"@de'
                )
                arguments = {"block": id_in(done[0], "b"), "turtle": turtle.replace(old, new)}
                return Says(call="propose_replace", arguments=arguments)
            return hand_in(summary="Done.", proposals=[id_in(done[-1], "p")])

        return brain

    _, report = evaluate("editing", brain_for, "--count", "3")

    kinds = report.by_kind()
    assert kinds["rename"][0].means["exact"] == 1.0
    assert kinds["add a label"][0].means["exact"] == 1.0
    assert kinds["move"][0].means["exact"] == 0.0  # the agent gave up: a wrong answer


# ----- use cases -------------------------------------------------------------------------


def test_errors_are_found_by_one_agent_and_put_right_by_another(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        (item,) = items.items
        errors = {e["kind"]: e for e in item.gold["errors"]}

        def brain(sent: Sent) -> Says:
            if "propose_add" not in sent.tools:  # the explorer: it finds all four
                things = "; ".join(e["thing"] for e in errors.values())
                return hand_in(answer=f"Four errors.\nANSWER: {things}", terms=[])
            if not sent.tool_answers:  # the editor: it puts only the missing label back
                (line,) = errors["missing label"]["lines"]
                turtle = f"{line.removeprefix('+ ')} ."
                return Says(
                    call="propose_add", arguments={"ontology": "artefacts", "turtle": turtle}
                )
            return hand_in(summary="One done.", proposals=[id_in(sent.tool_answers[-1], "p")])

        return brain

    _, report = evaluate("quality", brain_for, "--count", "1")

    assert score(report, "recall") == 1.0
    assert score(report, "repaired") == 0.25
    assert score(report, "other_changes") == 0.0


def test_hidden_labels_are_compared_with_what_was_added(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        (item,) = items.items

        def brain(sent: Sent) -> Says:
            if not sent.tool_answers:
                right = list(item.gold["labels"].items())
                turtle = "\n".join(
                    f'<{thing}> rdfs:label "{labels[0]}"@pt .' for thing, labels in right[:4]
                )
                return Says(call="propose_add", arguments={"ontology": "pizza", "turtle": turtle})
            return hand_in(summary="Four of five.", proposals=[id_in(sent.tool_answers[-1], "p")])

        return brain

    _, report = evaluate("labels", brain_for, "--count", "1")

    assert score(report, "exact") == 0.8
    assert score(report, "likeness") == 0.8


def test_memory_holds_what_the_other_conditions_lack(evaluate: Evaluate) -> None:
    """The stand-in looks the class up and reads its notes, and answers from them alone."""

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            done = sent.tool_answers
            called = re.findall(r"(?:label|class|does) '(\w+)'", item.goal)[0]
            if not done:
                about = {"ontology": "artefacts", "entity": called}
                return Says(call="describe_entity", arguments=about)
            if item.kind == "outdated note":  # read in the ontology, not in the note
                parent = re.findall(r"subclass of: (?:C\d+ )?\"?(\w+)", done[0])[0]
                return hand_in(answer=f"ANSWER: {parent}", terms=[])
            noted = re.search(r"\bb-[0-9a-f]{10}\b", done[0])
            if noted and len(done) == 1:
                return Says(call="show_block", arguments={"block": noted[0]})
            known = "\n".join([*done, sent.text])
            pattern = r"The ([\w ]+) asked" if item.kind == "who asked" else r"from '(\w+)' to"
            about_it = [line for line in known.splitlines() if called in line]
            found = re.findall(pattern, "\n".join(about_it))
            return hand_in(answer=f"ANSWER: {found[0] if found else 'not known'}", terms=[])

        return brain

    _, report = evaluate("memory", brain_for, "--count", "3")

    assert score(report, "correct", "memory") == 1.0
    assert score(report, "correct", "summary") == 1.0
    assert score(report, "correct", "no memory") == pytest.approx(1 / 3)  # the ontology tells one
    assert score(report, "made_up", "no memory") == 0.0


# ----- the runner ------------------------------------------------------------------------


def test_a_second_start_does_only_what_is_left(
    root: Path, evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    evaluate("claims", brain_for, "--count", "2")
    capsys.readouterr()

    assert cli.main(["run", "a-set", "--model", "standin", "--yes"]) == 0

    assert "0 runs to do, 2 done" in capsys.readouterr().out


def test_a_model_that_cannot_be_reached_is_left_out_of_the_scores(
    root: Path, evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    _, before = evaluate("claims", brain_for, "--count", "2")
    # The server is gone now; a third item is tried all the same.
    lines = (root / "results" / "a-set" / "standin" / "results.jsonl").read_text().splitlines()
    (root / "results" / "a-set" / "standin" / "results.jsonl").write_text(lines[0] + "\n")

    assert cli.main(["run", "a-set", "--model", "standin", "--yes"]) == 0
    assert cli.main(["report", "a-set"]) == 0

    said = capsys.readouterr().out
    assert "Left out of the scores" in said
    assert len(before.scored) == 2


def test_nothing_of_the_users_is_in_a_project(root: Path, evaluate: Evaluate) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    evaluate("claims", brain_for, "--count", "1")

    project = root / "results" / "a-set" / "standin" / "work" / "claims-001" / "agent" / "rep1"
    manifest = (project / ".semantic-space" / "config.toml").read_text()
    assert "system_workspace = false" in manifest
    (record,) = (project / ".semantic-space" / "runs").glob("r-*.json")
    assert json.loads(record.read_text())["model"] == "stand-in"
    # The right answer is nowhere an agent could look.
    held = [f for f in project.rglob("*") if f.is_file() and "verdict" in f.read_text()]
    assert held == []
