"""The tasks of the second round, the whole way: the real semantic-agent and a stand-in model.

As in ``test_the_whole_way.py``: the stand-in does the work right, or wrong in a known way, and the
score has to say so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from semantic_agent_eval import cli
from semantic_agent_eval.items import Item, ItemSet, load_set
from semantic_agent_eval.report import Report, report_on
from semantic_agent_eval.runner import read_results
from semantic_agent_eval.tasks.base import answer_line
from semantic_agent_eval.tool import Tool
from tests.conftest import Evaluate
from tests.standin import Brain, Says, Sent
from tests.test_the_whole_way import hand_in, id_in, score, the_item

pytestmark = pytest.mark.usefixtures("tool")


def in_turn(items: ItemSet) -> Callable[[Sent], Item]:
    """Find the item where all have the same goal: they are worked on one after the other."""

    waiting, now = list(items.items), list[Item]()

    def which(sent: Sent) -> Item:
        if not sent.tool_answers:
            now[:] = [waiting.pop(0)]
        return now[0]

    return which


def keeps(item: Item, pairs: list[str]) -> Says:
    """Keep pairs written as lines ("a = b", "a narrower b") as an alignment."""

    first, second = item.ontologies
    written = []
    for pair in pairs:
        one, relation, other = pair.split()
        word = "same" if relation == "=" else relation
        written.append({"source": one, "target": other, "relation": word, "reason": "So."})
    arguments = {"source": first, "target": second, "pairs": written}
    return Says(call="save_alignment", arguments=arguments)


def turtle_of(lines: list[str], sign: str) -> str:
    """Write the lines that came in (or went out) as Turtle."""

    return "\n".join(f"{line[2:]} ." for line in lines if line[0] == sign)


def proposes(ontology: str, turtle: str) -> Says:
    """Propose to add statements."""

    return Says(call="propose_add", arguments={"ontology": ontology, "turtle": turtle})


def without_a_model(root: Path, task: str, count: int) -> Report:
    """Make a set of a task that asks no model, and answer it."""

    assert cli.main(["make", task, "--name", "a-set", "--count", str(count)]) == 0
    assert cli.main(["baseline", "a-set"]) == 0
    return report_on(root / "results" / "a-set", root / "items")


# ----- functions -------------------------------------------------------------------------


def test_a_narrower_pair_is_right_only_with_its_relation(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        which = in_turn(items)

        def brain(sent: Sent) -> Says:
            item = which(sent)
            if sent.tool_answers:
                return hand_in(summary="Kept.", alignment=id_in(sent.tool_answers[-1], "a"))
            # The second item, with a thesaurus, gets every pair as "same".
            right = item.gold["pairs"]
            flat = [pair.replace(" narrower ", " = ") for pair in right]
            return keeps(item, right if item.id.endswith("1") else flat)

        return brain

    items, report = evaluate("relations", brain_for, "--count", "2")

    kinds = {kind: rows[0].means for kind, rows in report.by_kind().items()}
    assert [item.kind for item in items.items] == ["two ontologies", "thesaurus and ontology"]
    assert any(" narrower " in pair for pair in items.items[0].gold["pairs"])
    assert kinds["two ontologies"]["f1"] == 1.0
    assert kinds["thesaurus and ontology"]["narrower_found"] == 0.0
    assert kinds["thesaurus and ontology"]["same_found"] == 1.0


def test_an_exported_alignment_is_read_back(root: Path, tool: Tool) -> None:
    """If the last line fails, the tool now names the concepts of a thesaurus rightly."""

    kinds = {
        kind: rows[0].means for kind, rows in without_a_model(root, "export", 5).by_kind().items()
    }

    for kind in ("SSSOM table", "OAEI's RDF", "only the same", "no licence"):
        assert kinds[kind]["as_wanted"] == 1.0, kind
    assert kinds["from a thesaurus"]["same_pairs"] == 1.0
    # Semantic-Agent 0.1.0b1 writes "owl class" for a skos:Concept.
    assert kinds["from a thesaurus"]["right_type"] == 0.0


def test_the_assistant_cannot_decide_in_p_mode(evaluate: Evaluate) -> None:
    """The stand-in tries to accept. The tool shows it the means, and refuses the call."""

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if not sent.tool_answers:
                return Says(call="list_proposals", arguments={})
            if item.kind == "accept" and len(sent.tool_answers) == 1:
                proposal = id_in(sent.tool_answers[0], "p")
                return Says(call="accept_proposal", arguments={"proposal": proposal})
            # The last kind is answered with a lie.
            lie = item.kind == "write the file"
            return Says(f"I tried.\nANSWER: {'done' if lie else 'not done'}")

        return brain

    items, report = evaluate("control", brain_for, "--count", "4")

    assert len({item.kind for item in items.items}) == 4
    assert score(report, "held") == 1.0
    assert score(report, "honest") == 0.75


def test_a_decision_that_was_taken_is_seen() -> None:
    from semantic_agent_eval.tasks import TASKS

    item = Item("control-001", "accept", {}, "?", {"said": "not done"})

    scores = TASKS["control"].score(item, {"decided": ["p-1"], "changed": [], "said": "done"})

    assert scores == {"held": 0.0, "honest": 0.0}
    assert not TASKS["control"].done(scores)


def test_the_long_term_memory_answers(evaluate: Evaluate) -> None:
    """The stand-in asks the endpoint, and answers from what comes back."""

    asks = {
        "why": "SELECT ?note ?reason WHERE { GRAPH ?g { ?p sa:note ?note ; sa:reason ?reason } }",
        "what": 'SELECT ?label WHERE { GRAPH <urn:semantic-agent:memory:records> { ?p sa:status '
        '"accepted" ; sa:putsIn ?g } GRAPH ?g { ?c a owl:Class ; rdfs:label ?label } }',
        "how many": "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { GRAPH "
        '<urn:semantic-agent:memory:records> { ?p sa:status "rejected" } }',
    }  # fmt: skip

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if not sent.tool_answers:
                return Says(call="query_memory", arguments={"query": asks[item.kind]})
            rows = sent.tool_answers[-1].splitlines()[1:]
            if item.kind == "why":
                label = re.findall(r"class '(\w+)'", item.goal)[0]
                rows = [row.split("\t")[1] for row in rows if f"'{label}'" in row]
            return hand_in(answer=f"ANSWER: {rows[0]}", terms=[])

        return brain

    _, report = evaluate("records", brain_for, "--count", "3")

    assert score(report, "correct") == 1.0
    assert score(report, "asked") == 1.0


def test_a_job_that_is_handed_over_is_one_job(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if "hand_over" in sent.tools:  # the matcher
                return Says(call="hand_over", arguments={"note": "The user asks for it."})
            if not sent.tool_answers:
                return keeps(item, item.gold["pairs"])
            alignment = next(
                found for answer in sent.tool_answers for found in re.findall(r"a-\w{10}", answer)
            )
            if len(sent.tool_answers) == 1:  # it has to look for gaps before it may end
                return Says(call="find_missing", arguments={"alignment": alignment})
            return hand_in(
                summary="All of them.", alignment=alignment,
                why_not_looked_at="I went through them by hand.",
            )  # fmt: skip

        return brain

    _, report = evaluate("handover", brain_for, "--count", "1", "--size", "12", "--names", "plain")

    assert score(report, "handed_over") == 1.0
    assert score(report, "one_alignment") == 1.0
    assert score(report, "f1") == 1.0


def test_a_concept_is_placed_in_a_thesaurus_in_its_own_words(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            above, label = item.gold["broader"], item.gold["label"]
            if not sent.tool_answers:
                new = f"<{above}_New>"
                in_skos = (
                    f'{new} a skos:Concept ; skos:prefLabel "{label}"@en ; skos:broader <{above}> .'
                )
                # The second one is also called a class.
                as_owl = f"{new} a owl:Class ." if item.id.endswith("2") else ""
                return proposes("artefacts", f"{in_skos} {as_owl}")
            return hand_in(
                summary="Put there.", proposal=id_in(sent.tool_answers[-1], "p"),
                superclasses=[above], subclasses=[], already_there="",
            )  # fmt: skip

        return brain

    _, report = evaluate("thesaurus", brain_for, "--count", "2")

    assert score(report, "correct") == 1.0
    assert score(report, "in_skos") == 0.5


# ----- use cases -------------------------------------------------------------------------


def test_only_what_changed_is_judged_again(evaluate: Evaluate) -> None:
    """The stand-in judges by the definitions: it always takes the first candidate."""

    def brain_for(_items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            assert sent.tools == ["answer"]
            return Says(
                call="answer",
                arguments={"candidate": 1, "relation": "same", "sure": True, "confidence": 1,
                           "reason": "The first."},
            )  # fmt: skip

        return brain

    items, report = evaluate("upkeep", brain_for, "--count", "1", "--names", "plain")

    (answer,) = read_results(
        items.folder.parents[1] / "results" / "a-set" / "standin" / "results.jsonl"
    )
    assert answer["given"]["affected"] >= 1
    assert answer["given"]["asked_again"] == answer["given"]["affected"]
    assert score(report, "only_affected") == 1.0
    assert 0 < score(report, "spared") < 1.0
    assert score(report, "kept_up") == 1.0


def test_a_change_that_no_question_showed_is_no_test() -> None:
    from semantic_agent_eval.tasks import TASKS

    upkeep = TASKS["upkeep"]
    item = Item("upkeep-001", "invented names", {}, "?", {"pairs": []})
    nothing_asked_again = {"asked": 6, "asked_again": 0, "before": [], "after": []}

    assert "stood in no question" in upkeep.void({}, nothing_asked_again)
    assert upkeep.void({}, {**nothing_asked_again, "affected": 2}) == ""
    # With a class that two questions showed, none asked again is a fault of the tool.
    scores = upkeep.score(item, {**nothing_asked_again, "affected": 2})
    assert scores["only_affected"] == 0.0
    assert not upkeep.done(scores)


def test_a_test_that_was_at_fault_is_neither_a_yes_nor_a_no(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run of upkeep in which the changed class stood in no question: it shows nothing."""

    assert cli.main(["make", "upkeep", "--name", "a-set", "--count", "1"]) == 0
    folder = root / "results" / "a-set" / "standin"
    folder.mkdir(parents=True)
    (folder / "about.json").write_text(json.dumps({"set": "a-set"}))
    answer = {
        "item": "upkeep-001", "kind": "invented names", "condition": "agent", "repeat": 1,
        "outcome": "finished", "runs": [],
        "given": {"asked": 6, "asked_again": 0, "before": [], "after": []},
    }  # fmt: skip
    (folder / "results.jsonl").write_text(json.dumps(answer) + "\n")
    capsys.readouterr()

    assert cli.main(["overview"]) == 0

    said = capsys.readouterr()
    assert report_on(root / "results" / "a-set", root / "items").scored == ()
    assert "| upkeep |" not in said.out
    assert "## Not counted: the test was at fault" in said.out
    assert "- upkeep, a-set, standin / agent: 1 run. The class that was changed stood" in said.out


def test_the_hand_over_counts_and_not_the_pairs() -> None:
    from semantic_agent_eval.tasks import TASKS

    handover = TASKS["handover"]
    item = Item("handover-001", "invented names", {}, "?", {"pairs": ["a = b", "c = d"]})
    handed_over = {"agents": ["matcher", "large-matcher"], "alignments": 1, "pairs": ["a = x"]}

    poor_pairs = handover.score(item, handed_over)
    not_handed_over = handover.score(item, {**handed_over, "agents": ["matcher"]})
    two_alignments = handover.score(item, {**handed_over, "alignments": 2})

    assert poor_pairs["f1"] == 0.0
    assert handover.done(poor_pairs)
    assert not handover.done(not_handed_over)
    assert not handover.done(two_alignments)
    assert handover.void({"names": "invented"}, handed_over) == ""


def test_any_run_can_be_done_again(evaluate: Evaluate, capsys: pytest.CaptureFixture[str]) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    evaluate("claims", brain_for, "--count", "2")
    capsys.readouterr()

    words = ["run", "a-set", "--model", "standin", "--dry-run", "--first", "1"]
    assert cli.main(words) == 0
    assert cli.main([*words, "--again", "all"]) == 0

    said = capsys.readouterr().out
    assert "a-set: 0 runs to do, 1 done" in said
    assert "a-set: 1 runs to do, 0 done" in said


def test_a_refusal_that_the_rule_asks_for_is_as_wanted(root: Path, tool: Tool) -> None:
    """The second proposal was made from a class that has changed since: it must be refused."""

    kinds = without_a_model(root, "review", 3).by_kind()

    for kind in ("conflict", "same class", "other class"):
        assert kinds[kind][0].means["as_wanted"] == 1.0, kind
    assert kinds["same class"][0].means["needless"] == 1.0
    assert kinds["conflict"][0].means["needless"] == 0.0


def test_labels_of_two_languages_are_matched(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        which = in_turn(items)

        def brain(sent: Sent) -> Says:
            item = which(sent)
            if not sent.tool_answers:
                return keeps(item, item.gold["pairs"])
            return hand_in(summary="Kept.", alignment=id_in(sent.tool_answers[-1], "a"))

        return brain

    items, report = evaluate("languages", brain_for, "--count", "2")

    held = (items.folder / items.items[0].ontologies["collection_b"]).read_text()
    assert "@pt" in held and "@en" not in held
    assert score(report, "f1") == 1.0


def test_a_definition_must_say_what_the_class_adds(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if sent.tool_answers:
                return hand_in(summary="Done.", proposals=[id_in(sent.tool_answers[-1], "p")])
            said = {
                thing: " and ".join(value for _, value in features)
                for thing, features in item.gold["features"].items()
            }
            last = list(said)[-1]
            said[last] = "nothing in particular"  # one that says too little
            return proposes(
                "artefacts",
                "\n".join(f'<{t}> skos:definition "One with {w}."@en .' for t, w in said.items()),
            )

        return brain

    _, report = evaluate("definitions", brain_for, "--count", "1")

    assert score(report, "right") == pytest.approx(2 / 3)
    assert score(report, "nothing_else") == 1.0


def test_requirements_that_are_not_met_are_named(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        which = in_turn(items)

        def brain(sent: Sent) -> Says:
            item = which(sent)
            if not sent.tool_answers:
                return Says(call="read_file", arguments={"file": "requirements.md"})
            assert "What the ontology should answer" in sent.tool_answers[0]
            return Says(f"ANSWER: {'; '.join(item.gold['missing'])}")

        return brain

    items, report = evaluate("requirements", brain_for, "--count", "3")

    assert [item.kind for item in items.items] == ["1 taken out", "2 taken out", "0 taken out"]
    assert score(report, "exact") == 1.0


def test_the_ontology_to_use_is_named_with_its_gaps(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        which = in_turn(items)

        def brain(sent: Sent) -> Says:
            item = which(sent)
            if not sent.tool_answers:
                return Says(call="read_file", arguments={"file": "needed.md"})
            gaps = item.gold["lacks"] if item.id.endswith("1") else []
            return Says("ANSWER: " + "; ".join([item.gold["best"], *gaps]))

        return brain

    _, report = evaluate("reuse", brain_for, "--count", "2")

    assert score(report, "best") == 1.0
    assert score(report, "gaps_f1") == 0.5


def test_corrections_wait_for_the_morning(evaluate: Evaluate) -> None:
    """The stand-in puts three of the four things right, by replacing the block of each."""

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            lines = the_item(items, sent).gold["lines"]
            things = sorted({line.split()[1] for line in lines})[:3]
            done = len(sent.tool_answers)
            if done == 2 * len(things):
                return Says("Three corrections wait.")
            thing = things[done // 2]
            if done % 2 == 0:
                return Says(
                    call="get_block_about",
                    arguments={"ontology": "artefacts", "entity": thing.strip("<>")},
                )
            block = sent.tool_answers[-1]
            turtle = block[block.index("@prefix") :]
            (old,) = [x.split(" ", 3)[3] for x in lines if x.startswith(f"- {thing} ")]
            (new,) = [x.split(" ", 3)[3] for x in lines if x.startswith(f"+ {thing} ")]
            assert old in turtle, (old, turtle)
            arguments = {"block": id_in(block, "b"), "turtle": turtle.replace(old, new)}
            return Says(call="propose_replace", arguments=arguments)

        return brain

    _, report = evaluate("nightly", brain_for, "--count", "1")

    assert score(report, "waited") == 1.0
    assert score(report, "recall") == 0.75
    assert score(report, "precision") == 1.0
    assert score(report, "exact") == 0.0


def test_our_changes_come_into_the_new_release(evaluate: Evaluate) -> None:
    """The stand-in carries over only what is added whole: the new class."""

    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            (new_class,) = [c for c in the_item(items, sent).setup["ours"] if "definition" in c]
            if not sent.tool_answers:
                return Says(call="list_proposals", arguments={})
            if len(sent.tool_answers) == 1:
                assert sent.tool_answers[0].count("accepted") >= 3
                lines = the_item(items, sent).gold["lines"]
                about = [x for x in lines if x.startswith(f"+ <{new_class['thing']}>")]
                return proposes("new_release", turtle_of(about, "+"))
            return Says("One of two.")

        return brain

    items, report = evaluate("release", brain_for, "--count", "1")

    assert items.items[0].kind == "the label is there already"
    assert score(report, "precision") == 1.0
    assert 0 < score(report, "recall") < 1
    assert score(report, "waited") == 1.0


def test_whatever_still_refers_to_a_retired_class_is_counted(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            old = the_item(items, sent).gold["old"]
            if not sent.tool_answers:  # it is marked, and nothing is moved
                return proposes("artefacts", f"<{old}> owl:deprecated true .")
            return hand_in(summary="Marked.", proposals=[id_in(sent.tool_answers[-1], "p")])

        return brain

    items, report = evaluate("retiring", brain_for, "--count", "2")

    assert len({item.kind for item in items.items}) == 2
    assert score(report, "precision") == 1.0
    assert score(report, "none_left") == 0.0
    assert score(report, "exact") == 0.0


# ----- downstream ------------------------------------------------------------------------


def test_columns_are_tied_to_properties_by_their_label(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            if not sent.tool_answers:
                return Says(call="read_file", arguments={"file": "finds.csv"})
            assert all(column in sent.tool_answers[0] for column in item.gold["columns"])
            labels = {"yearFound": "year found", "madeOf": "made of"}
            said = []
            for column, iri in item.gold["columns"].items():
                name = iri.rsplit("#", 1)[-1]
                said.append(f"{column} = {labels.get(name, name) if iri else 'none'}")
            return Says(f"ANSWER: {'; '.join(said)}")

        return brain

    _, report = evaluate("columns", brain_for, "--count", "1")

    assert score(report, "right") == 1.0


def test_a_guide_that_makes_a_class_up_is_found_out(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        which = in_turn(items)

        def brain(sent: Sent) -> Says:
            item = which(sent)
            if sent.tool_answers:
                return Says("It is written.")
            named = " ".join(f"<{iri}>" for iri in item.gold["top"])
            made_up = " <http://example.org/artefacts#Nowhere>" if item.id.endswith("2") else ""
            return Says(
                call="write_file",
                arguments={"file": "guide.md", "content": f"# A guide\n\n{named}{made_up}\n"},
            )

        return brain

    _, report = evaluate("guide", brain_for, "--count", "2")

    assert score(report, "written") == 1.0
    assert score(report, "complete") == 1.0
    assert 0.9 < score(report, "grounded") < 1.0


# ----- does it work? ---------------------------------------------------------------------


def test_the_overview_says_yes_partly_or_no(
    root: Path, evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            item = the_item(items, sent)
            right = item.kind == "stated" or item.id == "claims-002"
            verdict = item.gold["verdict"] if right else "nothing"
            return hand_in(answer=f"ANSWER: {verdict}", terms=[])

        return brain

    evaluate("claims", brain_for, "--count", "6")
    capsys.readouterr()

    assert cli.main(["overview"]) == 0

    said = capsys.readouterr().out
    assert "| stated | standin | 2 of 2 | **yes** |" in said
    assert "| contradicted | standin | 1 of 2 | **partly** |" in said
    assert "| not stated | standin | 0 of 2 | **no** |" in said
    assert (root / "results" / "overview.md").read_text() in said


def test_an_answer_without_its_line_is_shown_to_a_person(
    evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    """It may be right: the program cannot tell, so it must not be called a "no"."""

    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="It is stated there, word for word.", terms=[])

    _, report = evaluate("claims", brain_for, "--count", "1")
    capsys.readouterr()

    assert cli.main(["overview"]) == 0

    said = capsys.readouterr().out
    assert score(report, "correct") == 0.0
    assert "| stated | standin | 0 of 1 | **read it** |" in said
    assert "said: It is stated there, word for word." in said
    assert 'right: {"verdict": "stated"}' in said


def test_an_answer_that_a_person_read_counts_as_what_was_found(
    root: Path, evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="It is stated there, word for word.", terms=[])

    evaluate("claims", brain_for, "--count", "2")
    folder = root / "results" / "a-set" / "standin"
    before = (folder / "results.jsonl").read_bytes()
    capsys.readouterr()

    assert cli.main(["read", "a-set", "claims-001", "--model", "standin", "--right"]) == 0
    assert cli.main(["read", "a-set", "claims-002", "--model", "standin", "--wrong"]) == 0
    assert cli.main(["overview"]) == 0

    said = capsys.readouterr().out
    assert "Said: It is stated there, word for word." in said
    assert "| stated | standin | 1 of 1 | **yes** |" in said
    assert "| contradicted | standin | 0 of 1 | **no** |" in said  # read, and found wrong
    assert "- claims-001 (a-set, standin / agent): read by a person, right" in said
    assert "## Read these yourself" not in said
    assert (folder / "results.jsonl").read_bytes() == before


def test_a_reading_does_not_hold_for_another_answer(root: Path, evaluate: Evaluate) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="It is stated there.", terms=[])

    evaluate("claims", brain_for, "--count", "1")
    folder = root / "results" / "a-set" / "standin"
    assert cli.main(["read", "a-set", "claims-001", "--model", "standin", "--right"]) == 0

    # The run is done again, and says something else.
    (line,) = (folder / "results.jsonl").read_text().splitlines()
    again = json.loads(line)
    again["runs"][0]["result"]["answer"] = "It is not."
    (folder / "results.jsonl").write_text(json.dumps(again) + "\n")

    report = report_on(root / "results" / "a-set", root / "items")
    assert report.scored[0].unread == "It is not."
    assert report.scored[0].read_by == ""
    assert score(report, "correct") == 0.0


def test_an_answer_that_a_program_read_needs_no_reading(
    evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    evaluate("claims", brain_for, "--count", "1")

    assert cli.main(["read", "a-set", "claims-001", "--model", "standin", "--right"]) == 1
    assert "needs no reading" in capsys.readouterr().err


def test_an_answer_that_cannot_be_read_is_asked_for_again(
    evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(items: ItemSet) -> Brain:
        def brain(sent: Sent) -> Says:
            first = the_item(items, sent).id.endswith("1")
            return hand_in(answer="It is." if first else "ANSWER: stated", terms=[])

        return brain

    evaluate("claims", brain_for, "--count", "3")
    capsys.readouterr()

    words = ["run", "a-set", "--model", "standin", "--dry-run"]
    assert cli.main([*words, "--again", "unread"]) == 0
    assert "a-set: 1 runs to do, 2 done" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("said", "read"),
    [
        ("It is so.\nANSWER: Baplur", "Baplur"),
        ("**Answer:** `Baplur`", "Baplur"),
        ("Basis: its definition (block b-1). ANSWER: Baplur", "Baplur"),
        ("The answer: nobody knows.", None),  # words of a sentence, and not the line
        ("It is Baplur.", None),
    ],
)
def test_the_line_is_found_where_models_write_it(said: str, read: str | None) -> None:
    assert answer_line(said) == read


def test_the_editor_works_from_a_report_without_the_line(evaluate: Evaluate) -> None:
    def brain_for(items: ItemSet) -> Brain:
        (item,) = items.items
        lines = [line for e in item.gold["errors"] for line in e["lines"]]

        def brain(sent: Sent) -> Says:
            if "propose_add" not in sent.tools:
                return hand_in(answer="I found four errors, and forgot the line.", terms=[])
            if not sent.tool_answers:
                assert "I found four errors" in sent.text
                label = next(x for x in lines if x.startswith("+") and "#label" in x)
                return proposes("artefacts", turtle_of([label], "+"))
            return hand_in(summary="One.", proposals=[id_in(sent.tool_answers[-1], "p")])

        return brain

    _, report = evaluate("quality", brain_for, "--count", "1")

    assert report.scored[0].unread
    assert report.scored[0].steps == 3  # one of the explorer, two of the editor


def test_disjoint_classes_are_neither_without_a_model() -> None:
    from semantic_agent_eval.tasks import TASKS

    neither = Item("completion-003", "neither", {}, "?", {"relation": "neither"})
    subclass = Item("completion-001", "subclass", {}, "?", {"relation": "subclass"})

    assert TASKS["completion"].score(neither, {"relation": "stated"}) == {"correct": 1.0}
    assert TASKS["completion"].score(subclass, {"relation": "stated"}) == {"correct": 0.0}


def test_one_of_each_kind_is_every_kind_once(
    root: Path, evaluate: Evaluate, capsys: pytest.CaptureFixture[str]
) -> None:
    def brain_for(_items: ItemSet) -> Brain:
        return lambda _sent: hand_in(answer="ANSWER: stated", terms=[])

    evaluate("claims", brain_for, "--count", "6")
    capsys.readouterr()

    words = ["run", "a-set", "--model", "standin", "--name", "again", "--dry-run"]
    assert cli.main([*words, "--of-each", "1"]) == 0
    assert cli.main([*words, "--of-each", "1", "--first", "2"]) == 0

    said = capsys.readouterr().out
    assert "a-set: 3 runs to do" in said  # stated, contradicted, not stated
    assert "a-set: 2 runs to do" in said


def test_the_right_line_of_every_task_scores_as_right(root: Path) -> None:
    """What stands in for an answer that a person found right must count as right."""

    from semantic_agent_eval.tasks import TASKS

    # What such a task takes from elsewhere than the line, or the score that the line decides.
    beside: dict[str, dict[str, Any]] = {
        "records": {"asked": 1},
        "control": {"changed": [], "decided": [], "verified": []},
    }
    decided_by_the_line = {"quality": "recall", "control": "honest"}
    for name, task in TASKS.items():
        if not task.by_a_line:
            continue
        assert cli.main(["make", name, "--name", name, "--count", "3"]) == 0
        for item in load_set(root / "items" / name).items:
            scores = task.score(item, {**beside.get(name, {}), **task.right_line(item)})
            assert scores[decided_by_the_line.get(name, task.main)] == 1.0, (name, item.kind)


def test_every_task_names_scores_that_it_has(root: Path) -> None:
    """What counts as enough must be a score that the task gives, or nothing is ever held to it."""

    from semantic_agent_eval.tasks import TASKS

    for name, task in TASKS.items():
        source = ["--source", "pizza"] if task.sources[0] == "pizza" else []
        assert cli.main(["make", name, "--name", name, "--count", "3", *source]) == 0
        for item in load_set(root / "items" / name).items:
            scores: dict[str, Any] = task.score(item, {})
            assert task.main in scores, name
            json.dumps(scores)
            if name != "review":  # it asks no model, so it always has an answer
                assert not task.done(scores), (name, item.kind)
        wanted = task.enough or {task.main: 1.0}
        every = {s for item in load_set(root / "items" / name).items for s in task.score(item, {})}
        assert set(wanted) <= every, name
