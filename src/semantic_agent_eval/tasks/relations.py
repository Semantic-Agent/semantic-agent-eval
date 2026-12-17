"""Relations: are narrower and broader pairs found, where there is no class that means the same?

Two ontologies are made from one world, as in ``matching``, but the second is much coarser: it
lacks many of the finer classes. For every class of the first there is exactly one right pair:
with the class of the second that means the same; or, if there is none, with the nearest one that
is broader. That is the nearest class above it in the common world that the second still has.

In every second item the first one is a SKOS thesaurus, and the second an ontology in OWL: a
common case, a thesaurus put under a formal ontology. There is no baseline: no command without a
model finds narrower pairs.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import overlap
from semantic_agent_eval.ontologies.synthetic import Synthetic, make_synthetic
from semantic_agent_eval.ontologies.two import in_other_words, share_of_labels, without_some
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import FIRST, SECOND, written
from semantic_agent_eval.tasks.base import AGENT, Answer, Making, Scores, Task, Work

KINDS = ("two ontologies", "thesaurus and ontology")


class Relations(Task):
    """See the top of this file."""

    name = "relations"
    group = "function"
    question = "Are narrower pairs found where no class means the same?"
    done_by = "agent matcher"
    size = 24
    limits = Limits(steps=100, seconds=3600)
    main = "f1"
    enough: ClassVar[dict[str, float]] = {"f1": 0.8}
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Make a fine and a coarse ontology for each item."""

        for number in range(1, making.count + 1):
            first = make_synthetic(making.rng, size=making.size, names=making.names, name=FIRST)
            second = in_other_words(
                making.rng,
                without_some(making.rng, first, 0.4),
                SECOND,
                same=share_of_labels(making.names),
            )
            kind = KINDS[(number - 1) % len(KINDS)]
            item_id = f"{self.name}-{number:03d}"
            written_first = first.graph() if kind == KINDS[0] else first.thesaurus()
            yield Item(
                item_id,
                kind,
                {
                    FIRST: making.save(written_first, f"{item_id}-a"),
                    SECOND: making.save(second.graph(), f"{item_id}-b"),
                },
                f"Match {FIRST} with {SECOND}. Give every class or concept of {FIRST} exactly one "
                f"pair, with the one of {FIRST} first. If {SECOND} has one that means the same, "
                f"keep that pair (relation same). If not, keep the pair with the nearest class of "
                f"{SECOND} that is broader, that is, the most specific one that still holds "
                "everything the first one does (relation narrower).",
                {"pairs": _right_pairs(first, second)},
            )

    def perform(self, work: Work) -> Answer:
        """Let the matcher match."""

        work.add_ontologies()
        run = work.project.run_agent("matcher", work.item.goal, work.the_model(), work.limits)
        return Answer({"pairs": written(work.project.alignments(run.caller))}, (run,))

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """F1 over all pairs with their relation; and the share of each relation that was found."""

        pairs, right = given.get("pairs", []), item.gold["pairs"]
        same = [pair for pair in right if " = " in pair]
        narrower = [pair for pair in right if " narrower " in pair]
        return {
            **overlap(pairs, right).as_scores(),
            "same_found": overlap(pairs, same).recall,
            "narrower_found": overlap(pairs, narrower).recall,
        }


def _right_pairs(first: Synthetic, second: Synthetic) -> list[str]:
    partner = {frozenset(c.features): c.iri for c in second.concepts}
    pairs = []
    for concept in first.concepts:
        relation, above = "=", concept
        while frozenset(above.features) not in partner:
            assert above.parent is not None  # both ontologies have the class at the top
            relation, above = "narrower", first.concept(above.parent)
        pairs.append(f"{concept.iri} {relation} {partner[frozenset(above.features)]}")
    return pairs
