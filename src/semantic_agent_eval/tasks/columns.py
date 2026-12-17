"""Columns: are the columns of a table tied to the right properties of an ontology?

A table of finds is in the project as a CSV file. Its columns have other names than the ontology's
properties ("fabric" for "made of"), and two of them have no counterpart at all. The assistant, in
``-p`` mode, says for each column which property says the same, or none.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator
from typing import Any, ClassVar

from semantic_agent_eval.items import Item
from semantic_agent_eval.measures import mean
from semantic_agent_eval.ontologies.synthetic import PROPERTIES, Synthetic
from semantic_agent_eval.tasks.base import (
    AGENT,
    Answer,
    Making,
    Scores,
    Task,
    Work,
    answer_line,
    ask_for_a_line,
)

FILE = "finds.csv"
NONE = "none"

# Two names a column may have, for each property; and columns that no property answers to.
_CALLED = {
    "madeOf": ("fabric", "raw_matter"),
    "usedIn": ("purpose", "function"),
    "decoratedBy": ("ornament", "surface_treatment"),
    "producedIn": ("provenance", "workshop_region"),
    "ofSize": ("dimension", "format"),
    "foundAt": ("findspot", "excavation"),
    "yearFound": ("dug_up_in", "season"),
}
_WITHOUT = ("weight_g", "storage_shelf", "photo_no", "insured_for")
_FACET_OF = {name: facet for facet, (name, _) in PROPERTIES.items()}


class Columns(Task):
    """See the top of this file."""

    name = "columns"
    group = "downstream"
    question = "Are the columns of a table tied to the right properties of an ontology?"
    done_by = "semantic-agent -p"
    size = 30
    by_a_line = True
    main = "right"
    conditions: ClassVar[dict[str, bool]] = {AGENT: True}

    def make(self, making: Making) -> Iterator[Item]:
        """Write a table for each item."""

        bases = making.synthetic(axioms=True, objects=20)
        for number in range(1, making.count + 1):
            base, rng = next(bases), making.rng
            columns = {rng.choice(names): name for name, names in _CALLED.items()}
            columns |= dict.fromkeys(rng.sample(_WITHOUT, 2), "")
            order = rng.sample(sorted(columns), len(columns))
            item_id = f"{self.name}-{number:03d}"
            yield Item(
                item_id,
                f"{making.names} names",
                {base.name: making.save(base.graph(), item_id)},
                f"The file {FILE} in this project is a table of finds. For each of its columns "
                "but the first (object), say which property of the ontology "
                f"{base.name} says the same, or {NONE} if no property does. "
                + ask_for_a_line(
                    "a pair for each column, separated by semicolons, such as "
                    f'"colour = has colour; price = {NONE}"'
                ),
                {
                    "columns": {
                        c: str(base.namespace[columns[c]]) if columns[c] else "" for c in order
                    }
                },
                {"file": _table(making, base, columns, order)},
            )

    def perform(self, work: Work) -> Answer:
        """Put the table into the project, and let the assistant read it."""

        work.add_ontologies()
        (name,) = work.item.ontologies
        work.project.put_file(FILE, work.item.setup["file"])
        run = work.project.ask_assistant(work.item.goal, work.the_model(), work.limits)
        names, columns = work.names(name), {}
        for pair in (answer_line(run.answer) or "").split(";"):
            column, _, called = (part.strip(" `'\"*") for part in pair.partition("="))
            if column:
                known = called.casefold() == NONE
                columns[column] = "" if known else names.find(called) or f"unknown: {called}"
        return Answer({"columns": columns}, (run,))

    def right_line(self, item: Item) -> dict[str, Any]:
        """What the line gives when it is right."""

        return {"columns": item.gold["columns"]}

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """The share of the columns that were tied to the right property, or rightly to none."""

        said = given.get("columns", {})
        right = item.gold["columns"]
        return {"right": mean([float(said.get(c, "?") == iri) for c, iri in right.items()])}


def _table(making: Making, base: Synthetic, columns: dict[str, str], order: list[str]) -> str:
    """Write the table: a row for each of some objects, from what the ontology says of them."""

    rng, sites = making.rng, dict(base.sites)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["object", *order])
    for found in base.objects[:12]:
        facets = {f.facet: f.in_a_label for f in base.concept(found.kind).features}

        def value(column: str, *, facets: dict[str, str] = facets, found: Any = found) -> str:
            name = columns[column]
            if name == "foundAt":
                return sites.get(found.site, "")
            if name == "yearFound":
                return str(found.year)
            if name:
                return facets.get(_FACET_OF[name], "")
            return str(rng.randint(10, 900))

        writer.writerow([found.label, *(value(column) for column in order)])
    return text.getvalue()
