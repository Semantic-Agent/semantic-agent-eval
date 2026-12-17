"""Export: does an alignment leave the tool as it is? No model is asked.

An alignment with known pairs is kept by hand, exported, and the file is read back by the code
here, which shares nothing with the tool. The file must say the same pairs, with the same
relations. Five kinds:

* ``SSSOM table``: every pair, as skos:exactMatch, broadMatch and narrowMatch;
* ``OAEI's RDF``: the same in the RDF Alignment format, with "=", "<" and ">";
* ``only the same``: with --same-only the narrower and broader pairs stay out;
* ``no licence``: an SSSOM table needs a licence; without one nothing may be written;
* ``from a thesaurus``: the first side is a SKOS thesaurus, and the table must say so
  (subject_type "skos concept", from the SSSOM standard's own list of types).
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from rdflib import Graph, Namespace

from semantic_agent_eval.items import Item
from semantic_agent_eval.ontologies.synthetic import make_synthetic
from semantic_agent_eval.ontologies.two import in_other_words, share_of_labels
from semantic_agent_eval.settings import Limits
from semantic_agent_eval.tasks.aligning import FIRST, SECOND
from semantic_agent_eval.tasks.base import Answer, Making, Scores, Task, Work

TABLE, RDF_FORM, SAME_ONLY, NO_LICENCE, THESAURUS = (
    "SSSOM table", "OAEI's RDF", "only the same", "no licence", "from a thesaurus",
)  # fmt: skip
KINDS = (TABLE, RDF_FORM, SAME_ONLY, NO_LICENCE, THESAURUS)
LICENCE = "https://creativecommons.org/licenses/by/4.0/"

# How the two forms write a relation. "narrower" means that the first thing is the narrower one.
_IN_A_TABLE = {
    "skos:exactMatch": "=", "skos:broadMatch": "narrower", "skos:narrowMatch": "broader",
}  # fmt: skip
_IN_RDF = {"=": "=", "<": "narrower", ">": "broader"}
_ALIGN = Namespace("http://knowledgeweb.semanticweb.org/heterogeneity/alignment")


class Export(Task):
    """See the top of this file."""

    name = "export"
    group = "function"
    question = "Does an exported alignment say the same pairs when it is read back?"
    done_by = "command alignment export"
    size = 12
    limits = Limits(steps=0, seconds=0)
    main = "as_wanted"
    conditions: ClassVar[dict[str, bool]] = {"tool": False}

    def make(self, making: Making) -> Iterator[Item]:
        """Choose pairs of all three relations for each item."""

        for number in range(1, making.count + 1):
            kind = KINDS[(number - 1) % len(KINDS)]
            first = make_synthetic(making.rng, size=making.size, names=making.names, name=FIRST)
            second = in_other_words(making.rng, first, SECOND, same=share_of_labels(making.names))
            partner = {a.iri: b.iri for a, b in zip(first.concepts, second.concepts, strict=True)}
            pairs = []
            for place, concept in enumerate(c for c in first.concepts if c.parent is not None):
                assert concept.parent is not None
                pairs.append(
                    (
                        f"{concept.iri} = {partner[concept.iri]}",
                        f"{concept.iri} narrower {partner[concept.parent]}",
                        f"{concept.parent} broader {partner[concept.iri]}",
                    )[place % 3]
                )
            item_id = f"{self.name}-{number:03d}"
            graph = first.thesaurus() if kind == THESAURUS else first.graph()
            wanted = [p for p in pairs if kind != SAME_ONLY or " = " in p]
            yield Item(
                item_id,
                kind,
                {
                    FIRST: making.save(graph, f"{item_id}-a"),
                    SECOND: making.save(second.graph(), f"{item_id}-b"),
                },
                f"Export an alignment of {len(pairs)} pairs: {kind}.",
                {
                    "pairs": [] if kind == NO_LICENCE else wanted,
                    "refused": kind == NO_LICENCE,
                    "type": {TABLE: "owl class", THESAURUS: "skos concept"}.get(kind, ""),
                },
                {"pairs": pairs},
            )

    def perform(self, work: Work) -> Answer:
        """Keep the alignment, export it, and read the file back."""

        work.add_ontologies()
        project, kind = work.project, work.item.kind
        written = []
        for pair in work.item.setup["pairs"]:
            one, relation, other = pair.split()
            written.append(f"{one}={other}" + ("" if relation == "=" else f":{relation}"))
        project.run("alignment", "save", FIRST, SECOND, *written)
        alignment = project.alignments()[-1]["id"]
        file = project.folder / ("out.rdf" if kind == RDF_FORM else "out.sssom.tsv")
        words = ["alignment", "export", alignment, "--to", str(file)]
        if kind in (TABLE, SAME_ONLY, THESAURUS):
            words += ["--license", LICENCE]
        if kind == SAME_ONLY:
            words.append("--same-only")
        project.run(*words, must_work=False)
        if not file.is_file():
            return Answer({"pairs": [], "refused": True, "type": ""})
        pairs, its_type = read_rdf(file) if kind == RDF_FORM else read_table(file)
        return Answer({"pairs": pairs, "refused": False, "type": its_type})

    def score(self, item: Item, given: dict[str, Any]) -> Scores:
        """Does the file say the same pairs, and name the right type of thing?"""

        pairs = sorted(given.get("pairs", [])) == sorted(item.gold["pairs"])
        pairs = pairs and given.get("refused") == item.gold["refused"]
        its_type = not item.gold["type"] or given.get("type") == item.gold["type"]
        return {
            "as_wanted": float(pairs and its_type),
            "same_pairs": float(pairs),
            "right_type": float(its_type),
        }


def read_table(file: Path) -> tuple[list[str], str]:
    """Read an SSSOM table: its pairs, with full IRIs, and the type of the first things."""

    head, rows, prefixes = {}, [], {}
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            rows.append(line)
            continue
        name, _, value = line[1:].partition(": ")
        if name.startswith("  "):
            prefixes[name.strip()] = value.strip()
        else:
            head[name.strip()] = value.strip()

    def full(short: str) -> str:
        prefix, _, rest = short.partition(":")
        return prefixes[prefix] + rest

    table = list(csv.DictReader(rows, delimiter="\t"))
    pairs = [
        f"{full(row['subject_id'])} {_IN_A_TABLE[row['predicate_id']]} {full(row['object_id'])}"
        for row in table
    ]
    types = {row.get("subject_type") or head.get("subject_type", "") for row in table}
    return pairs, ", ".join(sorted(types))


def read_rdf(file: Path) -> tuple[list[str], str]:
    """Read a file in the RDF Alignment format."""

    graph = Graph()
    graph.parse(file, format="xml")
    pairs = []
    for cell in set(graph.subjects(_ALIGN.entity1)):
        one, other = graph.value(cell, _ALIGN.entity1), graph.value(cell, _ALIGN.entity2)
        pairs.append(f"{one} {_IN_RDF[str(graph.value(cell, _ALIGN.relation))]} {other}")
    return pairs, ""
