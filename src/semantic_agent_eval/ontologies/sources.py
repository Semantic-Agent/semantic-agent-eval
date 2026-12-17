"""Where the ontology of a set of items comes from: a synthetic one, Pizza, or CIDOC-CRM."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

from rdflib import Graph

from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.ontologies.graphs import read_graph

Source = Literal["synthetic", "pizza", "crm"]
SOURCES: tuple[Source, ...] = get_args(Source)


def real_ontology(source: Source, root: Path, crm: Path | None) -> Graph:
    """Read one of the two real ontologies.

    ``root`` is the folder of this repository, whose ``data/`` holds Pizza. ``crm`` is where the
    settings say that CIDOC-CRM is.
    """

    if source == "pizza":
        return read_graph(root / "data" / "pizza.owl")
    if crm is None:
        raise EvalError(
            "It is not known where CIDOC-CRM is. Write its path into config/eval.local.toml: "
            '[ontologies] crm = "/full/path/to/CIDOC_CRM_v7.1.3.owl"'
        )
    if not crm.is_file():
        raise EvalError(f"There is no CIDOC-CRM at {crm}. See [ontologies] crm in the settings.")
    return read_graph(crm)
