"""What the tasks share in which two ontologies are matched."""

from __future__ import annotations

from typing import Any

FIRST, SECOND = "collection_a", "collection_b"


def written(alignments: list[dict[str, Any]]) -> list[str]:
    """Write the pairs of the last alignment as lines. Only "same" is written with "="."""

    if not alignments:
        return []
    return [
        f"{p['source']} {'=' if p['relation'] == 'same' else p['relation']} {p['target']}"
        for p in alignments[-1]["pairs"]
    ]
