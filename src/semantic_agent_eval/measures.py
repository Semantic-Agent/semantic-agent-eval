"""The measures: all of them small, and written out, so that each can be checked by hand."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class Overlap:
    """How a set of answers agrees with the right ones."""

    precision: float  # of what was answered, the share that is right
    recall: float  # of what is right, the share that was answered
    f1: float

    def as_scores(self) -> dict[str, float]:
        """Return the three as scores."""

        return {"precision": self.precision, "recall": self.recall, "f1": self.f1}


def overlap(answered: Collection[str], right: Collection[str]) -> Overlap:
    """Compare a set of answers with the right ones.

    Nothing answered where nothing is right is perfect. Nothing answered where something is
    right has a precision of 0, as in the OAEI.
    """

    given, gold = set(answered), set(right)
    if not given and not gold:
        return Overlap(1.0, 1.0, 1.0)
    both = len(given & gold)
    precision = both / len(given) if given else 0.0
    recall = both / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if both else 0.0
    return Overlap(precision, recall, f1)


def likeness(one: str, other: str) -> float:
    """Say how alike two texts are written, from 0 to 1: the F1 of their letters in threes."""

    def threes(text: str) -> Counter[str]:
        padded = f"  {' '.join(text.casefold().split())} "
        return Counter(padded[i : i + 3] for i in range(len(padded) - 2))

    a, b = threes(one), threes(other)
    both = sum((a & b).values())
    return 2 * both / (sum(a.values()) + sum(b.values())) if both else 0.0


def mean(values: Sequence[float]) -> float:
    """Return the mean; 0 for nothing."""

    return sum(values) / len(values) if values else 0.0


def spread(values: Sequence[float]) -> float:
    """Return the standard deviation of a sample; 0 for fewer than two values."""

    if len(values) < 2:
        return 0.0
    middle = mean(values)
    return float((sum((v - middle) ** 2 for v in values) / (len(values) - 1)) ** 0.5)


def interval(values: Sequence[float], *, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Return the 95% interval of a mean, by drawing the items again with replacement.

    It says how much the mean would move with other items of the same kind. It is wide for few
    items, and that is what it is for.
    """

    if len(values) < 2:
        return (mean(values), mean(values))
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return (means[int(0.025 * draws)], means[int(0.975 * draws) - 1])


@dataclass(frozen=True)
class Comparison:
    """Two conditions on the same items."""

    items: int
    difference: float  # the mean of the first minus the mean of the second
    low: float  # the 95% interval of the difference
    high: float
    better: int  # on how many items the first is better, and on how many the second
    worse: int
    chance: float  # the sign test: how likely so uneven a split is if neither were better


def compare(first: Sequence[float], second: Sequence[float]) -> Comparison:
    """Compare two conditions item by item. Both lists are in the order of the items."""

    differences = [a - b for a, b in zip(first, second, strict=True)]
    low, high = interval(differences)
    better = sum(1 for d in differences if d > 1e-9)
    worse = sum(1 for d in differences if d < -1e-9)
    return Comparison(
        len(differences), mean(differences), low, high, better, worse, sign_test(better, worse)
    )


def sign_test(better: int, worse: int) -> float:
    """Return how likely a split at least this uneven is, if each side were as likely."""

    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)
