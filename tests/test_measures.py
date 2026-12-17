"""The measures, held against numbers worked out by hand."""

import pytest

from semantic_agent_eval.measures import compare, interval, likeness, overlap, sign_test, spread


def test_precision_and_recall() -> None:
    found = overlap(["a", "b", "x"], ["a", "b", "c", "d"])

    assert found.precision == pytest.approx(2 / 3)
    assert found.recall == 0.5
    assert found.f1 == pytest.approx(4 / 7)


def test_nothing_answered() -> None:
    assert overlap([], ["a"]).as_scores() == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert overlap([], []).f1 == 1.0  # nothing was there to be found


def test_likeness_of_two_texts() -> None:
    assert likeness("Olive  topping", "olive topping") == 1.0
    assert likeness("olive", "xyz") == 0.0
    assert 0.5 < likeness("CoberturaDeAzeitona", "Cobertura de azeitona") < 1


def test_the_interval_of_a_mean_holds_it_and_narrows_with_more_items() -> None:
    few, many = [0.0, 1.0] * 5, [0.0, 1.0] * 50

    low, high = interval(few)
    narrow_low, narrow_high = interval(many)

    assert low < 0.5 < high
    assert narrow_high - narrow_low < high - low
    assert interval([0.3]) == (0.3, 0.3)


def test_two_systems_are_compared_item_by_item() -> None:
    found = compare([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0])

    assert (found.better, found.worse) == (2, 0)
    assert found.difference == 0.5
    assert found.chance == 0.5  # two in a row, either way


def test_the_sign_test() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 1024)


def test_the_spread_of_repeats() -> None:
    assert spread([1.0]) == 0.0
    assert spread([0.0, 1.0]) == pytest.approx(0.7071, abs=1e-4)
