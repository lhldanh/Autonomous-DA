from __future__ import annotations

from dataworker.synthesis.grounding import Known, ungrounded


def test_a_tiny_number_is_not_matched_by_an_absolute_floor() -> None:
    known = Known(((5.83e-10, 0.0),))
    assert ungrounded("the p-value was 5.83e-10", known) == []
    assert ungrounded("the p-value was 7.0e-10", known) == ["7.0e-10"]
    assert ungrounded("the p-value was 1e-12", known) == ["1e-12"]


def test_negative_and_thousands_separators() -> None:
    known = Known(((-1234567.0, 0.0), (0.25, 0.0)))
    assert ungrounded("fell by 1,234,567 or 25%", known) == []
    assert ungrounded("fell by \u22121,234,568", known) == ["\u22121,234,568"]
