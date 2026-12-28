"""Answer-statistic flags on a choice question, computed on read and never stored (G1).

A lecturer sees them on the question results page; the optimiser dataset reads
them too. On the pilot, "a distractor chosen more often than the key" caught
both questions students said had more than one right answer.

- ``too_easy``: 90% or more of the students answered correctly.
- ``low_discrimination``: the point-biserial correlation between answering
  correctly and the student's score on the rest of the same exam is under 0.20.
- ``distractor_above_key``: a wrong option was chosen more often than the key.
- ``dead_distractor``: a wrong option was chosen by under 5% of the students.

Flags need at least 20 answers; fewer give none.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Literal

ItemFlag = Literal["too_easy", "low_discrimination", "distractor_above_key", "dead_distractor"]

ITEM_FLAGS: tuple[ItemFlag, ...] = ("too_easy", "low_discrimination", "distractor_above_key", "dead_distractor")
MIN_ANSWERS = 20
TOO_EASY_SHARE = 0.9
LOW_DISCRIMINATION = 0.2
DEAD_DISTRACTOR_SHARE = 0.05


@dataclass(frozen=True, slots=True)
class FlagAnswer:
    """One student's latest answer: right or wrong, and the rest of the exam as a share."""

    correct: bool
    # Points earned on the other questions of the same exam over their points; None when
    # the exam has no other question the student answered.
    rest_share: float | None


@dataclass(frozen=True, slots=True)
class FlagChoice:
    is_correct: bool
    count: int


def item_flags(answers: Sequence[FlagAnswer], choices: Sequence[FlagChoice]) -> tuple[ItemFlag, ...]:
    """The flags a choice question earns from its answers, in ``ITEM_FLAGS`` order."""

    total = len(answers)
    if total < MIN_ANSWERS or not choices:
        return ()
    flags: list[ItemFlag] = []
    if sum(answer.correct for answer in answers) >= TOO_EASY_SHARE * total:
        flags.append("too_easy")
    discrimination = point_biserial(
        (answer.correct, answer.rest_share) for answer in answers if answer.rest_share is not None
    )
    if discrimination is not None and discrimination < LOW_DISCRIMINATION:
        flags.append("low_discrimination")
    keys = [choice.count for choice in choices if choice.is_correct]
    distractors = [choice.count for choice in choices if not choice.is_correct]
    if keys and any(count > max(keys) for count in distractors):
        flags.append("distractor_above_key")
    if any(count < DEAD_DISTRACTOR_SHARE * total for count in distractors):
        flags.append("dead_distractor")
    return tuple(flags)


def point_biserial(pairs: Iterable[tuple[bool, float]]) -> float | None:
    """Pearson correlation of right/wrong with a score; None without spread on either side."""

    values = [(1.0 if correct else 0.0, score) for correct, score in pairs]
    count = len(values)
    if count < 2:
        return None
    mean_x = sum(x for x, _ in values) / count
    mean_y = sum(y for _, y in values) / count
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in values)
    spread_x = sum((x - mean_x) ** 2 for x, _ in values)
    spread_y = sum((y - mean_y) ** 2 for _, y in values)
    if spread_x == 0 or spread_y == 0:
        return None
    return covariance / sqrt(spread_x * spread_y)


__all__ = [
    "DEAD_DISTRACTOR_SHARE",
    "ITEM_FLAGS",
    "LOW_DISCRIMINATION",
    "MIN_ANSWERS",
    "TOO_EASY_SHARE",
    "FlagAnswer",
    "FlagChoice",
    "ItemFlag",
    "item_flags",
    "point_biserial",
]
