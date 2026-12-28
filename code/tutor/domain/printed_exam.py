"""A paper's answers with the questions as its own exam version printed them (`grading.printed_exam`, V260).

The knowledge graph keeps one set of questions for all versions of a test. A student, their lecturer and the tutor read
the paper the student held: its question numbers, its texts, its choices in printed order with the printed key, and the
letters marked on it. Points, topics and question ids stay those of the graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from uuid import UUID

from domain.tutor.entities import Choice, GradedAnswer, StudentClassProgress


@dataclass(frozen=True, slots=True)
class PrintedQuestion:
    number: int
    # None when the text the version printed is no longer known.
    content: str | None
    choices: tuple[tuple[str, str], ...]
    # Printed letters.
    key: frozenset[str]
    marked: frozenset[str]
    # A number variant: another text than the graph's question, with barem lines of its own.
    variant: bool
    rubric: tuple[str, ...]


# The questions a paper printed, by their id in the graph.
PrintedPaper = Mapping[str, PrintedQuestion]


def _as_printed(answer: GradedAnswer, printed: PrintedQuestion | None) -> GradedAnswer:
    if printed is None:
        return answer
    choices = tuple(
        Choice(position=place, label=label, content=content, is_correct=label in printed.key)
        for place, (label, content) in enumerate(printed.choices)
    )
    question = replace(answer.question, position=printed.number - 1, content=printed.content or "", choices=choices)
    answer = replace(
        answer,
        question=question,
        selected_choices=tuple(choice.position for choice in choices if choice.label in printed.marked),
    )
    if printed.content is not None and not printed.variant:
        return answer
    # The graph's explanation, barem lines and criterion results speak of a question this paper did not print.
    return replace(
        answer,
        question=replace(
            question,
            explanation="\n".join(printed.rubric) or None,
            rubric=tuple(replace(entry, criteria=()) for entry in question.rubric),
        ),
        criteria=(),
    )


def as_printed(progress: StudentClassProgress, papers: Mapping[UUID, PrintedPaper]) -> StudentClassProgress:
    """`progress` with every attempt in `papers` read as its paper printed it; other attempts stay as they are."""

    if not papers:
        return progress
    return replace(
        progress,
        attempts=tuple(
            replace(
                attempt,
                answers=tuple(
                    _as_printed(answer, papers[attempt.id].get(answer.question.id)) for answer in attempt.answers
                ),
            )
            if attempt.id in papers
            else attempt
            for attempt in progress.attempts
        ),
    )


__all__ = ["PrintedPaper", "PrintedQuestion", "as_printed"]
