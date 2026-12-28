"""A student's colour per topic and Bloom level from effective graded evidence."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
from uuid import UUID

from domain.tutor.bloom import BloomLevel
from domain.tutor.entities import ClassGraph, GradedAnswer, TopicScore


class Colour(StrEnum):
    BLUE = "blue"
    RED = "red"
    GREY = "grey"


@dataclass(frozen=True, slots=True)
class Evidence:
    """One graded question-topic pair: the topic's score from 0 to 10 at the question's Bloom level."""

    topic_id: UUID
    bloom_level: BloomLevel
    score: float
    question_id: str


@dataclass(frozen=True, slots=True)
class Rules:
    """Thresholds are on a 0 to 1 scale; an override replaces the class threshold for one topic and level."""

    thresholds: Mapping[BloomLevel, float]
    overrides: Mapping[tuple[UUID, BloomLevel], float]
    score_equality_rule: Literal["strict", "inclusive"]
    majority_tie_rule: Literal["blue", "red"]

    @classmethod
    def of(cls, graph: ClassGraph) -> "Rules":
        return cls(
            graph.thresholds,
            graph.threshold_overrides,
            graph.score_equality_rule,
            graph.majority_tie_rule,
        )

    def threshold(self, topic_id: UUID, level: BloomLevel) -> float:
        return self.overrides.get((topic_id, level), self.thresholds[level])

    def passes(self, score: float, threshold: float) -> bool:
        normalized = score / 10
        return (
            normalized >= threshold
            if self.score_equality_rule == "inclusive"
            else normalized > threshold
        )


@dataclass(frozen=True, slots=True)
class Cell:
    """One topic at one Bloom level: how many evidence units pass the topic's own threshold."""

    passed: int
    total: int
    threshold: float
    colour: Colour


@dataclass(frozen=True, slots=True)
class TopicColours:
    levels: dict[BloomLevel, Cell]
    # The colour of the highest Bloom level with evidence, grey when there is none.
    colour: Colour


def effective_evidence(answers: Iterable[GradedAnswer]) -> list[Evidence]:
    """The latest graded answer per question, one unit per topic it scores."""

    return [
        Evidence(topic.topic_id, answer.question.bloom_level, topic.score, answer.question.id)
        for answer in answers
        if answer.is_latest
        for topic in answer.topics
    ]


def latest_evidence(
    question_id: str,
    bloom_level: BloomLevel,
    topics: Iterable[tuple[UUID, float]],
) -> list[Evidence]:
    """One unit per topic a latest graded answer scores; the caller has already applied the latest-answer rule."""

    return [Evidence(topic_id, bloom_level, score, question_id) for topic_id, score in topics]


def subtree(parents: Mapping[UUID, UUID | None], topic_id: UUID) -> frozenset[UUID]:
    """A topic and every topic below it."""

    children: dict[UUID, list[UUID]] = defaultdict(list)
    for child, parent in parents.items():
        if parent is not None:
            children[parent].append(child)
    found: set[UUID] = set()
    pending = [topic_id]
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(children[current])
    return frozenset(found)


def answer_passes(
    rules: Rules,
    judge: UUID,
    topics: Set[UUID],
    level: BloomLevel,
    scores: Iterable[TopicScore],
) -> bool:
    """An answer passes a topic when every score it gave a topic of that subtree reaches the
    judging topic's own threshold at the question's Bloom level, as `colour_tree` judges evidence."""

    threshold = rules.threshold(judge, level)
    return all(rules.passes(score.score, threshold) for score in scores if score.topic_id in topics)


def colour_tree(
    parents: Mapping[UUID, UUID | None],
    rules: Rules,
    evidence: Iterable[Evidence],
) -> dict[UUID, TopicColours]:
    """Colour every topic; a topic judges all evidence in its subtree against its own threshold."""

    scores: dict[tuple[UUID, BloomLevel], list[float]] = defaultdict(list)
    for unit in evidence:
        topic_id: UUID | None = unit.topic_id if unit.topic_id in parents else None
        while topic_id is not None:
            scores[topic_id, unit.bloom_level].append(unit.score)
            topic_id = parents[topic_id]
    result: dict[UUID, TopicColours] = {}
    for topic_id in parents:
        levels = {
            level: _cell(rules, topic_id, level, scores.get((topic_id, level), []))
            for level in BloomLevel
        }
        assessed = [cell.colour for cell in levels.values() if cell.total > 0]
        result[topic_id] = TopicColours(levels, assessed[-1] if assessed else Colour.GREY)
    return result


def _cell(rules: Rules, topic_id: UUID, level: BloomLevel, scores: list[float]) -> Cell:
    threshold = rules.threshold(topic_id, level)
    passed = sum(rules.passes(score, threshold) for score in scores)
    failed = len(scores) - passed
    if not scores:
        colour = Colour.GREY
    elif passed != failed:
        colour = Colour.BLUE if passed > failed else Colour.RED
    else:
        colour = Colour(rules.majority_tie_rule)
    return Cell(passed, len(scores), threshold, colour)


__all__ = [
    "Cell",
    "Colour",
    "Evidence",
    "Rules",
    "TopicColours",
    "answer_passes",
    "colour_tree",
    "effective_evidence",
    "latest_evidence",
    "subtree",
]
