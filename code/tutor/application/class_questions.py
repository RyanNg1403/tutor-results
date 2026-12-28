"""Item analysis for one topic: how the class answered each question that assesses it.

The same population, graph revision and latest-answer rule as the whole-class counts.
A topic judges an answer with `answer_passes`, the rule the topic card applies: every
score the answer gave a topic of the subtree must reach the topic's own threshold at
the question's Bloom level.
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal
from uuid import UUID

from application.tutor.ports import TutorProgressRepository
from domain.auth import AuthenticatedActor
from domain.tutor import (
    BloomLevel,
    ClassGraph,
    RubricEntry,
    Rules,
    TopicScore,
    TutorNotFound,
    answer_passes,
    subtree,
)
from domain.tutor.class_results import ClassQuestionAnswer, ClassQuestionExam, ClassQuestionRecord
from domain.tutor.item_flags import FlagAnswer, FlagChoice, ItemFlag, item_flags


@dataclass(frozen=True, slots=True)
class ChoiceCount:
    position: int
    label: str
    is_correct: bool
    # Answered students who selected this option.
    count: int
    content: str | None = None


@dataclass(frozen=True, slots=True)
class ClassQuestionResult:
    question_id: str
    # The exam of the most recent answer, so a reused question reports where it was last sat.
    exam_id: UUID
    exam_title: str
    held_on: date | None
    position: int
    type: Literal["mcq", "essay"]
    bloom_level: BloomLevel
    points: float
    content: str
    answered: int
    passing: int
    failing: int
    # The mean share of the question earned, from 0 to 1; None when nobody answered.
    mean_score: float | None
    # Multiple-choice options; empty for an essay.
    choices: tuple[ChoiceCount, ...]
    # Answer-statistic flags of a choice question with 20 answers or more (G1).
    flags: tuple[ItemFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class ClassGraphQuestionResults:
    course_id: UUID
    graph_id: UUID
    topic_id: UUID
    level: BloomLevel | None
    student_count: int
    questions: tuple[ClassQuestionResult, ...]


@dataclass(frozen=True, slots=True)
class ClassQuestionAnswerResult:
    student_number: str
    display_name: str | None
    selected_choices: tuple[int, ...]
    response_text: str | None
    overall_score: float
    earned_points: float
    feedback: str | None
    passed: bool
    topics: tuple[TopicScore, ...]


@dataclass(frozen=True, slots=True)
class ClassGraphQuestionDetail:
    course_id: UUID
    graph_id: UUID
    topic_id: UUID
    student_count: int
    question: ClassQuestionResult
    explanation: str | None
    rubric: tuple[RubricEntry, ...]
    answers: tuple[ClassQuestionAnswerResult, ...]


@dataclass(frozen=True, slots=True)
class _Judge:
    topic_id: UUID
    topics: frozenset[UUID]
    rules: Rules

    @classmethod
    def of(cls, graph: ClassGraph, topic_id: UUID) -> "_Judge":
        parents = {topic.id: topic.parent_id for topic in graph.topics}
        if topic_id not in parents:
            raise TutorNotFound()
        return cls(topic_id, subtree(parents, topic_id), Rules.of(graph))

    def evidence(self, answers: tuple[ClassQuestionAnswer, ...]) -> tuple[ClassQuestionAnswer, ...]:
        """The answers that score a topic of the subtree, as the topic card lists them."""

        return tuple(
            answer for answer in answers if any(score.topic_id in self.topics for score in answer.topics)
        )

    def passes(self, answer: ClassQuestionAnswer, level: BloomLevel) -> bool:
        return answer_passes(self.rules, self.topic_id, self.topics, level, answer.topics)


class GetClassGraphQuestionResults:
    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        topic_id: UUID,
        graph_id: UUID | None = None,
        level: BloomLevel | None = None,
    ) -> ClassGraphQuestionResults:
        records = await self._repository.get_class_graph_question_results(
            actor, course_id, topic_id, graph_id
        )
        judge = _Judge.of(records.graph, topic_id)
        questions = []
        for question in records.questions:
            if level is not None and question.bloom_level != level:
                continue
            answers = judge.evidence(question.answers)
            if answers:
                questions.append(_result(question, answers, judge))
        questions.sort(key=_exam_order)
        return ClassGraphQuestionResults(
            course_id=records.course_id,
            graph_id=records.graph.graph_id,
            topic_id=topic_id,
            level=level,
            student_count=records.student_count,
            questions=tuple(questions),
        )


class GetClassGraphQuestionDetail:
    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        question_id: str,
        topic_id: UUID,
        graph_id: UUID | None = None,
    ) -> ClassGraphQuestionDetail:
        record = await self._repository.get_class_graph_question(
            actor, course_id, question_id, graph_id
        )
        judge = _Judge.of(record.graph, topic_id)
        question = record.question
        answers = tuple(
            sorted(judge.evidence(question.answers), key=lambda answer: answer.student_number)
        )
        points = {exam.exam_id: exam.points for exam in question.exams}
        result = _result(question, answers, judge)
        return ClassGraphQuestionDetail(
            course_id=record.course_id,
            graph_id=record.graph.graph_id,
            topic_id=topic_id,
            student_count=record.student_count,
            question=result,
            explanation=question.explanation,
            rubric=question.rubric,
            answers=tuple(
                ClassQuestionAnswerResult(
                    student_number=answer.student_number,
                    display_name=answer.display_name,
                    selected_choices=answer.selected_choices,
                    response_text=answer.response_text,
                    overall_score=answer.overall_score,
                    # Points are those of the exam the student sat.
                    earned_points=answer.overall_score / 10 * points.get(answer.exam_id, result.points),
                    feedback=answer.feedback,
                    passed=judge.passes(answer, question.bloom_level),
                    topics=answer.topics,
                )
                for answer in answers
            ),
        )


def _result(
    question: ClassQuestionRecord,
    answers: tuple[ClassQuestionAnswer, ...],
    judge: _Judge,
) -> ClassQuestionResult:
    exam = _reported_exam(question, answers)
    passing = sum(judge.passes(answer, question.bloom_level) for answer in answers)
    choices = (
        tuple(
            ChoiceCount(
                position=choice.position,
                label=choice.label,
                is_correct=choice.is_correct,
                count=sum(choice.position in answer.selected_choices for answer in answers),
                content=choice.content,
            )
            for choice in question.choices
        )
        if question.type == "mcq"
        else ()
    )
    return ClassQuestionResult(
        question_id=question.question_id,
        exam_id=exam.exam_id,
        exam_title=exam.title,
        held_on=exam.held_on,
        position=exam.position,
        type=question.type,
        bloom_level=question.bloom_level,
        points=exam.points,
        content=question.content,
        answered=len(answers),
        passing=passing,
        failing=len(answers) - passing,
        mean_score=(
            sum(answer.overall_score / 10 for answer in answers) / len(answers) if answers else None
        ),
        choices=choices,
        flags=_flags(question, answers, choices),
    )


def _flags(
    question: ClassQuestionRecord,
    answers: tuple[ClassQuestionAnswer, ...],
    choices: tuple[ChoiceCount, ...],
) -> tuple[ItemFlag, ...]:
    """Item flags of a choice question; an essay gets none."""

    if question.type != "mcq":
        return ()
    points = {exam.exam_id: exam.points for exam in question.exams}
    return item_flags(
        [
            FlagAnswer(correct=answer.overall_score >= 10, rest_share=_rest_share(answer, points))
            for answer in answers
        ],
        [FlagChoice(is_correct=choice.is_correct, count=choice.count) for choice in choices],
    )


def _rest_share(answer: ClassQuestionAnswer, points: dict[UUID, float]) -> float | None:
    """The share of the other questions of the same exam the student earned."""

    question_points = points.get(answer.exam_id)
    if answer.exam_score is None or answer.exam_points is None or question_points is None:
        return None
    rest_points = answer.exam_points - question_points
    if rest_points <= 0:
        return None
    return (answer.exam_score - answer.overall_score / 10 * question_points) / rest_points


def _reported_exam(
    question: ClassQuestionRecord, answers: tuple[ClassQuestionAnswer, ...]
) -> ClassQuestionExam:
    exams = {exam.exam_id: exam for exam in question.exams}
    latest = max(answers, key=lambda answer: (answer.submitted_at, str(answer.exam_id)), default=None)
    if latest is not None and latest.exam_id in exams:
        return exams[latest.exam_id]
    # Nobody answered it: the most recently held exam that holds it.
    return min(
        question.exams,
        key=lambda exam: (
            exam.held_on is None,
            -exam.held_on.toordinal() if exam.held_on else 0,
            exam.title,
            str(exam.exam_id),
        ),
    )


def _exam_order(question: ClassQuestionResult) -> tuple[bool, int, str, int, str]:
    """Most recently held exam first (undated last), then exam title and question order."""

    return (
        question.held_on is None,
        -question.held_on.toordinal() if question.held_on else 0,
        question.exam_title,
        question.position,
        question.question_id,
    )


__all__ = [
    "ChoiceCount",
    "ClassGraphQuestionDetail",
    "ClassGraphQuestionResults",
    "ClassQuestionAnswerResult",
    "ClassQuestionResult",
    "GetClassGraphQuestionDetail",
    "GetClassGraphQuestionResults",
]
