"""Whole-class topic counts use the individual graph's rules, once per student."""

from collections import Counter
from dataclasses import dataclass
from uuid import UUID

from application.tutor.ports import TutorProgressRepository
from domain.auth import AuthenticatedActor
from domain.tutor import (
    BloomLevel,
    Colour,
    Rules,
    TutorInvalid,
    TutorNotFound,
    colour_tree,
)


@dataclass(frozen=True, slots=True)
class StudentResultCounts:
    passing: int
    failing: int
    unassessed: int


@dataclass(frozen=True, slots=True)
class ClassGraphTopicResults:
    topic_id: UUID
    overall: StudentResultCounts
    levels: dict[BloomLevel, StudentResultCounts]


@dataclass(frozen=True, slots=True)
class ClassGraphStudentColour:
    student_number: str
    display_name: str | None
    colour: Colour


@dataclass(frozen=True, slots=True)
class ClassGraphResults:
    course_id: UUID
    graph_id: UUID
    student_count: int
    topics: tuple[ClassGraphTopicResults, ...]
    students: tuple[ClassGraphStudentColour, ...]


class GetClassGraphResults:
    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        graph_id: UUID | None = None,
        topic_id: UUID | None = None,
        level: BloomLevel | None = None,
    ) -> ClassGraphResults:
        if level is not None and topic_id is None:
            raise TutorInvalid("A Bloom level requires a topic.")
        # One actor-bound read resolves the roster, graph and every student's evidence.
        records = await self._repository.get_class_graph_results(actor, course_id, graph_id)
        parents = {topic.id: topic.parent_id for topic in records.graph.topics}
        if topic_id is not None and topic_id not in parents:
            raise TutorNotFound()
        rules = Rules.of(records.graph)
        totals: dict[UUID, Counter[Colour]] = {key: Counter() for key in parents}
        levels: dict[UUID, dict[BloomLevel, Counter[Colour]]] = {
            key: {bloom: Counter() for bloom in BloomLevel} for key in parents
        }
        students = []
        for student in records.students:
            # The database already kept only each question's latest answer per student.
            evidence = student.evidence
            if not evidence:
                # No pass/fail decision is needed, even if a new draft has not
                # configured thresholds. Do not invent any threshold defaults.
                for key in parents:
                    totals[key][Colour.GREY] += 1
                    for bloom in BloomLevel:
                        levels[key][bloom][Colour.GREY] += 1
                if topic_id is not None:
                    students.append(ClassGraphStudentColour(
                        student.student_number, student.display_name, Colour.GREY,
                    ))
                continue
            colours = colour_tree(
                parents,
                rules,
                evidence,
            )
            for key, result in colours.items():
                totals[key][result.colour] += 1
                for bloom, cell in result.levels.items():
                    levels[key][bloom][cell.colour] += 1
            if topic_id is not None:
                result = colours[topic_id]
                students.append(
                    ClassGraphStudentColour(
                        student.student_number,
                        student.display_name,
                        result.colour if level is None else result.levels[level].colour,
                    )
                )
        return ClassGraphResults(
            course_id=records.course_id,
            graph_id=records.graph.graph_id,
            student_count=len(records.students),
            topics=tuple(
                ClassGraphTopicResults(
                    key,
                    _counts(totals[key]),
                    {bloom: _counts(levels[key][bloom]) for bloom in BloomLevel},
                )
                for key in parents
            ),
            students=tuple(students),
        )


def _counts(counts: Counter[Colour]) -> StudentResultCounts:
    return StudentResultCounts(counts[Colour.BLUE], counts[Colour.RED], counts[Colour.GREY])
