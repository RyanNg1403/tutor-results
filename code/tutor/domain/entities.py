"""Typed class-graph and graded-result data used to compute student progress."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from domain.knowledge_graph import (
    DocumentLocator,
    KnowledgeGraphReferenceRole,
    KnowledgeGraphSourceKind,
)
from domain.tutor.bloom import BloomLevel
from domain.tutor.storage import ClassCharge

if TYPE_CHECKING:
    from domain.tutor.colouring import Evidence


@dataclass(frozen=True, slots=True)
class Topic:
    id: UUID
    parent_id: UUID | None
    position: int
    title: str
    content: str
    is_leaf: bool


@dataclass(frozen=True, slots=True)
class Source:
    id: UUID
    kind: KnowledgeGraphSourceKind
    title: str
    page_count: int | None
    duration_seconds: int | None
    youtube_video_id: str | None


@dataclass(frozen=True, slots=True)
class Reference:
    id: UUID
    topic_id: UUID
    source_id: UUID
    position: int
    role: KnowledgeGraphReferenceRole
    page_start: int | None
    page_end: int | None
    start_seconds: int | None
    end_seconds: int | None
    document_locator: DocumentLocator | None


@dataclass(frozen=True, slots=True)
class GraphRevision:
    graph_id: UUID
    version: int
    is_current: bool
    structure_locked: bool
    has_results: bool = False


@dataclass(frozen=True, slots=True)
class ClassGraph:
    class_code: str
    subject_code: str
    class_id: UUID
    graph_id: UUID
    structure_locked: bool
    score_equality_rule: Literal["strict", "inclusive"]
    majority_tie_rule: Literal["blue", "red"]
    thresholds: dict[BloomLevel, float]
    threshold_overrides: dict[tuple[UUID, BloomLevel], float]
    topics: tuple[Topic, ...]
    references: tuple[Reference, ...]
    sources: tuple[Source, ...]
    version: int = 1
    is_current: bool = True
    versions: tuple[GraphRevision, ...] = ()


@dataclass(frozen=True, slots=True)
class Choice:
    position: int
    label: str
    content: str
    is_correct: bool


@dataclass(frozen=True, slots=True)
class RubricEntry:
    topic_id: UUID
    weight: float
    criteria: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    position: int
    points: float
    type: Literal["mcq", "essay"]
    bloom_level: BloomLevel
    content: str
    explanation: str | None
    topic_ids: tuple[UUID, ...]
    choices: tuple[Choice, ...]
    rubric: tuple[RubricEntry, ...]


@dataclass(frozen=True, slots=True)
class TopicScore:
    topic_id: UUID
    score: float
    feedback: str | None


@dataclass(frozen=True, slots=True)
class CriterionResult:
    """The grader's result on one scored rubric criterion of an essay answer."""

    topic_id: UUID
    criterion: str
    points: float
    max_points: float
    level: str | None
    comment: str | None
    # The part of the student's response the grader judged.
    evidence: str | None


@dataclass(frozen=True, slots=True)
class GradedAnswer:
    question: Question
    selected_choices: tuple[int, ...]
    response_text: str | None
    overall_score: float
    feedback: str | None
    graded_at: datetime
    # Whether this is the question's latest answer that counts as evidence; never for an absence.
    is_latest: bool
    topics: tuple[TopicScore, ...]
    criteria: tuple[CriterionResult, ...]

    @property
    def earned_points(self) -> float:
        """The question's points this answer earned; the overall score is a share out of 10."""
        return self.overall_score / 10 * self.question.points


@dataclass(frozen=True, slots=True)
class Attempt:
    id: UUID
    exam_id: UUID
    exam_title: str
    held_on: date | None
    submitted_at: datetime
    # The student sat no paper: the attempt scores 0 but is never topic evidence.
    absent: bool
    # Every question of the exam counts, answered or not.
    total_points: float
    answers: tuple[GradedAnswer, ...]
    # Sent from a scanned paper (V172): its written answer never reaches the student (V174).
    paper: bool = False
    # An exam Grading manages whose switch "Students see exam details" is off (V174): only the points, the topics with
    # their results, the Bloom level and the appeals are left (domain/tutor/student_views.py).
    details_hidden: bool = False

    @property
    def earned_points(self) -> float:
        return sum(answer.earned_points for answer in self.answers)


@dataclass(frozen=True, slots=True)
class StudentClassProgress:
    course_id: UUID
    course_code: str
    title: str
    student_number: str
    graph: ClassGraph
    attempts: tuple[Attempt, ...]


@dataclass(frozen=True, slots=True)
class ClassStudentRecord:
    """One enrolled student's latest evidence and recent Tutor use, as staff read them."""

    student_number: str
    display_name: str | None
    on_class_list: bool
    has_results: bool
    signed_in: bool
    # This class's charges and the messages sent in its chats, since the requested start.
    token_charges: tuple[ClassCharge, ...]
    message_times: tuple[datetime, ...]
    last_message_at: datetime | None
    # The student's newest revision with a graded or absent attempt, else the current one.
    graph: ClassGraph | None = None
    # Whether the student has any attempt on that revision's exams.
    has_attempts: bool = False
    # One unit per topic of each latest graded answer on that revision; never an absence.
    evidence: tuple[Evidence, ...] = ()
    # Latest graded answers on that revision, and when the newest of them was graded.
    graded_answers: int = 0
    last_graded_at: datetime | None = None
    # The address the MSSV belongs to once known, and whether it is a generated (outside) MSSV (SA13, SA22).
    email: str | None = None
    outside: bool = False


@dataclass(frozen=True, slots=True)
class ClassStudentRecords:
    course_id: UUID
    course_code: str
    title: str
    current_role: Literal["owner", "editor", "viewer"]
    graph: ClassGraph | None
    students: tuple[ClassStudentRecord, ...]


@dataclass(frozen=True, slots=True)
class TutorExamBlock:
    """A class whose tutor a running online exam pauses for the student, and when the pause ends."""

    course_id: UUID
    course_code: str
    until: datetime


__all__ = [
    "Attempt",
    "Choice",
    "ClassGraph",
    "GraphRevision",
    "ClassStudentRecord",
    "ClassStudentRecords",
    "GradedAnswer",
    "Question",
    "Reference",
    "RubricEntry",
    "Source",
    "StudentClassProgress",
    "Topic",
    "TopicScore",
    "TutorExamBlock",
]
