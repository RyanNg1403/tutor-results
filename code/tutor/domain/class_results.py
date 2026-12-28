"""One class's enrolled students, all read against the same graph revision."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal
from uuid import UUID

from domain.tutor.bloom import BloomLevel
from domain.tutor.colouring import Evidence
from domain.tutor.entities import ClassGraph, RubricEntry, TopicScore


@dataclass(frozen=True, slots=True)
class ClassGraphStudentResults:
    student_number: str
    display_name: str | None
    # One unit per topic of each latest graded answer; absences are never evidence.
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True, slots=True)
class ClassGraphResultRecords:
    course_id: UUID
    graph: ClassGraph
    students: tuple[ClassGraphStudentResults, ...]


@dataclass(frozen=True, slots=True)
class ClassQuestionExam:
    """An exam of the class that holds a question, with the question's place and points there."""

    exam_id: UUID
    title: str
    held_on: date | None
    position: int
    points: float


@dataclass(frozen=True, slots=True)
class ClassQuestionChoice:
    position: int
    label: str
    is_correct: bool
    # Read only for one question's detail.
    content: str | None = None


@dataclass(frozen=True, slots=True)
class ClassQuestionAnswer:
    """One enrolled student's latest graded answer to a question; never an absence."""

    student_number: str
    exam_id: UUID
    submitted_at: datetime
    selected_choices: tuple[int, ...]
    # The share of the question earned, from 0 to 10.
    overall_score: float
    topics: tuple[TopicScore, ...]
    # Read only for one question's detail.
    display_name: str | None = None
    response_text: str | None = None
    feedback: str | None = None
    # The student's points on that exam from the same latest answers, and the
    # points of the exam questions they answered (V183); for item flags.
    exam_score: float | None = None
    exam_points: float | None = None


@dataclass(frozen=True, slots=True)
class ClassQuestionRecord:
    question_id: str
    type: Literal["mcq", "essay"]
    bloom_level: BloomLevel
    content: str
    # Every exam of the class that holds the question; never empty.
    exams: tuple[ClassQuestionExam, ...]
    choices: tuple[ClassQuestionChoice, ...]
    answers: tuple[ClassQuestionAnswer, ...]
    # Read only for one question's detail.
    explanation: str | None = None
    rubric: tuple[RubricEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class ClassGraphQuestionRecords:
    """Questions whose latest answers score a topic of one subtree, for item analysis."""

    course_id: UUID
    graph: ClassGraph
    student_count: int
    questions: tuple[ClassQuestionRecord, ...]


@dataclass(frozen=True, slots=True)
class ClassGraphQuestionRecord:
    """One question of the class's exams with every enrolled student's latest answer to it."""

    course_id: UUID
    graph: ClassGraph
    student_count: int
    question: ClassQuestionRecord
