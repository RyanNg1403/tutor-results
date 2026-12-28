"""Application projections for a student's coloured class progress."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from application.auth.dto import AuthenticatedMutationCommand
from domain.class_roster import StudentClass
from domain.auth import AuthenticatedActor
from domain.tutor import (
    Attempt,
    Cell,
    ClassGraph,
    Conversation,
    ReasoningEffort,
    TutorAttachment,
    ReplyRating,
    StudyPlanStepStatus,
    TutorMessage,
    TutorSettings,
    TopicColours,
    UiEvent,
)

if TYPE_CHECKING:
    from application.tutor.attachments import AttachmentReader
    from application.tutor.course_knowledge import CourseKnowledge


@dataclass(frozen=True, slots=True)
class ClassProgress:
    course_id: UUID
    course_code: str
    title: str
    student_number: str
    graph: ClassGraph
    attempts: tuple[Attempt, ...]
    colours: dict[UUID, TopicColours]


@dataclass(frozen=True, slots=True)
class ColourCounts:
    blue: int
    red: int
    grey: int


@dataclass(frozen=True, slots=True)
class ClassProgressSummary:
    leaves: ColourCounts
    course_levels: tuple[Cell, ...]
    graded_answers: int
    last_graded_at: datetime | None


@dataclass(frozen=True, slots=True)
class StudentClassOverview:
    course: StudentClass
    progress: ClassProgressSummary | None


@dataclass(frozen=True, slots=True)
class TutorModelOption:
    """A model a class may pick and its uncached input price."""

    name: str
    input_usd_per_million: Decimal


@dataclass(frozen=True, slots=True)
class ClassTutorSettings:
    course_id: UUID
    current_role: Literal["owner", "editor", "viewer"]
    saved: TutorSettings | None
    defaults: TutorSettings
    models: tuple[TutorModelOption, ...]
    reasoning_efforts: tuple[ReasoningEffort, ...]
    updated_at: datetime | None
    # Weekly limits count in uncached input tokens of the anchor model, at this price.
    anchor_input_usd_per_million: Decimal


@dataclass(frozen=True, slots=True)
class TutorTurnBudget:
    """What a turn runs on, and the week's budget left across its chat's classes."""

    model: str
    reasoning_effort: ReasoningEffort
    # The sum of what each class has left this week; None when one class is unlimited.
    remaining_tokens: int | None
    week_start: datetime
    class_limits: tuple[tuple[UUID, int | None], ...]


@dataclass(frozen=True, slots=True)
class StudentClassUsage:
    """One class's weekly Tutor limit and what the signed-in student used of it."""

    course_id: UUID
    course_code: str
    title: str
    tokens_per_week: int | None
    tokens_used: int
    resets_at: datetime


@dataclass(frozen=True, slots=True)
class TutorActivity:
    """A signed-in student's Tutor use in the current local day and week."""

    tokens_today: int
    tokens_this_week: int
    messages_today: int
    messages_this_week: int
    last_message_at: datetime | None


@dataclass(frozen=True, slots=True)
class ClassStudentOverview:
    student_number: str
    display_name: str | None
    on_class_list: bool
    has_results: bool
    progress: ClassProgressSummary | None
    tutor: TutorActivity | None
    email: str | None = None
    outside: bool = False


@dataclass(frozen=True, slots=True)
class ClassStudentsOverview:
    course_id: UUID
    current_role: Literal["owner", "editor", "viewer"]
    settings: TutorSettings
    students: tuple[ClassStudentOverview, ...]
    # This week's usage reset of the class, None when it was not reset this week.
    usage_reset_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class CreateConversationCommand(AuthenticatedMutationCommand):
    course_ids: tuple[UUID, ...]
    title: str


@dataclass(frozen=True, slots=True)
class DeleteConversationCommand(AuthenticatedMutationCommand):
    conversation_id: UUID


@dataclass(frozen=True, slots=True)
class SetStudyPlanStepStatusCommand(AuthenticatedMutationCommand):
    plan_id: UUID
    ordinal: int
    status: StudyPlanStepStatus


@dataclass(frozen=True, slots=True)
class PickPracticeOptionCommand(AuthenticatedMutationCommand):
    conversation_id: UUID
    message_id: UUID
    artifact_id: str
    choice: int


@dataclass(frozen=True, slots=True)
class RateReplyCommand(AuthenticatedMutationCommand):
    conversation_id: UUID
    message_id: UUID
    # None clears the rating.
    rating: ReplyRating | None


@dataclass(frozen=True, slots=True)
class RecordUiEventsCommand(AuthenticatedMutationCommand):
    view_id: UUID
    # The browser clock when the batch was sent; event times are corrected by its offset.
    sent_at: datetime
    events: tuple[UiEvent, ...]


@dataclass(frozen=True, slots=True)
class DeleteStudyPlansCommand(AuthenticatedMutationCommand):
    plan_ids: tuple[UUID, ...]


@dataclass(frozen=True, slots=True)
class SetClassSettingsCommand(AuthenticatedMutationCommand):
    course_id: UUID
    settings: TutorSettings


@dataclass(frozen=True, slots=True)
class ResetClassSettingsCommand(AuthenticatedMutationCommand):
    course_id: UUID


@dataclass(frozen=True, slots=True)
class ResetClassUsageCommand(AuthenticatedMutationCommand):
    course_id: UUID


@dataclass(frozen=True, slots=True)
class SendTutorMessageCommand(AuthenticatedMutationCommand):
    conversation_id: UUID
    content: str
    quote_source: dict[str, object] | None = None
    mentions: tuple[dict[str, object], ...] = ()
    attachment_ids: tuple[UUID, ...] = ()


@dataclass(frozen=True, slots=True)
class TurnAttachment:
    """A file the student message carries; ``image`` holds a stored image's JPEG bytes."""

    attachment: TutorAttachment
    image: bytes | None = None


@dataclass(frozen=True, slots=True)
class TutorTurnContext:
    """Server-owned scope passed to one rebuilt Tutor agent."""

    actor: AuthenticatedActor
    conversation: Conversation
    user_message: TutorMessage
    content: str
    model: str
    reasoning_effort: ReasoningEffort
    # The week's budget left across the chat's classes at the start of the turn; None is unlimited.
    budget_tokens: int | None = None
    # The week the turn's calls are charged in, and each class's weekly limit that splits them.
    week_start: datetime | None = None
    class_limits: tuple[tuple[UUID, int | None], ...] = ()

    mention_evidence: tuple[dict[str, object], ...] = ()
    knowledge: CourseKnowledge | None = None
    # The files this student message carries, in the order attached.
    attachments: tuple[TurnAttachment, ...] = ()
    # Reads the conversation's attachments for the read_attachment tool; None while attachments are off.
    attachment_reader: AttachmentReader | None = None

    @property
    def course_ids_by_code(self) -> dict[str, UUID]:
        return {item.course_code: item.course_id for item in self.conversation.classes}


__all__ = [
    "RateReplyCommand",
    "ClassProgress",
    "ClassProgressSummary",
    "ClassStudentOverview",
    "ClassStudentsOverview",
    "ClassTutorSettings",
    "StudentClassUsage",
    "ColourCounts",
    "CreateConversationCommand",
    "DeleteConversationCommand",
    "DeleteStudyPlansCommand",
    "RecordUiEventsCommand",
    "PickPracticeOptionCommand",
    "SetStudyPlanStepStatusCommand",
    "ResetClassSettingsCommand",
    "ResetClassUsageCommand",
    "SetClassSettingsCommand",
    "SendTutorMessageCommand",
    "TutorModelOption",
    "TutorTurnBudget",
    "StudentClassOverview",
    "TutorActivity",
    "TurnAttachment",
    "TutorTurnContext",
]
