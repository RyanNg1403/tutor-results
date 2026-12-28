"""Ports for actor-bound student Tutor reads and durable writes."""

from __future__ import annotations

from collections.abc import Sequence, AsyncIterator
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Protocol
from uuid import UUID

from application.generation.dto.storage import (
    ImmutableObjectWrite,
    ObjectKeyRef,
    ObjectVersionRef,
    ObjectWriteResult,
)
from application.knowledge_graph import (
    KnowledgeGraphSourceFileLocator,
    KnowledgeGraphSourceTextLocator,
)
from domain.auth import AuthenticatedActor
from domain.tutor.class_results import (
    ClassGraphQuestionRecord,
    ClassGraphQuestionRecords,
    ClassGraphResultRecords,
)
from domain.knowledge_graph import DocumentLocator
from domain.tutor import (
    LecturerStyle,
    ClassSettings,
    ClassStudentRecords,
    Conversation,
    GuardrailEvent,
    LlmCall,
    MessageRole,
    PracticePick,
    ReplyRating,
    RequestUsage,
    StudyPlan,
    StudyPlanStepDraft,
    StudyPlanStepStatus,
    StudentClassProgress,
    TutorAttachment,
    UsageCharge,
    ClassUsage,
    TutorExamBlock,
    TutorMessage,
    TutorSettings,
    RuntimeEvent,
    Source,
    Reference,
    TurnOutcome,
    TurnTrace,
    UiEvent,
)


class TutorProgressRepository(Protocol):
    async def get_class_graph_results(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        graph_id: UUID | None = None,
    ) -> ClassGraphResultRecords: ...

    async def get_class_graph_question_results(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        topic_id: UUID,
        graph_id: UUID | None = None,
    ) -> ClassGraphQuestionRecords: ...

    async def get_class_graph_question(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        question_id: str,
        graph_id: UUID | None = None,
    ) -> ClassGraphQuestionRecord: ...

    async def get_student_class_source_preview(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
        reference_id: UUID | None,
    ) -> tuple[Source, Reference]: ...

    async def get_student_class_progress(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        graph_id: UUID | None = None,
    ) -> StudentClassProgress: ...

    async def get_class_student_progress(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        student_number: str,
        graph_id: UUID | None = None,
    ) -> StudentClassProgress: ...

    async def list_class_students(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        usage_start: datetime,
    ) -> ClassStudentRecords: ...

    async def get_student_class_source_file_locator(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
    ) -> KnowledgeGraphSourceFileLocator: ...

    async def get_student_class_source_slide_pdf_locator(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
    ) -> KnowledgeGraphSourceFileLocator:
        """The PDF a slide source is shown from: the file itself, or its PowerPoint twin."""
        ...

    async def get_student_class_source_text_locator(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
    ) -> KnowledgeGraphSourceTextLocator: ...

    async def get_student_class_lecturer_style(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
    ) -> LecturerStyle | None:
        """The newest lecturer style profile of the class's subject; None when it has none."""
        ...


class CitedPassageCutter(Protocol):
    """The exam engine's rules for cutting a reference's cited range out of its source.

    The tutor shows the passage a graph-based question was written from, never a different cut.
    """

    def marked_segments(
        self,
        text: str,
        *,
        page_start: int | None,
        page_end: int | None,
        start_seconds: int | None,
        end_seconds: int | None,
    ) -> tuple[tuple[int, str], ...]:
        """Pages of extracted text from start to end inclusive, or transcript paragraphs whose
        time marker falls in ``[start, end)``, keyed by page number or second; empty when the
        text has none of them."""
        ...

    def slide_page_images(self, pdf: bytes, pages: Sequence[int]) -> list[tuple[int, bytes]]:
        """Each existing 1-based page rendered whole, as (page, JPEG bytes)."""
        ...

    def slide_pictures(
        self, raw: bytes, media_type: str, pages: Sequence[int]
    ) -> list[tuple[int, bytes]]:
        """The pictures each slide places itself (PPTX or PDF), without icons, as JPEGs."""
        ...

    def notebook_ids(self, raw: str) -> list[str]:
        """Stable cell IDs in viewer order, or an empty list for an unreadable notebook."""
        ...

    def notebook_sources(self, raw: str) -> list[str]:
        """Cell source in viewer order, including empty cells, without saved outputs."""
        ...

    def document_range(self, raw: str, locator: DocumentLocator) -> str | None:
        """The cited notebook cells or code lines of the original file; None when it lacks them."""
        ...


class TutorAttachmentObjects(Protocol):
    """Write-once object storage for the files students attach."""

    async def put_immutable(self, request: ImmutableObjectWrite) -> ObjectWriteResult: ...

    async def delete_object(
        self, object_key_ref: ObjectKeyRef, *, version_ref: ObjectVersionRef
    ) -> None: ...

    async def read_bytes(
        self,
        object_key_ref: ObjectKeyRef,
        *,
        version_ref: ObjectVersionRef,
        maximum_size_bytes: int,
    ) -> bytes: ...


class TutorAttachmentFiles(Protocol):
    """Check and read attached files; each call may refuse with ``TutorAttachmentRejected``."""

    def sniff_media_type(self, raw: bytes) -> str | None:
        """The type the file's first bytes show, or None for a type the Tutor cannot read."""
        ...

    def normalize_image(self, raw: bytes) -> bytes:
        """The picture upright, without metadata, as a bounded JPEG."""
        ...

    def pdf_page_count(self, raw: bytes) -> int:
        """Pages of a PDF that opens without a password."""
        ...

    def read_pdf(
        self, raw: bytes
    ) -> tuple[tuple[tuple[int, str], ...], tuple[tuple[int, int, bytes], ...]]:
        """Each page's text with ``[Hình N]`` markers, and each marker's (number, page, JPEG)."""
        ...


class TutorStorageRepository(Protocol):
    """All actor-bound ``app.tutor_*`` storage functions."""

    def turn_admission(
        self,
        actor: AuthenticatedActor,
    ) -> AbstractAsyncContextManager[TutorStorageRepository]:
        """Hold this student's admission lock in one transaction.

        Reads and writes through the yielded repository run inside it and commit together,
        so concurrent turns check their limits one at a time.
        """
        ...

    async def create_conversation(
        self,
        actor: AuthenticatedActor,
        course_ids: tuple[UUID, ...],
        title: str,
    ) -> Conversation: ...

    async def list_conversations(self, actor: AuthenticatedActor) -> tuple[Conversation, ...]: ...

    async def get_conversation(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
    ) -> Conversation: ...

    async def delete_conversation(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
    ) -> None: ...

    async def append_message(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        role: MessageRole,
        content: str,
        artifacts: tuple[object, ...] = (),
        title: str | None = None,
        turn_messages: tuple[dict[str, object], ...] = (),
    ) -> TutorMessage: ...

    async def list_study_plans(
        self,
        actor: AuthenticatedActor,
        scope_course_ids: tuple[UUID, ...] | None = None,
    ) -> tuple[StudyPlan, ...]: ...

    async def attachment_prefix(self, actor: AuthenticatedActor, conversation_id: UUID) -> str:
        """Where an upload to the student's own conversation is stored."""
        ...

    async def record_attachment(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        *,
        object_key: str,
        version_id: str,
        sha256: str,
        media_type: str,
        file_name: str,
        size_bytes: int,
        page_count: int | None,
    ) -> TutorAttachment: ...

    async def get_attachments(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        attachment_ids: tuple[UUID, ...],
    ) -> tuple[TutorAttachment, ...]:
        """The named attachments of the conversation in that order; TutorNotFound when one is not."""
        ...

    async def list_class_student_plans(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        student_number: str,
    ) -> tuple[StudyPlan, ...]: ...

    async def set_study_plan_step_status(
        self,
        actor: AuthenticatedActor,
        plan_id: UUID,
        ordinal: int,
        status: StudyPlanStepStatus,
    ) -> StudyPlan: ...

    async def pick_practice_option(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        message_id: UUID,
        artifact_id: str,
        choice: int,
    ) -> PracticePick: ...

    async def create_study_plan(
        self,
        actor: AuthenticatedActor,
        *,
        conversation_id: UUID,
        source_message_id: UUID,
        title: str,
        rationale: str,
        course_ids: tuple[UUID, ...],
        steps: tuple[StudyPlanStepDraft, ...],
    ) -> StudyPlan: ...

    async def update_study_plan(
        self,
        actor: AuthenticatedActor,
        *,
        plan_id: UUID,
        title: str | None,
        rationale: str | None,
        status: str | None,
        steps: tuple[StudyPlanStepDraft, ...] | None,
        step_statuses: tuple[tuple[int, StudyPlanStepStatus], ...] | None,
        scope_course_ids: tuple[UUID, ...] | None,
    ) -> StudyPlan: ...

    async def delete_study_plans(
        self,
        actor: AuthenticatedActor,
        *,
        plan_ids: tuple[UUID, ...],
        scope_course_ids: tuple[UUID, ...],
    ) -> tuple[UUID, ...]: ...

    async def get_class_usage(
        self,
        actor: AuthenticatedActor,
        course_ids: tuple[UUID, ...],
        week_start: datetime,
    ) -> tuple[ClassUsage, ...]: ...

    async def get_request_usage_since(
        self,
        actor: AuthenticatedActor,
        start: datetime,
    ) -> RequestUsage: ...

    async def get_student_class_settings(
        self,
        actor: AuthenticatedActor,
        course_ids: tuple[UUID, ...],
    ) -> tuple[ClassSettings, ...]: ...

    async def record_guardrail_event(
        self,
        actor: AuthenticatedActor,
        event: GuardrailEvent,
    ) -> UUID: ...

    async def record_llm_call(
        self,
        actor: AuthenticatedActor,
        call: LlmCall,
        charge: UsageCharge | None = None,
    ) -> None: ...

    async def record_turn_trace(
        self,
        actor: AuthenticatedActor,
        *,
        user_message_id: UUID,
        assistant_message_id: UUID | None,
        outcome: TurnOutcome,
        trace: TurnTrace,
        finished_at: datetime,
    ) -> bool:
        """Store a turn's evaluation trace once; a second record for the same message is a no-op."""
        ...

    async def update_mascot(
        self,
        actor: AuthenticatedActor,
        rules: dict[str, int],
        activity: dict[str, str],
        outfit: list[str] | None,
        required_xp: int,
        required_streak: int,
    ) -> tuple[int, int, int, list[str]]: ...

    async def record_ui_events(
        self,
        actor: AuthenticatedActor,
        view_id: UUID,
        events: tuple[UiEvent, ...],
    ) -> int:
        """Store interface events of one page load; events naming another's chat are dropped."""
        ...

    async def rate_reply(
        self,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        message_id: UUID,
        rating: ReplyRating | None,
    ) -> None:
        """Set the student's rating of a reply in their own chat; None clears it."""
        ...

    async def get_class_settings(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
    ) -> ClassSettings: ...

    async def set_class_settings(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        settings: TutorSettings,
    ) -> ClassSettings: ...

    async def reset_class_settings(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
    ) -> ClassSettings: ...

    async def reset_class_usage(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
    ) -> datetime:
        """Reset every student's weekly Tutor usage in a class now; returns the reset time."""
        ...


class TutorAgentRuntime(Protocol):
    """A per-turn agent adapter; the application owns persistence and scope."""

    async def respond_stream(
        self,
        context: object,
        history: tuple[TutorMessage, ...],
        knowledge: object,
        trace: TurnTrace | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        """Run one turn; when given, `trace` is filled as the turn runs, even if it then fails."""
        ...

    async def suggest_title(self, context: object) -> str: ...


class TutorExamGate(Protocol):
    """Running online exams that pause the tutor for the signed-in student."""

    async def blocks(
        self, actor: AuthenticatedActor, course_ids: tuple[UUID, ...] | None
    ) -> tuple[TutorExamBlock, ...]: ...


class TutorTurnLimiter(Protocol):
    """Process-local admission control for active student model turns."""

    async def acquire(self, actor: AuthenticatedActor) -> bool: ...

    async def release(self, actor: AuthenticatedActor) -> None: ...


__all__ = [
    "CitedPassageCutter",
    "TutorAgentRuntime",
    "TutorAttachmentFiles",
    "TutorAttachmentObjects",
    "TutorExamGate",
    "TutorProgressRepository",
    "TutorStorageRepository",
    "TutorTurnLimiter",
]
