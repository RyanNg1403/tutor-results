"""Durable Tutor conversations, plans, usage, and safety projections."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from domain.tutor.bloom import BloomLevel
from domain.tutor.pricing import TutorModel

ConversationStatus = Literal["active", "deleted"]
MessageRole = Literal["user", "assistant"]
StudyPlanStatus = Literal["proposed", "active", "completed", "deleted"]
StudyPlanStepStatus = Literal["pending", "done", "skipped"]
LlmCallStatus = Literal["running", "ok", "error"]
ReplyRatingValue = Literal["up", "down"]
ReplyRatingReason = Literal["wrong", "off_question", "not_helpful", "too_long", "other"]
REPLY_RATING_REASONS: tuple[ReplyRatingReason, ...] = (
    "wrong",
    "off_question",
    "not_helpful",
    "too_long",
    "other",
)
REPLY_RATING_COMMENT_MAX = 1000


@dataclass(frozen=True, slots=True)
class ConversationClass:
    course_id: UUID
    course_code: str
    title: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class PracticePick:
    """The option a student picked on a practice question card; the first pick is final."""

    artifact_id: str
    choice: int
    correct: bool
    picked_at: datetime


@dataclass(frozen=True, slots=True)
class ReplyRating:
    """The student's latest thumbs rating of a reply; a reason and comment only on a thumbs down."""

    rating: ReplyRatingValue
    reason: ReplyRatingReason | None = None
    comment: str | None = None


@dataclass(frozen=True, slots=True)
class TutorMessage:
    id: UUID
    ordinal: int
    role: MessageRole
    content: str
    artifacts: tuple[object, ...]
    created_at: datetime
    practice_picks: tuple[PracticePick, ...] = ()
    rating: ReplyRating | None = None
    # A reply's turn as the model saw it: the student message as sent, then each tool call and
    # result, serialized LangChain messages. Empty for student messages and older replies.
    turn_messages: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class Conversation:
    id: UUID
    title: str
    status: ConversationStatus
    created_at: datetime
    updated_at: datetime
    classes: tuple[ConversationClass, ...]
    messages: tuple[TutorMessage, ...] = ()
    # Input tokens of the first model request of the latest turn: what the chat replays each turn.
    chat_tokens: int | None = None
    # Set once chat_tokens reaches the chat cap; the chat then takes no new messages.
    chat_full: bool = False
    # Set when a usage limit stops new messages in this chat; the time that limit frees.
    usage_blocked_until: datetime | None = None

    def reached(self, chat_token_cap: int) -> bool:
        return self.chat_tokens is not None and self.chat_tokens >= chat_token_cap


@dataclass(frozen=True, slots=True)
class StudyPlanStep:
    id: UUID
    ordinal: int
    action: str
    status: StudyPlanStepStatus
    course_id: UUID | None
    topic_id: UUID | None
    bloom_level: BloomLevel | None


@dataclass(frozen=True, slots=True)
class StudyPlanStepDraft:
    action: str
    course_id: UUID | None
    topic_id: UUID | None
    bloom_level: BloomLevel | None


@dataclass(frozen=True, slots=True)
class StudyPlan:
    id: UUID
    conversation_id: UUID | None
    source_message_id: UUID | None
    course_ids: tuple[UUID, ...]
    title: str
    rationale: str
    status: StudyPlanStatus
    created_at: datetime
    updated_at: datetime
    steps: tuple[StudyPlanStep, ...]


ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True, slots=True)
class TutorSettings:
    """The model, its reasoning effort and the weekly limit of a class's Tutor.

    The limit is the tokens one student may use in chats of the class in a local week, priced in
    uncached input tokens of the anchor model (the server's default model), so it allows the same
    spend whichever model the class runs; None is unlimited.
    """

    model: str
    reasoning_effort: ReasoningEffort
    tokens_per_week: int | None


@dataclass(frozen=True, slots=True)
class TutorPolicy:
    """Server defaults, the models a class may pick, the message pace, and the per-turn guards.

    Every model is offered with every reasoning effort. The default model is the anchor: token
    limits and charges count in its uncached input tokens. `requests_per_minute` paces each
    student's messages across all their chats; None leaves it unlimited.
    """

    defaults: TutorSettings
    models: tuple[TutorModel, ...]
    requests_per_minute: int | None
    max_tool_rounds: int
    chat_token_cap: int
    reply_token_cap: int

    def model(self, name: str) -> TutorModel | None:
        return next((item for item in self.models if item.name == name), None)

    def priced_model(self, name: str) -> TutorModel:
        """The named model, or the default model for one the registry no longer lists."""

        return self.model(name) or self.default_model

    @property
    def default_model(self) -> TutorModel:
        model = self.model(self.defaults.model)
        if model is None:
            raise ValueError("the default Tutor model must be in the model registry")
        return model

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.models)


@dataclass(frozen=True, slots=True)
class ClassSettings:
    """A class's saved Tutor settings; None means the server defaults apply."""

    course_id: UUID
    saved: TutorSettings | None
    current_role: Literal["owner", "editor", "viewer"] | None = None
    updated_at: datetime | None = None
    updated_by_user_id: UUID | None = None
    # The class's last Tutor usage reset; weekly usage counts from it when it is this week.
    usage_reset_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ClassCharge:
    """The part of one Tutor call charged to a class, in anchor-model tokens."""

    tokens: Decimal
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ClassUsage:
    """A student's anchor-model tokens charged to one class since a time."""

    course_id: UUID
    tokens: Decimal


@dataclass(frozen=True, slots=True)
class UsageCharge:
    """A finished call's price and the weekly limits of its chat's classes, which split it.

    The class with the most left this week pays first, then the next; what passes the last
    budget goes to the class with the most left. A None limit is unlimited.
    """

    tokens: Decimal
    week_start: datetime
    class_limits: tuple[tuple[UUID, int | None], ...]


@dataclass(frozen=True, slots=True)
class RequestUsage:
    count: int
    oldest_at: datetime | None


@dataclass(frozen=True, slots=True)
class GuardrailEvent:
    conversation_id: UUID | None
    source_message_id: UUID | None
    tool: str
    rule: str
    detail: str


@dataclass(frozen=True, slots=True)
class LlmCall:
    id: UUID
    purpose: str
    model: str
    conversation_id: UUID | None
    status: LlmCallStatus
    latency_ms: int
    audio_seconds: float | None
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cached_tokens: int | None
    cache_write_tokens: int | None = None


__all__ = [
    "ClassCharge",
    "ClassUsage",
    "UsageCharge",
    "ClassSettings",
    "Conversation",
    "ConversationClass",
    "ConversationStatus",
    "GuardrailEvent",
    "LlmCall",
    "LlmCallStatus",
    "MessageRole",
    "REASONING_EFFORTS",
    "ReasoningEffort",
    "RequestUsage",
    "StudyPlan",
    "StudyPlanStatus",
    "StudyPlanStep",
    "StudyPlanStepDraft",
    "StudyPlanStepStatus",
    "TutorMessage",
    "TutorPolicy",
    "REPLY_RATING_COMMENT_MAX",
    "REPLY_RATING_REASONS",
    "ReplyRating",
    "ReplyRatingReason",
    "ReplyRatingValue",
    "TutorSettings",
]
