"""Student-specific class progress, overview, and cited-source reads."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from datetime import UTC, datetime, time, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from application.auth.ports import Clock, CsrfVerifier, SessionGate
from application.class_roster.ports import ClassRosterRepository
from application.knowledge_graph import (
    SOURCE_TEXT_MEDIA_TYPE,
    KnowledgeGraphPresignedGetPlan,
    KnowledgeGraphSourceFile,
    KnowledgeGraphSourceText,
)
from application.knowledge_graph.ports import KnowledgeGraphObjectStorage
from application.tutor.dto import (
    ClassProgress,
    ClassProgressSummary,
    ClassStudentOverview,
    ClassStudentsOverview,
    ClassTutorSettings,
    ColourCounts,
    CreateConversationCommand,
    DeleteConversationCommand,
    DeleteStudyPlansCommand,
    ResetClassSettingsCommand,
    ResetClassUsageCommand,
    SetClassSettingsCommand,
    PickPracticeOptionCommand,
    RateReplyCommand,
    RecordUiEventsCommand,
    SetStudyPlanStepStatusCommand,
    StudentClassOverview,
    TutorActivity,
    StudentClassUsage,
    TutorModelOption,
    TutorTurnBudget,
)
from application.tutor.mutation import TutorMutation
from application.tutor.ports import TutorProgressRepository, TutorStorageRepository
from domain.auth import AuthenticatedActor
from domain.tutor import (
    Source,
    Reference,
    Colour,
    REASONING_EFFORTS,
    Rules,
    StudentClassProgress,
    ClassCharge,
    ClassSettings,
    ReasoningEffort,
    ClassStudentRecord,
    ClassStudentRecords,
    Conversation,
    PracticePick,
    StudyPlan,
    Topic,
    TutorInvalid,
    TutorNotFound,
    TutorPolicy,
    TutorSettings,
    TutorUnavailable,
    UsageLimitExceeded,
    ClassGraph,
    TopicColours,
    colour_tree,
    effective_evidence,
)


class GetStudentClassProgress:
    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self, actor: AuthenticatedActor, course_id: UUID, graph_id: UUID | None = None
    ) -> ClassProgress:
        return colour_progress(await self.load(actor, course_id, graph_id))

    async def load(
        self, actor: AuthenticatedActor, course_id: UUID, graph_id: UUID | None
    ) -> StudentClassProgress:
        if graph_id is None:
            return await self._repository.get_student_class_progress(actor, course_id)
        return await self._repository.get_student_class_progress(actor, course_id, graph_id)


class GetStudentClassProgressByCode:
    """The class page is addressed by its code; resolving it here saves the browser a round trip."""

    def __init__(
        self, *, classes: ClassRosterRepository, progress: GetStudentClassProgress
    ) -> None:
        self._classes = classes
        self._progress = progress

    async def for_mentions(
        self, actor: AuthenticatedActor, course_code: str, graph_id: UUID | None = None
    ) -> StudentClassProgress:
        """The chat only accepts enrolled classes. Skip colouring for the title catalog."""
        for course in await self._classes.get_student_classes(actor):
            if course.course_code.lower() == course_code.lower():
                return await self._progress.load(actor, course.course_id, graph_id)
        raise TutorNotFound()

    async def execute(
        self, actor: AuthenticatedActor, course_code: str, graph_id: UUID | None = None
    ) -> ClassProgress:
        # Codes are unique within an institution regardless of case, so one class matches. An outside
        # student's graded papers of a class they are not on are read the same way (SA22).
        wanted = course_code.lower()
        for classes in (
            self._classes.get_student_classes,
            self._classes.get_student_result_classes,
        ):
            for course in await classes(actor):
                if course.course_code.lower() == wanted:
                    return await self._progress.execute(actor, course.course_id, graph_id)
        raise TutorNotFound()


class GetStudentClassTopicContent:
    """Topic text is read only when a topic is opened, so it stays out of the progress payload."""

    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self, actor: AuthenticatedActor, course_id: UUID, graph_id: UUID | None = None
    ) -> tuple[Topic, ...]:
        progress = (
            await self._repository.get_student_class_progress(actor, course_id)
            if graph_id is None
            else await self._repository.get_student_class_progress(actor, course_id, graph_id)
        )
        return progress.graph.topics


class GetClassStudentProgress:
    def __init__(self, repository: TutorProgressRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        student_number: str,
        graph_id: UUID | None = None,
    ) -> ClassProgress:
        return colour_progress(
            await self._repository.get_class_student_progress(actor, course_id, student_number)
            if graph_id is None
            else await self._repository.get_class_student_progress(
                actor, course_id, student_number, graph_id
            )
        )


class GetStudentClassesOverview:
    def __init__(
        self,
        *,
        classes: ClassRosterRepository,
        progress: TutorProgressRepository,
    ) -> None:
        self._classes = classes
        self._progress = progress

    async def execute(self, actor: AuthenticatedActor) -> tuple[StudentClassOverview, ...]:
        classes = await self._classes.get_student_classes(actor)
        summaries = await asyncio.gather(
            *(self._summary(actor, course.course_id) for course in classes)
        )
        return tuple(
            StudentClassOverview(course=course, progress=summary)
            for course, summary in zip(classes, summaries, strict=True)
        )

    async def _summary(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
    ) -> ClassProgressSummary | None:
        try:
            progress = colour_progress(
                await self._progress.get_student_class_progress(actor, course_id)
            )
        except (TutorNotFound, TutorUnavailable):
            return None
        return progress_summary(progress)


class GetStudentClassSourceFile:
    async def preview(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
        reference_id: UUID | None,
    ) -> tuple[Source, Reference]:
        return await self._repository.get_student_class_source_preview(
            actor, course_id, source_id, reference_id
        )

    def __init__(
        self,
        *,
        clock: Clock,
        repository: TutorProgressRepository,
        object_storage: KnowledgeGraphObjectStorage,
        presigned_download_ttl_seconds: int,
    ) -> None:
        if not 1 <= presigned_download_ttl_seconds <= 3600:
            raise ValueError("presigned_download_ttl_seconds is invalid")
        self._clock = clock
        self._repository = repository
        self._object_storage = object_storage
        self._ttl = presigned_download_ttl_seconds

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
    ) -> KnowledgeGraphSourceFile:
        locator = await self._repository.get_student_class_source_file_locator(
            actor,
            course_id,
            source_id,
        )
        grant = await self._object_storage.create_presigned_get(
            KnowledgeGraphPresignedGetPlan(
                resource_id=locator.source_id,
                object_key_ref=locator.object_key_ref,
                version_ref=locator.version_ref,
                filename=locator.original_filename or str(locator.source_id),
                media_type=locator.media_type,
                expires_at=self._clock.now() + timedelta(seconds=self._ttl),
            )
        )
        return KnowledgeGraphSourceFile(
            source_id=source_id,
            media_type=locator.media_type,
            grant=grant,
        )

    async def text(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        source_id: UUID,
    ) -> KnowledgeGraphSourceText:
        """A short-lived link to the source's extracted text, which the viewer shows for a file
        it cannot draw (a PowerPoint or Word original)."""

        locator = await self._repository.get_student_class_source_text_locator(
            actor,
            course_id,
            source_id,
        )
        grant = await self._object_storage.create_presigned_get(
            KnowledgeGraphPresignedGetPlan(
                resource_id=locator.source_id,
                object_key_ref=locator.object_key_ref,
                version_ref=locator.version_ref,
                filename=f"{locator.source_id}.txt",
                media_type=SOURCE_TEXT_MEDIA_TYPE,
                expires_at=self._clock.now() + timedelta(seconds=self._ttl),
            )
        )
        return KnowledgeGraphSourceText(source_id=source_id, grant=grant)


class CreateConversation(TutorMutation):
    async def execute(self, command: CreateConversationCommand) -> Conversation:
        await self._authorize(command)
        return await self._repository.create_conversation(
            command.actor,
            command.course_ids,
            command.title,
        )


class ListConversations:
    def __init__(self, repository: TutorStorageRepository, *, chat_token_cap: int) -> None:
        self._repository = repository
        self._chat_token_cap = chat_token_cap

    async def execute(self, actor: AuthenticatedActor) -> tuple[Conversation, ...]:
        return tuple(
            _with_chat_full(item, self._chat_token_cap)
            for item in await self._repository.list_conversations(actor)
        )


class GetConversation:
    def __init__(
        self,
        repository: TutorStorageRepository,
        *,
        usage: ResolveTutorUsage,
        chat_token_cap: int,
    ) -> None:
        self._repository = repository
        self._usage = usage
        self._chat_token_cap = chat_token_cap

    async def execute(self, actor: AuthenticatedActor, conversation_id: UUID) -> Conversation:
        conversation = _with_chat_full(
            await self._repository.get_conversation(actor, conversation_id),
            self._chat_token_cap,
        )
        if conversation.status != "active" or conversation.chat_full or not conversation.classes:
            return conversation
        return replace(
            conversation,
            usage_blocked_until=await self._usage.blocked_until(
                actor,
                tuple(item.course_id for item in conversation.classes),
                self._repository,
            ),
        )


def _with_chat_full(conversation: Conversation, chat_token_cap: int) -> Conversation:
    return replace(conversation, chat_full=conversation.reached(chat_token_cap))


class DeleteConversation(TutorMutation):
    async def execute(self, command: DeleteConversationCommand) -> None:
        await self._authorize(command)
        await self._repository.delete_conversation(command.actor, command.conversation_id)


class ListStudyPlans:
    def __init__(self, repository: TutorStorageRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        scope_course_ids: tuple[UUID, ...] | None = None,
    ) -> tuple[StudyPlan, ...]:
        return await self._repository.list_study_plans(actor, scope_course_ids)


class ListClassStudentPlans:
    def __init__(self, repository: TutorStorageRepository) -> None:
        self._repository = repository

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_id: UUID,
        student_number: str,
    ) -> tuple[StudyPlan, ...]:
        return await self._repository.list_class_student_plans(actor, course_id, student_number)


class SetStudyPlanStepStatus(TutorMutation):
    async def execute(self, command: SetStudyPlanStepStatusCommand) -> StudyPlan:
        await self._authorize(command)
        return await self._repository.set_study_plan_step_status(
            command.actor,
            command.plan_id,
            command.ordinal,
            command.status,
        )


class PickPracticeOption(TutorMutation):
    async def execute(self, command: PickPracticeOptionCommand) -> PracticePick:
        """Save the student's first pick on a practice question; a later pick gets the first one back."""

        await self._authorize(command)
        return await self._repository.pick_practice_option(
            command.actor,
            command.conversation_id,
            command.message_id,
            command.artifact_id,
            command.choice,
        )


class RateReply(TutorMutation):
    async def execute(self, command: RateReplyCommand) -> None:
        """Set or clear the student's thumbs rating of a reply in their own chat."""

        await self._authorize(command)
        if command.actor.impersonation:
            # An admin looking through a student's eyes does not rate for the student.
            return
        await self._repository.rate_reply(
            command.actor, command.conversation_id, command.message_id, command.rating
        )


# Events older than this or later than now (after the clock correction) are dropped, not refused.
_UI_EVENT_MAX_AGE = timedelta(days=1)
_UI_EVENT_MAX_LEAD = timedelta(minutes=1)


class RecordUiEvents(TutorMutation):
    async def execute(self, command: RecordUiEventsCommand) -> int:
        """Keep a batch of the student's interface events; returns how many were kept."""

        await self._authorize(command)
        if command.actor.impersonation:
            # An admin looking through a student's eyes is not the student's behaviour.
            return 0
        now = self._clock.now()
        offset = now - command.sent_at
        events = tuple(
            replace(event, occurred_at=event.occurred_at + offset)
            for event in command.events
            if now - _UI_EVENT_MAX_AGE <= event.occurred_at + offset <= now + _UI_EVENT_MAX_LEAD
        )
        if not events:
            return 0
        return await self._repository.record_ui_events(command.actor, command.view_id, events)


class DeleteStudyPlans(TutorMutation):
    async def execute(self, command: DeleteStudyPlansCommand) -> tuple[UUID, ...]:
        """Delete the student's own plans after they confirmed it; a plan they cannot see is not found."""

        await self._authorize(command)
        plans = {plan.id: plan for plan in await self._repository.list_study_plans(command.actor)}
        if not command.plan_ids or any(plan_id not in plans for plan_id in command.plan_ids):
            raise TutorNotFound()
        course_ids = dict.fromkeys(
            course_id for plan_id in command.plan_ids for course_id in plans[plan_id].course_ids
        )
        return await self._repository.delete_study_plans(
            command.actor,
            plan_ids=command.plan_ids,
            scope_course_ids=tuple(course_ids),
        )


class GetClassSettings:
    def __init__(self, repository: TutorStorageRepository, *, policy: TutorPolicy) -> None:
        self._repository = repository
        self._policy = policy

    async def execute(self, actor: AuthenticatedActor, course_id: UUID) -> ClassTutorSettings:
        return _class_tutor_settings(
            await self._repository.get_class_settings(actor, course_id), self._policy
        )


class SetClassSettings(TutorMutation):
    def __init__(
        self,
        *,
        clock: Clock,
        csrf: CsrfVerifier,
        session_gate: SessionGate,
        repository: TutorStorageRepository,
        policy: TutorPolicy,
    ) -> None:
        super().__init__(
            clock=clock,
            csrf=csrf,
            session_gate=session_gate,
            repository=repository,
        )
        self._policy = policy

    async def execute(self, command: SetClassSettingsCommand) -> ClassTutorSettings:
        await self._authorize(command)
        _validate_settings(command.settings, self._policy)
        return _class_tutor_settings(
            await self._repository.set_class_settings(
                command.actor, command.course_id, command.settings
            ),
            self._policy,
        )


class ResetClassSettings(TutorMutation):
    def __init__(
        self,
        *,
        clock: Clock,
        csrf: CsrfVerifier,
        session_gate: SessionGate,
        repository: TutorStorageRepository,
        policy: TutorPolicy,
    ) -> None:
        super().__init__(
            clock=clock,
            csrf=csrf,
            session_gate=session_gate,
            repository=repository,
        )
        self._policy = policy

    async def execute(self, command: ResetClassSettingsCommand) -> ClassTutorSettings:
        await self._authorize(command)
        return _class_tutor_settings(
            await self._repository.reset_class_settings(command.actor, command.course_id),
            self._policy,
        )


class ResetClassUsage(TutorMutation):
    """Refill every student's weekly Tutor limit in a class now; the week still ends on Monday."""

    async def execute(self, command: ResetClassUsageCommand) -> datetime:
        await self._authorize(command)
        return await self._repository.reset_class_usage(command.actor, command.course_id)


class ListClassStudents:
    """Each enrolled student's progress and this week's Tutor use, for course staff."""

    def __init__(
        self,
        *,
        clock: Clock,
        progress: TutorProgressRepository,
        storage: TutorStorageRepository,
        policy: TutorPolicy,
        usage_timezone: str,
    ) -> None:
        self._clock = clock
        self._progress = progress
        self._storage = storage
        self._policy = policy
        self._timezone = ZoneInfo(usage_timezone)

    async def execute(self, actor: AuthenticatedActor, course_id: UUID) -> ClassStudentsOverview:
        windows = usage_windows(self._clock.now(), self._timezone)
        records, saved = await asyncio.gather(
            self._progress.list_class_students(actor, course_id, windows.week_start),
            self._storage.get_class_settings(actor, course_id),
        )
        settings = _usable_settings(saved.saved, self._policy)
        return ClassStudentsOverview(
            course_id=records.course_id,
            current_role=records.current_role,
            settings=settings,
            students=tuple(
                _student_overview(records, record, windows) for record in records.students
            ),
            usage_reset_at=(
                saved.usage_reset_at
                if saved.usage_reset_at is not None and saved.usage_reset_at >= windows.week_start
                else None
            ),
        )


class ResolveTutorUsage:
    """Resolve the active student's settings and enforce their limits before a Tutor turn."""

    def __init__(
        self,
        *,
        clock: Clock,
        policy: TutorPolicy,
        usage_timezone: str,
    ) -> None:
        self._clock = clock
        self._policy = policy
        self._timezone = ZoneInfo(usage_timezone)

    async def execute(
        self,
        actor: AuthenticatedActor,
        course_ids: tuple[UUID, ...],
        repository: TutorStorageRepository,
    ) -> TutorTurnBudget:
        windows = usage_windows(self._clock.now(), self._timezone)
        saved, used, minute_requests = await asyncio.gather(
            repository.get_student_class_settings(actor, course_ids),
            repository.get_class_usage(actor, course_ids, windows.week_start),
            repository.get_request_usage_since(actor, windows.minute_start),
        )
        model, effort = resolve_settings(self._policy, saved)
        class_limits = class_weekly_limits(self._policy, course_ids, saved)
        used_by_class = {item.course_id: item.tokens for item in used}
        remaining = weekly_remaining(class_limits, used_by_class)
        _enforce(
            remaining,
            "You have used this week's Tutor budget for this chat's classes; it resets on Monday",
            windows.week_end,
            windows.now,
        )
        if self._policy.requests_per_minute is not None:
            _enforce(
                self._policy.requests_per_minute - minute_requests.count,
                "Too many messages; wait a moment before sending another",
                (minute_requests.oldest_at or windows.now) + timedelta(minutes=1),
                windows.now,
            )
        return TutorTurnBudget(
            model=model,
            reasoning_effort=effort,
            remaining_tokens=remaining,
            week_start=windows.week_start,
            class_limits=class_limits,
        )

    async def blocked_until(
        self,
        actor: AuthenticatedActor,
        course_ids: tuple[UUID, ...],
        repository: TutorStorageRepository,
    ) -> datetime | None:
        """When a limit stops admitting turns in a chat of these classes, the time it frees."""

        try:
            await self.execute(actor, course_ids, repository)
        except UsageLimitExceeded as error:
            return self._clock.now() + timedelta(seconds=error.retry_after_seconds or 0)
        return None


class GetTutorUsage:
    """The signed-in student's weekly Tutor limit and use in each of their classes."""

    def __init__(
        self,
        *,
        clock: Clock,
        classes: ClassRosterRepository,
        storage: TutorStorageRepository,
        policy: TutorPolicy,
        usage_timezone: str,
    ) -> None:
        self._clock = clock
        self._classes = classes
        self._storage = storage
        self._policy = policy
        self._timezone = ZoneInfo(usage_timezone)

    async def execute(self, actor: AuthenticatedActor) -> tuple[StudentClassUsage, ...]:
        classes = await self._classes.get_student_classes(actor)
        if not classes:
            return ()
        windows = usage_windows(self._clock.now(), self._timezone)
        course_ids = tuple(course.course_id for course in classes)
        saved, used = await asyncio.gather(
            self._storage.get_student_class_settings(actor, course_ids),
            self._storage.get_class_usage(actor, course_ids, windows.week_start),
        )
        limits = dict(class_weekly_limits(self._policy, course_ids, saved))
        used_by_class = {item.course_id: item.tokens for item in used}
        return tuple(
            StudentClassUsage(
                course_id=course.course_id,
                course_code=course.course_code,
                title=course.title,
                tokens_per_week=limits[course.course_id],
                tokens_used=int(used_by_class.get(course.course_id, Decimal(0))),
                resets_at=windows.week_end,
            )
            for course in classes
        )


@dataclass(frozen=True, slots=True)
class UsageWindows:
    """The rolling minute and the local day and week, starting Monday, that limits count over."""

    now: datetime
    minute_start: datetime
    day_start: datetime
    day_end: datetime
    week_start: datetime
    week_end: datetime


def usage_windows(now: datetime, timezone: ZoneInfo) -> UsageWindows:
    if now.tzinfo is None:
        raise ValueError("clock must return an aware datetime")
    local_now = now.astimezone(timezone)
    day = datetime.combine(local_now.date(), time.min, tzinfo=timezone)
    week = day - timedelta(days=local_now.weekday())
    return UsageWindows(
        now=now,
        minute_start=now - timedelta(minutes=1),
        day_start=day.astimezone(UTC),
        day_end=(day + timedelta(days=1)).astimezone(UTC),
        week_start=week.astimezone(UTC),
        week_end=(week + timedelta(days=7)).astimezone(UTC),
    )


def resolve_settings(
    policy: TutorPolicy, saved: tuple[ClassSettings, ...]
) -> tuple[str, ReasoningEffort]:
    """The classes' model and effort when they agree, otherwise the server default's."""

    chosen = [_usable_settings(item.saved, policy) for item in saved] or [policy.defaults]
    runs = {(item.model, item.reasoning_effort) for item in chosen}
    return (
        runs.pop() if len(runs) == 1 else (policy.defaults.model, policy.defaults.reasoning_effort)
    )


def class_weekly_limits(
    policy: TutorPolicy, course_ids: tuple[UUID, ...], saved: tuple[ClassSettings, ...]
) -> tuple[tuple[UUID, int | None], ...]:
    """Each class's weekly limit in anchor tokens; a class without saved settings has the default."""

    by_class = {item.course_id: item.saved for item in saved}
    return tuple(
        (
            course_id,
            (by_class.get(course_id) or policy.defaults).tokens_per_week,
        )
        for course_id in course_ids
    )


def weekly_remaining(
    class_limits: tuple[tuple[UUID, int | None], ...], used: dict[UUID, Decimal]
) -> int | None:
    """What the classes have left this week together; None when one of them is unlimited."""

    if any(limit is None for _, limit in class_limits):
        return None
    return sum(
        max(0, limit - int(used.get(course_id, Decimal(0))))
        for course_id, limit in class_limits
        if limit is not None
    )


def _usable_settings(saved: TutorSettings | None, policy: TutorPolicy) -> TutorSettings:
    """Saved settings whose model the server no longer offers run on the default model and effort."""

    if saved is None:
        return policy.defaults
    if policy.model(saved.model) is not None and saved.reasoning_effort in REASONING_EFFORTS:
        return saved
    return TutorSettings(
        model=policy.defaults.model,
        reasoning_effort=policy.defaults.reasoning_effort,
        tokens_per_week=saved.tokens_per_week,
    )


def _validate_settings(settings: TutorSettings, policy: TutorPolicy) -> None:
    if policy.model(settings.model) is None:
        raise TutorInvalid("Pick one of the offered models.")
    if settings.reasoning_effort not in REASONING_EFFORTS:
        raise TutorInvalid("Pick one of the offered reasoning efforts.")
    if settings.tokens_per_week is not None and settings.tokens_per_week < 0:
        raise TutorInvalid("The weekly limit cannot be negative.")


def _enforce(remaining: int | None, detail: str, frees_at: datetime, now: datetime) -> None:
    if remaining is not None and remaining <= 0:
        raise UsageLimitExceeded(
            detail,
            retry_after_seconds=max(1, math.ceil((frees_at - now).total_seconds())),
        )


def _charged_since(charges: Iterable[ClassCharge], start: datetime) -> int:
    """Anchor tokens charged since a time, summed exactly and rounded down once."""

    return int(sum((item.tokens for item in charges if item.created_at >= start), Decimal(0)))


def _student_overview(
    records: ClassStudentRecords,
    record: ClassStudentRecord,
    windows: UsageWindows,
) -> ClassStudentOverview:
    graph = record.graph or records.graph
    progress = (
        _summary(
            graph,
            colour_tree(
                {topic.id: topic.parent_id for topic in graph.topics},
                Rules.of(graph),
                record.evidence,
            ),
            record.graded_answers,
            record.last_graded_at,
        )
        if graph is not None and record.has_attempts
        else None
    )
    return ClassStudentOverview(
        student_number=record.student_number,
        display_name=record.display_name,
        on_class_list=record.on_class_list,
        has_results=record.has_results,
        email=record.email,
        outside=record.outside,
        progress=progress,
        tutor=(
            TutorActivity(
                tokens_today=_charged_since(record.token_charges, windows.day_start),
                tokens_this_week=_charged_since(record.token_charges, windows.week_start),
                messages_today=sum(1 for at in record.message_times if at >= windows.day_start),
                messages_this_week=len(record.message_times),
                last_message_at=record.last_message_at,
            )
            if record.signed_in
            else None
        ),
    )


def _class_tutor_settings(value: ClassSettings, policy: TutorPolicy) -> ClassTutorSettings:
    if value.current_role is None:
        raise ValueError("class settings must include the caller's course role")
    return ClassTutorSettings(
        course_id=value.course_id,
        current_role=value.current_role,
        saved=value.saved,
        defaults=policy.defaults,
        models=tuple(
            TutorModelOption(name=model.name, input_usd_per_million=model.prices.input)
            for model in policy.models
        ),
        reasoning_efforts=REASONING_EFFORTS,
        updated_at=value.updated_at,
        anchor_input_usd_per_million=policy.default_model.prices.input,
    )


def colour_progress(value: StudentClassProgress) -> ClassProgress:
    parents = {topic.id: topic.parent_id for topic in value.graph.topics}
    answers = [answer for attempt in value.attempts for answer in attempt.answers]
    return ClassProgress(
        course_id=value.course_id,
        course_code=value.course_code,
        title=value.title,
        student_number=value.student_number,
        graph=value.graph,
        attempts=value.attempts,
        colours=colour_tree(parents, Rules.of(value.graph), effective_evidence(answers)),
    )


def progress_summary(value: ClassProgress) -> ClassProgressSummary:
    latest = [
        answer for attempt in value.attempts for answer in attempt.answers if answer.is_latest
    ]
    return _summary(
        value.graph,
        value.colours,
        len(latest),
        max((answer.graded_at for answer in latest), default=None),
    )


def _summary(
    graph: ClassGraph,
    colours: Mapping[UUID, TopicColours],
    graded_answers: int,
    last_graded_at: datetime | None,
) -> ClassProgressSummary:
    leaves = [colours[topic.id].colour for topic in graph.topics if topic.is_leaf]
    root = next(topic.id for topic in graph.topics if topic.parent_id is None)
    return ClassProgressSummary(
        leaves=ColourCounts(
            blue=leaves.count(Colour.BLUE),
            red=leaves.count(Colour.RED),
            grey=leaves.count(Colour.GREY),
        ),
        course_levels=tuple(colours[root].levels.values()),
        graded_answers=graded_answers,
        last_graded_at=last_graded_at,
    )


__all__ = [
    "CreateConversation",
    "RateReply",
    "DeleteConversation",
    "DeleteStudyPlans",
    "GetClassSettings",
    "GetClassStudentProgress",
    "GetStudentClassProgress",
    "GetTutorUsage",
    "GetStudentClassProgressByCode",
    "GetStudentClassTopicContent",
    "GetStudentClassesOverview",
    "GetStudentClassSourceFile",
    "GetConversation",
    "ListConversations",
    "ListClassStudentPlans",
    "ListClassStudents",
    "ListStudyPlans",
    "ResetClassSettings",
    "ResetClassUsage",
    "ResolveTutorUsage",
    "PickPracticeOption",
    "SetStudyPlanStepStatus",
    "SetClassSettings",
    "UsageWindows",
    "colour_progress",
    "class_weekly_limits",
    "progress_summary",
    "resolve_settings",
    "usage_windows",
    "weekly_remaining",
]
