"""Persist one Tutor message turn around a rebuilt, scoped agent runtime."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Iterator
from datetime import datetime
from uuid import UUID

from application.auth.ports import Clock, CsrfVerifier, SessionGate
from application.class_roster.ports import ClassRosterRepository
from application.knowledge_graph.ports import KnowledgeGraphObjectStorage
from application.tutor.attachments import (
    AttachmentReader,
    TutorAttachmentSupport,
    read_attachment_bytes,
)
from application.tutor.course_knowledge import CourseKnowledge, reply_language
from application.tutor.link_guard import SAVED_HANDLES, expand_handles
from application.tutor.dto import SendTutorMessageCommand, TurnAttachment, TutorTurnContext
from application.tutor.mentions import resolve_mentions
from application.tutor.mutation import TutorMutation
from application.tutor.ports import (
    CitedPassageCutter,
    TutorAgentRuntime,
    TutorExamGate,
    TutorProgressRepository,
    TutorStorageRepository,
)
from application.tutor.use_cases import ResolveTutorUsage
from domain.tutor import (
    Conversation,
    RuntimeDelta,
    RuntimeFinal,
    RuntimeReset,
    RuntimeStatus,
    TutorAttachmentRejected,
    TutorChatFull,
    TutorExamInProgress,
    TutorInvalid,
    TutorNotFound,
    TutorTurnDone,
    TutorTurnError,
    TurnEvent,
    TurnOutcome,
    TurnTrace,
)

logger = logging.getLogger(__name__)

_DEFAULT_TITLE = "New tutoring session"
# A running turn re-checks the exam gate at each agent step, and at least this often while text streams.
_EXAM_GATE_INTERVAL_SECONDS = 10.0
# Stored when an exam paused the turn before any reply text; the interface shows its own notice instead.
_PAUSED_PLACEHOLDER = "…"
_PRIVATE_USE_MARKUP = re.compile("\ue200[^\ue201]*\ue201|[\ue200-\ue2ff]")


class SendTutorMessage(TutorMutation):
    """Authorize, budget, persist, stream, and finish one student Tutor turn."""

    def __init__(
        self,
        *,
        runtime: TutorAgentRuntime,
        usage: ResolveTutorUsage,
        classes: ClassRosterRepository,
        progress: TutorProgressRepository,
        object_storage: KnowledgeGraphObjectStorage,
        passages: CitedPassageCutter,
        clock: Clock,
        csrf: CsrfVerifier,
        session_gate: SessionGate,
        repository: TutorStorageRepository,
        chat_token_cap: int,
        exam_gate: TutorExamGate | None = None,
        attachments: TutorAttachmentSupport | None = None,
    ) -> None:
        super().__init__(
            clock=clock,
            csrf=csrf,
            session_gate=session_gate,
            repository=repository,
        )
        self._runtime = runtime
        self._usage = usage
        self._classes = classes
        self._progress = progress
        self._object_storage = object_storage
        self._passages = passages
        self._exam_gate = exam_gate
        self._chat_token_cap = chat_token_cap
        self._attachments = attachments

    async def begin(self, command: SendTutorMessageCommand) -> TutorTurnContext:
        """Save the student message before work begins, after CSRF and usage checks."""

        await self._authorize(command)
        conversation = await self._repository.get_conversation(
            command.actor, command.conversation_id
        )
        if conversation.reached(self._chat_token_cap):
            raise TutorChatFull()
        if command.quote_source and not any(
            str(message.id) == command.quote_source.get("message_id")
            for message in conversation.messages
        ):
            raise TutorInvalid("The quoted message is not in this conversation.")
        course_ids = tuple(item.course_id for item in conversation.classes)
        if not course_ids:
            raise TutorInvalid("The conversation has no selected classes.")
        enrolled = {
            item.course_id for item in await self._classes.get_student_classes(command.actor)
        }
        if not set(course_ids) <= enrolled:
            raise TutorInvalid(
                "You are no longer enrolled in this conversation's classes; start a new one"
            )
        if self._exam_gate is not None and await self._exam_gate.blocks(command.actor, course_ids):
            raise TutorExamInProgress()
        knowledge = None
        evidence = ()
        artifacts = command.mentions
        if command.mentions:
            classes = {item.course_code: item.course_id for item in conversation.classes}
            knowledge = CourseKnowledge(
                actor=command.actor,
                course_ids_by_code=classes,
                progress=self._progress,
                object_storage=self._object_storage,
                passages=self._passages,
                language=reply_language(command.content),
                earlier_turns=_earlier_turns(conversation),
            )
            plans = (
                await self._repository.list_study_plans(command.actor, course_ids)
                if any(item["target"] == "plan" for item in command.mentions)
                else ()
            )
            evidence = await resolve_mentions(
                knowledge, command.content, command.mentions, classes, plans
            )
        if command.quote_source:
            artifacts = ({"kind": "quote_source", **command.quote_source}, *artifacts)
        attached = await self._turn_attachments(command)
        artifacts = (*artifacts, *(item.attachment.artifact() for item in attached))
        async with self._repository.turn_admission(command.actor) as admission:
            budget = await self._usage.execute(command.actor, course_ids, admission)
            user_message = await admission.append_message(
                command.actor,
                command.conversation_id,
                "user",
                command.content,
                artifacts,
            )
        return TutorTurnContext(
            actor=command.actor,
            conversation=conversation,
            user_message=user_message,
            content=command.content,
            model=budget.model,
            reasoning_effort=budget.reasoning_effort,
            budget_tokens=budget.remaining_tokens,
            week_start=budget.week_start,
            class_limits=budget.class_limits,
            knowledge=knowledge,
            mention_evidence=evidence,
            attachments=attached,
            attachment_reader=self._attachment_reader(command),
        )

    async def _turn_attachments(self, command: SendTutorMessageCommand) -> tuple[TurnAttachment, ...]:
        """The message's attachments within its limits, each image with its stored bytes."""

        ids = tuple(dict.fromkeys(command.attachment_ids))
        if not ids:
            return ()
        support = self._attachments
        if support is None:
            raise TutorInvalid("Attachments are turned off.")
        found = await self._repository.get_attachments(command.actor, command.conversation_id, ids)
        pdfs = sum(item.is_pdf for item in found)
        if len(found) - pdfs > support.limits.max_images:
            raise TutorAttachmentRejected(
                "too_many_images", f"A message may carry at most {support.limits.max_images} images."
            )
        if pdfs > support.limits.max_pdfs:
            raise TutorAttachmentRejected(
                "too_many_pdfs", f"A message may carry at most {support.limits.max_pdfs} PDF files."
            )
        images = await asyncio.gather(
            *(
                read_attachment_bytes(support.objects, item, support.limits)
                for item in found
                if not item.is_pdf
            )
        )
        stored = iter(images)
        return tuple(
            TurnAttachment(item, None if item.is_pdf else next(stored)) for item in found
        )

    def _attachment_reader(self, command: SendTutorMessageCommand) -> AttachmentReader | None:
        support = self._attachments
        if support is None:
            return None
        return AttachmentReader(
            actor=command.actor,
            conversation_id=command.conversation_id,
            repository=self._repository,
            objects=support.objects,
            files=support.files,
            limits=support.limits,
        )

    async def stream(self, context: TutorTurnContext) -> AsyncIterator[TurnEvent]:
        """Yield runtime progress and persist the final reply before the done event."""

        knowledge = context.knowledge or CourseKnowledge(
            actor=context.actor,
            course_ids_by_code=context.course_ids_by_code,
            progress=self._progress,
            object_storage=self._object_storage,
            passages=self._passages,
            language=reply_language(context.content),
            earlier_turns=_earlier_turns(context.conversation),
        )
        title_task = (
            asyncio.ensure_future(self._runtime.suggest_title(context))
            if not context.conversation.messages and context.conversation.title == _DEFAULT_TITLE
            else None
        )
        reply: str | None = None
        artifacts: tuple[dict[str, object], ...] = ()
        chat_tokens: int | None = None
        turn_messages: tuple[dict[str, object], ...] = ()
        activity: list[dict[str, str]] = []
        interim_text = ""
        paused_until: datetime | None = None
        gate_checked = time.monotonic()
        trace = TurnTrace(started_at=self._clock.now())
        failure: TutorTurnError | None = None
        failed_as: TurnOutcome = "error"
        events = self._runtime.respond_stream(
            context,
            context.conversation.messages,
            knowledge,
            trace=trace,
        )
        try:
            async for event in events:
                if isinstance(event, (RuntimeStatus, RuntimeReset)) or (
                    time.monotonic() - gate_checked >= _EXAM_GATE_INTERVAL_SECONDS
                ):
                    gate_checked = time.monotonic()
                    paused_until = await self._exam_pause(context)
                    if paused_until is not None:
                        break
                if isinstance(event, RuntimeFinal):
                    reply = event.text
                    artifacts = event.artifacts
                    chat_tokens = event.chat_tokens
                    turn_messages = event.turn_messages
                else:
                    if isinstance(event, RuntimeDelta):
                        interim_text += event.text
                    elif isinstance(event, RuntimeReset):
                        if interim_text.strip():
                            activity.append(
                                {"kind": "text", "text": _without_private_use_markup(interim_text)}
                            )
                        interim_text = ""
                    elif isinstance(event, RuntimeStatus):
                        activity.append({"kind": "status", "text": event.label})
                    yield event
            if paused_until is not None:
                # An exam of the class began mid-turn: keep what was already shown and stop here.
                reply = interim_text if interim_text.strip() else _PAUSED_PLACEHOLDER
                artifacts = ({"kind": "exam_pause", "until": paused_until.isoformat()},)
                turn_messages = ()
            elif reply is None:
                raise RuntimeError("Tutor agent produced no reply")
        except TimeoutError:
            _cancel(title_task)
            failed_as = "timeout"
            failure = TutorTurnError("Tutor response timed out; your message was saved", status=504)
        except Exception:
            _cancel(title_task)
            logger.exception("Tutor turn failed for conversation %s", context.conversation.id)
            failure = TutorTurnError(
                "Tutor agent could not complete this turn; your message was saved", status=502
            )
        except BaseException:
            _cancel(title_task)
            raise
        finally:
            close = getattr(events, "aclose", None)
            if close is not None:
                await close()
        # What the short links in the trace's tool results and model text stand for.
        trace.inputs["links"] = knowledge.link_handles
        if failure is not None:
            # The runtime filled the trace up to the failure once its stream closed.
            await self._record_trace(context, trace, failed_as)
            yield failure
            return
        try:
            title = await _title_or_none(title_task)
            text = await _guarded(knowledge, _without_private_use_markup(reply), context)
            citations = knowledge.cited_in(text)
            activity = [
                {**entry, "text": await _guarded(knowledge, entry["text"], context)}
                if entry["kind"] == "text"
                else entry
                for entry in activity
            ]
            if activity:
                artifacts = (*artifacts, {"kind": "tutor_activity", "entries": activity})
            assistant = await self._repository.append_message(
                context.actor,
                context.conversation.id,
                "assistant",
                text,
                (*artifacts, *citations),
                title=title,
                turn_messages=_with_handles(turn_messages, knowledge.new_handles),
            )
        except TutorNotFound:
            yield TutorTurnError(
                "Conversation was deleted while the Tutor was responding",
                status=404,
            )
            return
        except Exception:
            logger.exception(
                "Tutor final message could not be persisted for conversation %s",
                context.conversation.id,
            )
            await self._record_trace(context, trace, "error")
            yield TutorTurnError(
                "Tutor reply could not be saved; your message was saved", status=502
            )
            return
        await self._record_trace(
            context,
            trace,
            "exam_pause" if paused_until is not None else _answered_outcome(artifacts),
            assistant.id,
        )
        chat_full = chat_tokens is not None and chat_tokens >= self._chat_token_cap
        yield TutorTurnDone(
            conversation_id=context.conversation.id,
            user_message=context.user_message,
            assistant_message=assistant,
            title=title if context.conversation.title == _DEFAULT_TITLE else None,
            chat_full=chat_full,
            usage_blocked_until=None if chat_full else await self._blocked_until(context),
        )

    async def _record_trace(
        self,
        context: TutorTurnContext,
        trace: TurnTrace,
        outcome: TurnOutcome,
        reply_id: UUID | None = None,
    ) -> None:
        """Keep the turn's evaluation trace; losing it never fails or delays the student's turn."""

        if not trace.model:
            # The runtime stopped before it sent anything to the model; there is nothing to replay.
            return
        try:
            await self._repository.record_turn_trace(
                context.actor,
                user_message_id=context.user_message.id,
                assistant_message_id=reply_id,
                outcome=outcome,
                trace=trace,
                finished_at=self._clock.now(),
            )
        except Exception:
            logger.exception(
                "Tutor turn trace could not be saved for conversation %s", context.conversation.id
            )

    async def _blocked_until(self, context: TutorTurnContext) -> datetime | None:
        """When this turn used up a limit, the time the next message is admitted."""

        try:
            return await self._usage.blocked_until(
                context.actor,
                tuple(item.course_id for item in context.conversation.classes),
                self._repository,
            )
        except Exception:
            # The reply is saved; without the check the next send is refused with the wait.
            logger.exception("Tutor usage check failed after the turn")
            return None

    async def _exam_pause(self, context: TutorTurnContext) -> datetime | None:
        """When a running exam now pauses one of the turn's classes, the latest time it ends."""

        if self._exam_gate is None:
            return None
        try:
            blocks = await self._exam_gate.blocks(
                context.actor, tuple(item.course_id for item in context.conversation.classes)
            )
        except Exception:
            # The start of the turn already checked; a failed re-check lets the turn finish.
            logger.exception("Tutor exam gate check failed mid-turn")
            return None
        return max((block.until for block in blocks), default=None)


def _earlier_turns(conversation: Conversation) -> Iterator[dict[str, object]]:
    """The saved model messages of the chat's earlier turns, in order."""

    return (item for message in conversation.messages for item in message.turn_messages)


def _with_handles(
    turn_messages: tuple[dict[str, object], ...], handles: dict[str, str]
) -> tuple[dict[str, object], ...]:
    """The turn's messages to save, with what its short links stand for beside the first one."""

    if not turn_messages or not handles:
        return turn_messages
    return ({**turn_messages[0], SAVED_HANDLES: handles}, *turn_messages[1:])


def _answered_outcome(artifacts: tuple[dict[str, object], ...]) -> TurnOutcome:
    """How a turn that saved a reply ended: normally, or stopped by the budget or input ceiling."""

    for artifact in artifacts:
        if artifact.get("kind") == "turn_stopped":
            return "context" if artifact.get("reason") == "context" else "budget"
    return "ok"


async def _guarded(knowledge: CourseKnowledge, text: str, context: TutorTurnContext) -> str:
    """Text to save, with its handles expanded and its links checked."""

    try:
        return await knowledge.guard_links(text)
    except Exception:
        # A failed check must not lose the reply; the links keep their addresses unchecked.
        logger.exception("Tutor link check failed for conversation %s", context.conversation.id)
        return expand_handles(text, knowledge.link_handles)


def _without_private_use_markup(text: str) -> str:
    return _PRIVATE_USE_MARKUP.sub("", text)


def _cancel(task: asyncio.Future[str] | None) -> None:
    if task is not None:
        task.cancel()


async def _title_or_none(task: asyncio.Future[str] | None) -> str | None:
    """A failed title keeps the default one; it never fails a student turn."""

    if task is None:
        return None
    try:
        return await task
    except Exception:
        logger.exception("Tutor conversation title generation failed")
        return None


__all__ = ["SendTutorMessage"]
