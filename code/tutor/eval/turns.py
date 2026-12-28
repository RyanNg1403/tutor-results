"""Run real Tutor turns in the copy, to test the evaluation end to end.

The turn goes through the same use case as the API (SendTutorMessage, the LangChain runtime,
the Postgres repositories), so it saves its messages and trace in the copy exactly as the pilot
does. Only the browser checks are stubbed: the session gate and CSRF. Paid: each turn calls the
class's Tutor model.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

from pydantic import SecretStr

from application.common import RequestContext
from application.tutor import ResolveTutorUsage, SendTutorMessage
from application.tutor.dto import SendTutorMessageCommand
from domain.auth import AuthenticatedActor, LoginTelemetry
from domain.tutor import TUTOR_MODELS, TutorPolicy, TutorSettings, TutorTurnDone, TutorTurnError
from infrastructure.config import Settings
from infrastructure.security import UtcClock
from infrastructure.tutor import LangChainTutorRuntime
from tests.tutor.quality.env import REPOSITORY, api_key
from tests.tutor.quality.evalcopy import student_actor
from tests.tutor.quality.reader import CopyReader


def _default(name: str) -> object:
    return Settings.model_fields[name].default


def server_policy() -> TutorPolicy:
    """The server defaults, as Settings.tutor_policy() builds them on the pilot."""

    return TutorPolicy(
        defaults=TutorSettings(
            model=_default("tutor_model"),
            reasoning_effort=_default("tutor_reasoning_effort"),
            tokens_per_week=_default("tutor_tokens_per_week"),
        ),
        models=TUTOR_MODELS,
        requests_per_minute=_default("tutor_requests_per_minute"),
        max_tool_rounds=_default("tutor_max_tool_rounds"),
        chat_token_cap=_default("tutor_chat_token_cap"),
        reply_token_cap=_default("tutor_reply_token_cap"),
    )


@dataclass(frozen=True, slots=True)
class _Gate:
    """The session gate the API reads from Redis, answered from the actor itself."""

    actor: AuthenticatedActor

    async def get(self, session_id: UUID) -> object:
        actor = self.actor
        return SimpleNamespace(
            session_id=actor.session_id,
            user_id=actor.user_id,
            auth_version=actor.auth_version,
            csrf_digest=b"\0" * 32,
            is_active=lambda now: True,
        )


class _Csrf:
    def verify(self, **_: object) -> bool:
        return True


def _revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True, check=True
    ).stdout.strip()


async def run_turns(
    user_id: UUID, class_code: str, messages: list[str], conversation_id: UUID | None = None
) -> tuple[UUID, list[datetime]]:
    """Send ``messages`` one after another in one chat; returns the chat and when each began."""

    actor = student_actor(user_id)
    policy = server_policy()
    clock = UtcClock()
    settings = SimpleNamespace(
        ai_openai_api_key=SecretStr(api_key()),
        source_revision=_revision(),
        tutor_turn_timeout_seconds=_default("tutor_turn_timeout_seconds"),
    )
    started: list[datetime] = []
    async with CopyReader() as copy:
        if conversation_id is None:
            enrolled = {
                item.course_code: item.course_id
                for item in await copy.classes.get_student_classes(actor)
            }
            if class_code not in enrolled:
                raise LookupError(f"The student is not enrolled in {class_code}")
            conversation = await copy.storage.create_conversation(
                actor, (enrolled[class_code],), "New tutoring session"
            )
            conversation_id = conversation.id
        service = SendTutorMessage(
            runtime=LangChainTutorRuntime(settings, copy.storage, policy),  # type: ignore[arg-type]
            usage=ResolveTutorUsage(
                clock=clock, policy=policy, usage_timezone=_default("tutor_usage_timezone")
            ),
            classes=copy.classes,
            progress=copy.progress,
            object_storage=copy.objects,
            passages=copy.passages,
            clock=clock,
            csrf=_Csrf(),
            session_gate=_Gate(actor),  # type: ignore[arg-type]
            repository=copy.storage,
            chat_token_cap=policy.chat_token_cap,
        )
        for text in messages:
            started.append(clock.now())
            handle = await service.begin(
                SendTutorMessageCommand(
                    actor=actor,
                    csrf_cookie=None,
                    csrf_header=None,
                    origin=None,
                    request=RequestContext(
                        request_id=uuid4(),
                        correlation_id=None,
                        telemetry=LoginTelemetry(source_ip=None, user_agent_digest=None),
                    ),
                    conversation_id=conversation_id,
                    content=text,
                )
            )
            async for event in service.stream(handle):
                if isinstance(event, TutorTurnError):
                    raise RuntimeError(f"The turn failed: {event.detail}")
                if isinstance(event, TutorTurnDone):
                    print(f"turn done: {len(event.assistant_message.content)} characters")
    return conversation_id, started
