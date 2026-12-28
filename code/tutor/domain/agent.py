"""Pure Tutor turn events and per-turn write guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from domain.tutor.storage import TutorMessage


@dataclass(frozen=True, slots=True)
class RuntimeStatus:
    """The agent started a student-visible unit of work."""

    label: str


@dataclass(frozen=True, slots=True)
class RuntimeDelta:
    """One ordered piece of streamed reply text."""

    text: str


@dataclass(frozen=True, slots=True)
class RuntimeReset:
    """End an interim text segment because the agent started tool use."""


@dataclass(frozen=True, slots=True)
class RuntimeFinal:
    """The complete successful reply and any saved-plan artifacts."""

    text: str
    artifacts: tuple[dict[str, object], ...] = ()
    # Input tokens of the turn's first model request, when the provider reported them.
    chat_tokens: int | None = None
    # The student message as sent and the turn's tool calls and results, for later turns to replay.
    turn_messages: tuple[dict[str, object], ...] = ()


RuntimeEvent = RuntimeStatus | RuntimeDelta | RuntimeReset | RuntimeFinal


@dataclass(frozen=True, slots=True)
class TutorTurnDone:
    """The persisted user and assistant messages at the end of a turn."""

    conversation_id: UUID
    user_message: TutorMessage
    assistant_message: TutorMessage
    title: str | None = None
    # The chat reached its cap with this turn and takes no new messages.
    chat_full: bool = False
    # A usage limit now stops new messages in this chat until this time.
    usage_blocked_until: datetime | None = None


@dataclass(frozen=True, slots=True)
class TutorTurnError:
    """A runtime failure after the student message was durably saved."""

    detail: str
    status: int


TurnEvent = RuntimeStatus | RuntimeDelta | RuntimeReset | TutorTurnDone | TutorTurnError


# What one student message may change; the agent is rebuilt for every message,
# so these are per-turn limits.
TURN_WRITE_LIMITS = {
    "plan_creates": 2,
    "plan_updates": 3,
    "plan_deletes": 3,
    "step_marks": 6,
}


class GuardrailViolation(ValueError):
    """A write the Tutor must refuse and explain to the model."""

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(message)
        self.rule = rule


@dataclass
class WriteBudget:
    """Counts one turn's writes against ``TURN_WRITE_LIMITS``."""

    spent: dict[str, int] = field(default_factory=dict)

    def spend(self, kind: str, amount: int = 1) -> None:
        limit = TURN_WRITE_LIMITS[kind]
        remaining = limit - self.spent.get(kind, 0)
        if amount > remaining:
            what = kind.replace("_", " ")
            if remaining <= 0:
                advice = "None are left, so tell the student they can ask again in a new message."
            else:
                advice = (
                    f"Do at most {remaining} now, then tell the student they can ask again in a new message "
                    "for the rest."
                )
            raise GuardrailViolation(
                f"budget_{kind}",
                f"Write limit: at most {limit} {what} per student message and {remaining} left. {advice}",
            )
        self.spent[kind] = self.spent.get(kind, 0) + amount


__all__ = [
    "GuardrailViolation",
    "RuntimeDelta",
    "RuntimeEvent",
    "RuntimeFinal",
    "RuntimeReset",
    "RuntimeStatus",
    "TURN_WRITE_LIMITS",
    "TutorTurnDone",
    "TutorTurnError",
    "TurnEvent",
    "WriteBudget",
]
