"""The evaluation record of one Tutor turn: what the model was sent and what its tools returned."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

# ok: a reply was saved. budget: the budget ran out and the reply came from what the tools had
# returned. context: the input ceiling stopped the turn. exam_pause: an exam of the class began
# mid-turn. timeout and error: no reply was saved.
TurnOutcome = Literal["ok", "budget", "context", "exam_pause", "timeout", "error"]
ANSWERED_OUTCOMES: frozenset[TurnOutcome] = frozenset({"ok", "budget", "context", "exam_pause"})


@dataclass(slots=True)
class TurnTrace:
    """Filled by the runtime while a turn runs, so it holds what happened even when the turn fails.

    `inputs` keeps the model inputs that are not stored elsewhere (the class context and plan
    digest as sent, and the visual summaries appended to earlier replies); `steps` keeps every
    model step and tool step in order, with tool arguments and full results.
    """

    started_at: datetime
    model: str = ""
    prompt_sha256: str = ""
    source_revision: str | None = None
    policy: dict[str, object] = field(default_factory=dict)
    inputs: dict[str, object] = field(default_factory=dict)
    steps: list[dict[str, object]] = field(default_factory=list)


__all__ = ["ANSWERED_OUTCOMES", "TurnOutcome", "TurnTrace"]
