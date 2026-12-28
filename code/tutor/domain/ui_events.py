"""What a student does in the portal around the Tutor, recorded for evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import UUID

# attention: one span a page was visible, with how much of it had input. link_open: a link in a
# Tutor reply or card was opened. message_copy and message_quote: a message was copied or quoted.
UiEventKind = Literal["attention", "link_open", "message_copy", "message_quote"]


@dataclass(frozen=True, slots=True)
class UiEvent:
    kind: UiEventKind
    occurred_at: datetime
    conversation_id: UUID | None = None
    message_id: UUID | None = None
    detail: Mapping[str, object] = field(default_factory=dict)


__all__ = ["UiEvent", "UiEventKind"]
