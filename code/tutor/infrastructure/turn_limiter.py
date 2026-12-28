"""In-process admission control for expensive student Tutor turns."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from uuid import UUID

from domain.auth import AuthenticatedActor

MAX_CONCURRENT_TUTOR_TURNS = 2


class ConcurrentTutorTurnLimiter:
    """Cap active Tutor turns for one student until their SSE stream closes.

    This deliberately lives in process memory, matching the Tutor's original
    guard. Deployments that run several API processes need a shared limiter
    behind the same application port.
    """

    def __init__(self, *, limit: int = MAX_CONCURRENT_TUTOR_TURNS) -> None:
        if limit < 1:
            raise ValueError("Tutor concurrent-turn limit must be positive")
        self._limit = limit
        self._active: defaultdict[UUID, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def acquire(self, actor: AuthenticatedActor) -> bool:
        """Reserve a turn slot, returning false when this student is at capacity."""

        async with self._lock:
            if self._active[actor.user_id] >= self._limit:
                return False
            self._active[actor.user_id] += 1
            return True

    async def release(self, actor: AuthenticatedActor) -> None:
        """Release a previously acquired slot after streaming completes or aborts."""

        async with self._lock:
            self._active[actor.user_id] -= 1
            if self._active[actor.user_id] <= 0:
                del self._active[actor.user_id]


__all__ = ["ConcurrentTutorTurnLimiter", "MAX_CONCURRENT_TUTOR_TURNS"]
