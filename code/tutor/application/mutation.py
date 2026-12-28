"""Session and CSRF checks shared by the Tutor's student mutations."""

from __future__ import annotations

from application.auth.dto import AuthenticatedMutationCommand
from application.auth.ports import Clock, CsrfVerifier, SessionGate
from application.tutor.ports import TutorStorageRepository
from domain.auth.errors import CsrfRejected, SessionRejected


class TutorMutation:
    def __init__(
        self,
        *,
        clock: Clock,
        csrf: CsrfVerifier,
        session_gate: SessionGate,
        repository: TutorStorageRepository,
    ) -> None:
        self._clock = clock
        self._csrf = csrf
        self._session_gate = session_gate
        self._repository = repository

    async def _authorize(self, command: AuthenticatedMutationCommand) -> None:
        now = self._clock.now()
        gate = await self._session_gate.get(command.actor.session_id)
        if (
            gate is None
            or gate.session_id != command.actor.session_id
            or gate.user_id != command.actor.user_id
            or gate.auth_version != command.actor.auth_version
            or not gate.is_active(now)
        ):
            raise SessionRejected()
        if not self._csrf.verify(
            origin=command.origin,
            cookie=command.csrf_cookie,
            header=command.csrf_header,
            expected_digest=gate.csrf_digest,
        ):
            raise CsrfRejected()


__all__ = ["TutorMutation"]
