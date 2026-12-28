"""The Tutor's own repositories and read tools, connected to the copy as the application login."""

from __future__ import annotations

from types import TracebackType
from uuid import UUID

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from application.tutor.course_knowledge import CourseKnowledge
from domain.auth import AuthenticatedActor
from infrastructure.database.postgres import (
    PostgresClassRosterRepository,
    PostgresTutorProgressRepository,
    PostgresTutorStorageRepository,
)
from infrastructure.knowledge_graph.passages import EnginePassageCutter
from tests.tutor.quality.env import APP_DSN
from tests.tutor.quality.objects import EvalObjectStorage


class CopyReader:
    """One pool to the copy; reads go through the same row security and functions as the API."""

    def __init__(self, *, fetch_objects: bool = True) -> None:
        self.pool = AsyncConnectionPool(
            conninfo=APP_DSN,
            min_size=1,
            max_size=4,
            kwargs={
                "autocommit": False,
                "row_factory": dict_row,
                "options": "-c timezone=UTC -c statement_timeout=60000",
            },
            open=False,
        )
        self.progress = PostgresTutorProgressRepository(self.pool)
        self.storage = PostgresTutorStorageRepository(self.pool)
        self.classes = PostgresClassRosterRepository(self.pool)
        self.objects = EvalObjectStorage(fetch=fetch_objects)
        self.passages = EnginePassageCutter()

    async def __aenter__(self) -> CopyReader:
        await self.pool.open()
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.pool.close()

    def knowledge(
        self, actor: AuthenticatedActor, course_ids_by_code: dict[str, UUID]
    ) -> CourseKnowledge:
        return CourseKnowledge(
            actor=actor,
            course_ids_by_code=course_ids_by_code,
            progress=self.progress,
            object_storage=self.objects,
            passages=self.passages,
        )
