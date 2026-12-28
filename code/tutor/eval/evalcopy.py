"""The run's copy of the pilot database: pull a dump, restore it locally, ready it for replays.

The pilot is only read: `pg_dump` and `pg_dumpall --roles-only` over ssh, passwords stripped.
The copy is a local container with local passwords. `setup` adds the replay functions
(database/replay/refill.sql), saves the versioned tables once, and lets the application login
connect, so the Tutor's own repositories read the copy as a student would.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from domain.auth import AuthenticatedActor
from tests.tutor.quality.env import (
    ADMIN_DSN,
    COPY_ADMIN,
    COPY_APP_LOGIN,
    COPY_CONTAINER,
    COPY_IMAGE,
    COPY_PASSWORD,
    COPY_PORT,
    COPY_VOLUME,
    DUMPS,
    PILOT_HOST,
    PILOT_POSTGRES,
    REPOSITORY,
)

REFILL_SQL = REPOSITORY / "database" / "replay" / "refill.sql"
# Marks the sessions this package creates, so they are never mistaken for real logins.
EVAL_DEVICE_LABEL = "tutor-eval"


def _run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(command, check=True, **kwargs)  # type: ignore[call-overload]


def pull() -> Path:
    """Dump the pilot database and its roles into var/tutor-eval/dumps/; returns the dump."""

    DUMPS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    roles = _run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            PILOT_HOST,
            f"docker exec {PILOT_POSTGRES} pg_dumpall -U {COPY_ADMIN} --roles-only",
        ],
        capture_output=True,
    ).stdout.decode()
    (DUMPS / "roles.sql").write_text(re.sub(r" PASSWORD '[^']*'", "", roles))
    dump = DUMPS / f"pilot-{stamp}.dump"
    with dump.open("wb") as out:
        _run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                PILOT_HOST,
                f"docker exec {PILOT_POSTGRES} pg_dump -U {COPY_ADMIN} -Fc examforge",
            ],
            stdout=out,
        )
    return dump


def latest_dump() -> Path:
    dumps = sorted(DUMPS.glob("pilot-*.dump"))
    if not dumps:
        raise FileNotFoundError("No dump in var/tutor-eval/dumps; run `pull` first")
    return dumps[-1]


def restore(dump: Path) -> None:
    """Replace the local copy with a fresh container restored from ``dump``."""

    subprocess.run(["docker", "rm", "-f", COPY_CONTAINER], capture_output=True)
    subprocess.run(["docker", "volume", "rm", COPY_VOLUME], capture_output=True)
    _run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            COPY_CONTAINER,
            "-e",
            f"POSTGRES_USER={COPY_ADMIN}",
            "-e",
            f"POSTGRES_PASSWORD={COPY_PASSWORD}",
            "-e",
            "POSTGRES_DB=postgres",
            "-p",
            f"127.0.0.1:{COPY_PORT}:5432",
            "-v",
            f"{COPY_VOLUME}:/var/lib/postgresql/data",
            COPY_IMAGE,
        ],
        capture_output=True,
    )
    for _ in range(60):
        ready = subprocess.run(
            ["docker", "exec", COPY_CONTAINER, "pg_isready", "-U", COPY_ADMIN, "-d", "postgres"],
            capture_output=True,
        )
        if ready.returncode == 0:
            break
        time.sleep(1)
    else:
        raise RuntimeError("The copy did not start")
    # The image's entrypoint restarts the server once after init; wait for the second start.
    time.sleep(3)
    with (DUMPS / "roles.sql").open("rb") as roles:
        # Roles that already exist in the fresh cluster (the admin) fail harmlessly.
        subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                COPY_CONTAINER,
                "psql",
                "-U",
                COPY_ADMIN,
                "-d",
                "postgres",
                "-q",
            ],
            stdin=roles,
            capture_output=True,
        )
    _run(
        [
            "docker",
            "exec",
            COPY_CONTAINER,
            "createdb",
            "-U",
            COPY_ADMIN,
            "-O",
            "examforge_owner",
            "examforge",
        ]
    )
    with dump.open("rb") as source:
        _run(
            [
                "docker",
                "exec",
                "-i",
                COPY_CONTAINER,
                "pg_restore",
                "-U",
                COPY_ADMIN,
                "-d",
                "examforge",
                "--exit-on-error",
            ],
            stdin=source,
        )


def setup() -> None:
    """Add the replay functions, save the versioned tables once, and open the app login."""

    with psycopg.connect(ADMIN_DSN, autocommit=True) as connection:
        has_schema = connection.execute(
            "SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname = 'replay'"
        ).fetchone()
        if has_schema is None:
            connection.execute(REFILL_SQL.read_text())
        prepared = connection.execute(
            "SELECT pg_catalog.to_regclass('replay.kg__attempts') IS NOT NULL"
        ).fetchone()
        if not (prepared and prepared[0]):
            connection.execute("SELECT replay.prepare()")
        connection.execute(
            sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                sql.Identifier(COPY_APP_LOGIN), sql.Literal(COPY_PASSWORD)
            )
        )


def refill(as_of: datetime) -> None:
    """Show the copy's versioned tables as they were at ``as_of``."""

    with psycopg.connect(ADMIN_DSN, autocommit=False) as connection:
        connection.execute("SELECT replay.refill(%s)", (as_of,))
        connection.commit()


def student_actor(user_id: UUID) -> AuthenticatedActor:
    """An actor with a live auth session in the copy, so the database authorises its reads.

    The session is inserted into the copy only, marked with its own device label, and reused.
    """

    now = datetime.now(UTC)
    with psycopg.connect(ADMIN_DSN, autocommit=True, row_factory=dict_row) as connection:
        user = connection.execute(
            """
            SELECT u.id, u.institution_id, u.auth_version, u.account_kind, g.id AS identity_id
            FROM auth.users AS u
            JOIN auth.google_identities AS g ON g.user_id = u.id
            WHERE u.id = %s AND u.status = 'active'
            ORDER BY g.last_seen_at DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()
        if user is None:
            raise LookupError(
                f"User {user_id} has no active account with a Google identity in the copy"
            )
        session = connection.execute(
            """
            SELECT id FROM auth.auth_sessions
            WHERE user_id = %s AND device_label = %s AND revoked_at IS NULL
              AND user_auth_version = %s AND idle_expires_at > %s
            ORDER BY created_at DESC LIMIT 1
            """,
            (user_id, EVAL_DEVICE_LABEL, user["auth_version"], now + timedelta(hours=1)),
        ).fetchone()
        session_id = session["id"] if session else uuid4()
        if session is None:
            connection.execute(
                """
                INSERT INTO auth.auth_sessions (
                    id, user_id, institution_id, google_identity_id, user_auth_version,
                    authenticated_at, created_at, last_seen_at, idle_expires_at,
                    absolute_expires_at, device_label, csrf_token_digest
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    session_id,
                    user_id,
                    user["institution_id"],
                    user["identity_id"],
                    user["auth_version"],
                    now,
                    now,
                    now,
                    now + timedelta(days=30),
                    now + timedelta(days=30),
                    EVAL_DEVICE_LABEL,
                    hashlib.sha256(session_id.bytes).digest(),
                ),
            )
    return AuthenticatedActor(
        user_id=user_id,
        session_id=session_id,
        auth_version=user["auth_version"],
        token_id=uuid4(),
        token_expires_at=now + timedelta(days=30),
        account_kind=user["account_kind"],
    )
