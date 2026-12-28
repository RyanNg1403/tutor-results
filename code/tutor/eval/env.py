"""Where the evaluation keeps its local data, how it reaches the copy, and the OpenAI key."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from dotenv import dotenv_values

REPOSITORY = Path(__file__).resolve().parents[4]
EVAL_ROOT = REPOSITORY / "var" / "tutor-eval"
DUMPS = EVAL_ROOT / "dumps"
OBJECTS = EVAL_ROOT / "objects"
SET = EVAL_ROOT / "set"
RUNS = EVAL_ROOT / "runs"
EXCLUSIONS = EVAL_ROOT / "exclusions.json"

# The copy is a local container restored from a pilot dump; its passwords are local only.
COPY_CONTAINER = "tutor-eval-postgres"
COPY_IMAGE = "postgres:16.9-alpine"
COPY_PORT = 55440
COPY_VOLUME = "tutor-eval-pg"
COPY_ADMIN = "examforge_admin"
COPY_PASSWORD = "eval-local"
COPY_APP_LOGIN = "examforge_app_login"
ADMIN_DSN = f"postgresql://{COPY_ADMIN}:{COPY_PASSWORD}@127.0.0.1:{COPY_PORT}/examforge"
APP_DSN = f"postgresql://{COPY_APP_LOGIN}:{COPY_PASSWORD}@127.0.0.1:{COPY_PORT}/examforge"

# The pilot host, reached read-only over ssh.
PILOT_HOST = "mmlab"
PILOT_POSTGRES = "examforge-pilot-postgres-1"
PILOT_MINIO = "examforge-pilot-minio-1"
PILOT_BUCKET = "examforge"


@dataclass(frozen=True, slots=True)
class Exclusions:
    """Accounts and classes that are the evaluator's own tests, kept out of the set."""

    users: frozenset[UUID]
    staff_creators: frozenset[UUID]

    @classmethod
    def load(cls, path: Path = EXCLUSIONS) -> Exclusions:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; it lists the test accounts to leave out (see the runbook)"
            )
        raw = json.loads(path.read_text())
        return cls(
            users=frozenset(UUID(value) for value in raw.get("users", [])),
            staff_creators=frozenset(UUID(value) for value in raw.get("class_creators", [])),
        )


def api_key() -> str:
    """The developer OpenAI key, read without printing it."""

    key = os.environ.get("EXAMGEN_OPENAI_API_KEY") or dotenv_values(REPOSITORY / ".env").get(
        "EXAMGEN_OPENAI_API_KEY"
    )
    if not key:
        raise ValueError("EXAMGEN_OPENAI_API_KEY is required")
    return key
