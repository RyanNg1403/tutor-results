"""Object storage for the copy: pinned object versions read from the pilot's MinIO, cached locally.

The copy's rows name exact object versions, so a local mirror (which assigns new version ids)
cannot serve them. Each version is fetched once over ssh with the MinIO client inside the pilot
container and kept under var/tutor-eval/objects/, so later runs read only the cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import shlex
import subprocess
from pathlib import Path

from application.generation.dto.storage import ObjectKeyRef, ObjectVersionRef
from application.generation.errors import ObjectStorageOperationFailed
from infrastructure.storage.minio.object_metadata import reveal_object_key, reveal_version_id
from tests.tutor.quality.env import OBJECTS, PILOT_BUCKET, PILOT_HOST, PILOT_MINIO

_MC = "/opt/bitnami/minio-client/bin/mc"


def _fetch(key: str, version: str | None) -> bytes:
    version_flag = f" --version-id {shlex.quote(version)}" if version else ""
    # Quoted for the remote shells, so the credentials and port expand only inside the container.
    inner = (
        _MC + ' alias set ev "http://localhost:${MINIO_API_PORT_NUMBER:-9000}"'
        ' "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null'
        f" && {_MC} cat{version_flag} {shlex.quote(f'ev/{PILOT_BUCKET}/{key}')}"
    )
    remote = f"docker exec {PILOT_MINIO} sh -c {shlex.quote(inner)}"
    done = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", PILOT_HOST, remote], capture_output=True, timeout=120
    )
    if done.returncode != 0:
        raise ObjectStorageOperationFailed("read", retryable=False)
    return done.stdout


class EvalObjectStorage:
    """The read side of KnowledgeGraphObjectStorage, served from the local cache."""

    def __init__(self, root: Path = OBJECTS, *, fetch: bool = True) -> None:
        self._root = root
        self._fetch = fetch

    def _path(self, key: str, version: str | None) -> Path:
        name = hashlib.sha256(f"{key}\n{version or ''}".encode()).hexdigest()
        return self._root / name[:2] / name

    async def read_bytes(
        self,
        object_key_ref: ObjectKeyRef,
        *,
        version_ref: ObjectVersionRef,
        maximum_size_bytes: int,
    ) -> bytes:
        key = reveal_object_key(object_key_ref)
        version = reveal_version_id(version_ref)
        path = self._path(key, version)
        if not path.exists():
            if not self._fetch:
                raise ObjectStorageOperationFailed("read", retryable=False)
            data = await asyncio.to_thread(_fetch, key, version)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(path)
        if path.stat().st_size > maximum_size_bytes:
            raise ObjectStorageOperationFailed("read", retryable=False)
        return path.read_bytes()

    async def create_presigned_get(self, plan: object) -> object:
        raise NotImplementedError("The evaluation never hands out download links")
