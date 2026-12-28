"""Files a student attaches to Tutor messages: upload, download, and the Tutor's reads.

An upload is checked by its first bytes, never its name. An image is re-encoded before it is stored;
a PDF is stored as uploaded once it opens and has few enough pages. Both go under the conversation's
own key prefix, which the database issues and checks again when it records the upload.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID, uuid4

from application.auth.dto import AuthenticatedMutationCommand
from application.auth.ports import Clock, CsrfVerifier, SessionGate
from application.generation.dto.storage import ImmutableObjectWrite, ObjectKeyRef, ObjectVersionRef
from application.tutor.course_knowledge import IMAGE_LIMIT, PASSAGE_CHAR_LIMIT
from application.tutor.mutation import TutorMutation
from application.tutor.ports import (
    TutorAttachmentFiles,
    TutorAttachmentObjects,
    TutorStorageRepository,
)
from application.tutor.tagged_source import read_window
from domain.auth import AuthenticatedActor, SecretValue
from domain.tutor import (
    ATTACHMENT_NAME_MAX,
    IMAGE_MEDIA_TYPES,
    PDF_MEDIA_TYPE,
    STORED_IMAGE_MEDIA_TYPE,
    AttachmentLimits,
    TutorAttachment,
    TutorAttachmentRejected,
    TutorForbidden,
    TutorInvalid,
    TutorNotFound,
)

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MARKER = re.compile(r"\[Hình (\d+)\]")


@dataclass(frozen=True, slots=True)
class UploadTutorAttachmentCommand(AuthenticatedMutationCommand):
    conversation_id: UUID
    file_name: str
    content: bytes


def clean_file_name(name: str) -> str:
    """The device's file name without control characters or a path, at most 255 characters."""

    base = re.split(r"[\\/]", name)[-1]
    cleaned = _CONTROL.sub("", base).strip()
    if len(cleaned) > ATTACHMENT_NAME_MAX:
        stem, dot, extension = cleaned.rpartition(".")
        keep = extension if dot and len(extension) <= 10 else ""
        cleaned = cleaned[: ATTACHMENT_NAME_MAX - len(keep) - 1].rstrip() + (
            "." + keep if keep else ""
        )
    return cleaned or "file"


class UploadTutorAttachment(TutorMutation):
    """Check one file, store it under the conversation's prefix and record it."""

    def __init__(
        self,
        *,
        clock: Clock,
        csrf: CsrfVerifier,
        session_gate: SessionGate,
        repository: TutorStorageRepository,
        objects: TutorAttachmentObjects,
        files: TutorAttachmentFiles,
        limits: AttachmentLimits,
    ) -> None:
        super().__init__(clock=clock, csrf=csrf, session_gate=session_gate, repository=repository)
        self._objects = objects
        self._files = files
        self._limits = limits

    @property
    def limits(self) -> AttachmentLimits:
        return self._limits

    async def execute(self, command: UploadTutorAttachmentCommand) -> TutorAttachment:
        await self._authorize(command)
        raw = command.content
        media_type = self._files.sniff_media_type(raw)
        if media_type not in (*IMAGE_MEDIA_TYPES, PDF_MEDIA_TYPE):
            raise TutorAttachmentRejected(
                "unsupported_type", "Only PNG, JPEG and WebP images and PDF files can be attached."
            )
        if len(raw) > self._limits.max_bytes(media_type):
            raise TutorAttachmentRejected("too_large", "The file is larger than allowed.")
        # Check the conversation before the work of decoding the file.
        prefix = await self._repository.attachment_prefix(command.actor, command.conversation_id)
        page_count: int | None = None
        if media_type == PDF_MEDIA_TYPE:
            page_count = await asyncio.to_thread(self._files.pdf_page_count, raw)
            if page_count > self._limits.max_pdf_pages:
                raise TutorAttachmentRejected(
                    "too_many_pages", f"A PDF may have at most {self._limits.max_pdf_pages} pages."
                )
            stored, stored_type = raw, PDF_MEDIA_TYPE
        else:
            stored = await asyncio.to_thread(self._files.normalize_image, raw)
            stored_type = STORED_IMAGE_MEDIA_TYPE
        digest = sha256(stored).digest()
        key = ObjectKeyRef(SecretValue(f"{prefix}{uuid4()}"))
        written = await self._objects.put_immutable(
            ImmutableObjectWrite(
                object_key_ref=key,
                content=stored,
                media_type=stored_type,
                sha256_digest=digest,
            )
        )
        try:
            return await self._repository.record_attachment(
                command.actor,
                command.conversation_id,
                object_key=key.reveal(),
                version_id=written.version_ref.reveal(),
                sha256=digest.hex(),
                media_type=stored_type,
                file_name=clean_file_name(command.file_name),
                size_bytes=len(stored),
                page_count=page_count,
            )
        except (TutorInvalid, TutorForbidden, TutorNotFound):
            # A concurrent upload may have taken the last slot. Only undo a confirmed
            # refusal: a lost database connection can also mean the insert committed.
            await self._objects.delete_object(key, version_ref=written.version_ref)
            raise


async def read_attachment_bytes(
    objects: TutorAttachmentObjects, attachment: TutorAttachment, limits: AttachmentLimits
) -> bytes:
    return await objects.read_bytes(
        ObjectKeyRef(SecretValue(attachment.object_key)),
        version_ref=ObjectVersionRef(SecretValue(attachment.version_id)),
        maximum_size_bytes=max(limits.max_bytes(attachment.media_type), attachment.size_bytes),
    )


class GetTutorAttachmentFile:
    """The stored file of one attachment, for the student who owns the conversation."""

    def __init__(
        self,
        *,
        repository: TutorStorageRepository,
        objects: TutorAttachmentObjects,
        limits: AttachmentLimits,
    ) -> None:
        self._repository = repository
        self._objects = objects
        self._limits = limits

    async def execute(
        self, actor: AuthenticatedActor, conversation_id: UUID, attachment_id: UUID
    ) -> tuple[TutorAttachment, bytes]:
        (attachment,) = await self._repository.get_attachments(
            actor, conversation_id, (attachment_id,)
        )
        return attachment, await read_attachment_bytes(self._objects, attachment, self._limits)


@dataclass(frozen=True, slots=True)
class TutorAttachmentSupport:
    """What the send path needs to take attachments; absent while attachments are off."""

    objects: TutorAttachmentObjects
    files: TutorAttachmentFiles
    limits: AttachmentLimits


@dataclass(frozen=True, slots=True)
class _Reading:
    rows: list[tuple[int, str]]
    pictures: dict[int, tuple[int, bytes]]


class AttachmentReader:
    """The Tutor's reads of one conversation's attachments during one turn."""

    def __init__(
        self,
        *,
        actor: AuthenticatedActor,
        conversation_id: UUID,
        repository: TutorStorageRepository,
        objects: TutorAttachmentObjects,
        files: TutorAttachmentFiles,
        limits: AttachmentLimits,
    ) -> None:
        self._actor = actor
        self._conversation_id = conversation_id
        self._repository = repository
        self._objects = objects
        self._files = files
        self._limits = limits
        self._readings: dict[UUID, _Reading] = {}

    async def read(
        self,
        attachment_id: str,
        start_page: int | None = None,
        end_page: int | None = None,
        offset: int = 0,
    ) -> dict[str, object]:
        """A PDF's text in reading order with picture markers, continuing at ``next_offset``; an image as itself."""

        attachment = await self._attachment(attachment_id)
        raw = await read_attachment_bytes(self._objects, attachment, self._limits)
        if not attachment.is_pdf:
            return {
                "name": attachment.file_name,
                "images": ["the attached image"],
                "_images": [raw],
            }
        if attachment.id not in self._readings:
            pages, pictures = await asyncio.to_thread(self._files.read_pdf, raw)
            self._readings[attachment.id] = _Reading(
                rows=[(number, f"[Trang {number}]\n{text}".rstrip()) for number, text in pages],
                pictures={number: (page, jpeg) for number, page, jpeg in pictures},
            )
        reading = self._readings[attachment.id]
        total = len(reading.rows)
        first_page = start_page or 1
        last_page = end_page or total
        if first_page < 1 or last_page < first_page or first_page > total:
            raise ValueError(f"Pages run from 1 to {total}")
        rows = [row for row in reading.rows if first_page <= row[0] <= last_page]
        # Look ahead by one marker so a picture at the boundary goes wholly into
        # the next window, including when the split would fall inside its number.
        limit = PASSAGE_CHAR_LIMIT
        lookahead = len(f"[Hình {len(reading.pictures)}]")
        preview, first, last, more = read_window(rows, offset, limit + lookahead)
        numbers: list[int] = []
        for match in _MARKER.finditer(preview):
            if match.start() >= limit:
                break
            if match.end() > limit:
                limit = match.start()
                break
            number = int(match.group(1))
            if number in numbers or number not in reading.pictures:
                continue
            if len(numbers) == IMAGE_LIMIT:
                # Stop before the first picture over the limit; the next read starts there.
                limit = match.start()
                break
            numbers.append(number)
        text = preview
        if len(preview) > limit:
            text, first, last, more = read_window(rows, offset, limit)
        row: dict[str, object] = {
            "name": attachment.file_name,
            "pages": total,
            "first_page": first,
            "last_page": last,
            "text": text,
        }
        if more:
            row["next_offset"] = more
        if numbers:
            row["images"] = [
                f"Hình {number} (page {reading.pictures[number][0]})" for number in numbers
            ]
            row["_images"] = [reading.pictures[number][1] for number in numbers]
        return row

    async def _attachment(self, attachment_id: str) -> TutorAttachment:
        try:
            wanted = UUID(attachment_id.strip())
        except ValueError:
            raise ValueError("Use an attachment_id from a student message") from None
        try:
            (attachment,) = await self._repository.get_attachments(
                self._actor, self._conversation_id, (wanted,)
            )
        except TutorNotFound:
            raise ValueError("No attachment with that id in this conversation") from None
        return attachment


__all__ = [
    "AttachmentReader",
    "GetTutorAttachmentFile",
    "TutorAttachmentSupport",
    "UploadTutorAttachment",
    "UploadTutorAttachmentCommand",
    "clean_file_name",
    "read_attachment_bytes",
]
