"""Check and read the files a student attaches to a Tutor message.

An image is decoded, turned upright, flattened onto white and re-encoded as a JPEG no larger than
``IMAGE_MAX_SIDE`` on its long side, so its metadata (such as a photo's location) is never stored.
A PDF is kept as uploaded once it opens without a password. Reading a PDF gives each page's text in
reading order, with a marker such as ``[Hình 2]`` where a picture sits; pictures pass the same size
filters as the slide pictures the Tutor reads, and a picture repeated on several pages keeps one
number. Nothing in a file is executed.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import fitz
from PIL import Image, ImageOps

from domain.tutor import IMAGE_MEDIA_TYPES, PDF_MEDIA_TYPE, TutorAttachmentRejected
from infrastructure.knowledge_graph.slide_images import (
    BACKDROP_TEXT_SHARE,
    MIN_AREA_SHARE,
    picture_jpeg,
)

IMAGE_MAX_SIDE = 2048
_JPEG_QUALITY = 88
# Decoding a larger picture is refused before it can exhaust memory.
_MAX_IMAGE_PIXELS = 60_000_000

_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"%PDF-", PDF_MEDIA_TYPE),
)


def sniff_media_type(raw: bytes) -> str | None:
    """The type the file's first bytes show, whatever its name or declared type says."""

    for signature, media_type in _SIGNATURES:
        if raw.startswith(signature):
            return media_type
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def normalize_image(raw: bytes) -> bytes:
    """The picture upright, without metadata, as a bounded JPEG."""

    if sniff_media_type(raw) not in IMAGE_MEDIA_TYPES:
        raise TutorAttachmentRejected("unsupported_type", "Only PNG, JPEG and WebP images can be attached.")
    try:
        with Image.open(io.BytesIO(raw)) as picture:
            if picture.width * picture.height > _MAX_IMAGE_PIXELS:
                raise TutorAttachmentRejected("too_large", "The image has too many pixels.")
            picture = ImageOps.exif_transpose(picture)
            picture = picture.convert("RGBA")
            flat = Image.new("RGB", picture.size, "white")
            flat.paste(picture, mask=picture.getchannel("A"))
            flat.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
            out = io.BytesIO()
            flat.save(out, "JPEG", quality=_JPEG_QUALITY)
            return out.getvalue()
    except TutorAttachmentRejected:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise TutorAttachmentRejected("unreadable", "The image could not be read.") from error


def pdf_page_count(raw: bytes) -> int:
    """Pages of a PDF that opens without a password."""

    if sniff_media_type(raw) != PDF_MEDIA_TYPE:
        raise TutorAttachmentRejected("unsupported_type", "The file is not a PDF.")
    try:
        with fitz.open(stream=raw, filetype="pdf") as document:
            if document.needs_pass:
                raise TutorAttachmentRejected("protected", "The PDF is protected by a password.")
            if document.page_count < 1:
                raise TutorAttachmentRejected("unreadable", "The PDF has no pages.")
            return int(document.page_count)
    except TutorAttachmentRejected:
        raise
    except (RuntimeError, ValueError) as error:
        raise TutorAttachmentRejected("unreadable", "The PDF could not be read.") from error


@dataclass(frozen=True, slots=True)
class PdfPicture:
    number: int
    page: int
    jpeg: bytes


@dataclass(frozen=True, slots=True)
class PdfReading:
    """Each page's text with picture markers, and the pictures the markers number."""

    pages: tuple[tuple[int, str], ...]
    pictures: tuple[PdfPicture, ...]


def picture_marker(number: int) -> str:
    return f"[Hình {number}]"


def read_pdf(raw: bytes) -> PdfReading:
    """Every page in reading order: text blocks, and a marker where each kept picture sits."""

    pages: list[tuple[int, str]] = []
    pictures: list[PdfPicture] = []
    numbers: dict[str, int] = {}
    with fitz.open(stream=raw, filetype="pdf") as document:
        for index in range(document.page_count):
            page = document.load_page(index)
            area = page.rect.width * page.rect.height or 1
            words = [fitz.Rect(word[:4]) for word in page.get_text("words")]
            parts: list[str] = []
            for block in page.get_text("dict", sort=True).get("blocks", []):
                if block.get("type") == 0:
                    text = "\n".join(
                        "".join(span.get("text", "") for span in line.get("spans", []))
                        for line in block.get("lines", [])
                    ).strip()
                    if text:
                        parts.append(text)
                    continue
                if block.get("type") != 1:
                    continue
                box = fitz.Rect(block["bbox"]) & page.rect
                if box.width * box.height < MIN_AREA_SHARE * area:
                    continue
                # Text set over a picture makes it a backdrop, as on slides.
                covered = sum((word & box).get_area() for word in words)
                if covered >= BACKDROP_TEXT_SHARE * box.get_area():
                    continue
                blob = block.get("image") or b""
                digest = hashlib.sha256(blob).hexdigest()
                if digest not in numbers:
                    encoded = picture_jpeg(blob)
                    if encoded is None:
                        continue
                    numbers[digest] = len(pictures) + 1
                    pictures.append(PdfPicture(numbers[digest], index + 1, encoded))
                parts.append(picture_marker(numbers[digest]))
            pages.append((index + 1, "\n".join(parts)))
    return PdfReading(tuple(pages), tuple(pictures))


class AttachmentFiles:
    """The application's view of these checks and reads."""

    def sniff_media_type(self, raw: bytes) -> str | None:
        return sniff_media_type(raw)

    def normalize_image(self, raw: bytes) -> bytes:
        return normalize_image(raw)

    def pdf_page_count(self, raw: bytes) -> int:
        return pdf_page_count(raw)

    def read_pdf(
        self, raw: bytes
    ) -> tuple[tuple[tuple[int, str], ...], tuple[tuple[int, int, bytes], ...]]:
        reading = read_pdf(raw)
        return reading.pages, tuple(
            (picture.number, picture.page, picture.jpeg) for picture in reading.pictures
        )


__all__ = [
    "AttachmentFiles",
    "IMAGE_MAX_SIDE",
    "PdfPicture",
    "PdfReading",
    "normalize_image",
    "pdf_page_count",
    "picture_marker",
    "read_pdf",
    "sniff_media_type",
]
