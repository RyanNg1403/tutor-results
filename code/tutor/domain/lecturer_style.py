"""A subject's lecturer style profile: five aspect summaries and the habits behind them, each seen in video blocks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from uuid import UUID

# The five aspects in the order the Tutor reads them, with the names it reads.
STYLE_ASPECTS: dict[str, str] = {
    "communication": "Communication",
    "terminology": "Terminology",
    "way_of_explaining": "Way of explaining",
    "examples_and_analogies": "Examples and analogies",
    "emphasis": "Emphasis",
}
# Transcripts carry a timestamp every 5 minutes, so a habit is located to a 5-minute block.
STYLE_BLOCK_SECONDS = 300


@dataclass(frozen=True, slots=True)
class StyleSource:
    source_id: UUID
    block_start: int


@dataclass(frozen=True, slots=True)
class StyleEntry:
    aspect: str
    statement: str
    excerpt: str
    sources: tuple[StyleSource, ...]


@dataclass(frozen=True, slots=True)
class LecturerStyle:
    """The newest imported profile of a class's subject."""

    summaries: dict[str, str]
    entries: tuple[StyleEntry, ...]


def rank_style_entries(
    entries: Iterable[StyleEntry],
    *,
    aspect: str | None = None,
    video_ranges: Mapping[UUID, list[tuple[int, int | None]]] | None = None,
) -> list[StyleEntry]:
    """The entries of ``aspect`` (all aspects when None), most evidenced first.

    With ``video_ranges`` (the video ranges a topic cites, per source; an end of None is the whole video from the
    start), only entries with a source block overlapping one of them are kept, ranked by how many of their sources
    do, ties by total sources. Without it, entries are ranked by total sources. Remaining ties keep import order.
    """

    ranked: list[tuple[int, int, int, StyleEntry]] = []
    for index, entry in enumerate(entries):
        if aspect is not None and entry.aspect != aspect:
            continue
        inside = 0
        if video_ranges is not None:
            inside = sum(1 for source in entry.sources if _overlaps(source, video_ranges))
            if not inside:
                continue
        ranked.append((-inside, -len(entry.sources), index, entry))
    ranked.sort(key=lambda row: row[:3])
    return [row[3] for row in ranked]


def _overlaps(
    source: StyleSource, video_ranges: Mapping[UUID, list[tuple[int, int | None]]]
) -> bool:
    block_end = source.block_start + STYLE_BLOCK_SECONDS
    return any(
        start < block_end and (end is None or source.block_start < end)
        for start, end in video_ranges.get(source.source_id, ())
    )


__all__ = [
    "STYLE_ASPECTS",
    "STYLE_BLOCK_SECONDS",
    "LecturerStyle",
    "StyleEntry",
    "StyleSource",
    "rank_style_entries",
]
