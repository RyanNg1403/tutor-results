"""Bounded search and reading over a single student-selected source, within its tagged range."""

from __future__ import annotations

import re
from typing import Literal
from collections.abc import Callable

from domain.knowledge_graph import NotebookCellLocator
from domain.tutor import ClassGraph, Source


def source_unit(
    graph: ClassGraph, source: Source
) -> Literal["cell", "line", "time", "page"] | None:
    if source.kind == "video":
        return "time"
    if source.kind == "slides":
        return "page"
    for ref in graph.references:
        if ref.source_id == source.id:
            if ref.document_locator:
                return "cell" if isinstance(ref.document_locator, NotebookCellLocator) else "line"
            if ref.page_start:
                return "page"
    if source.title.lower().endswith(".ipynb"):
        return "cell"
    if source.title.lower().endswith(
        (".py", ".java", ".js", ".ts", ".cpp", ".c", ".sql", ".r", ".txt")
    ):
        return "line"
    if source.page_count or source.title.lower().endswith(".pdf"):
        return "page"
    return None


def sample(rows: list[tuple[int, str]]) -> list[tuple[int, int, str]]:
    """Preview evenly spaced locations without reading the whole source into the prompt."""
    count = min(6, len(rows))
    return [
        (key, 0, body[:150])
        for i in range(count)
        for key, body in [rows[i * (len(rows) - 1) // max(1, count - 1)]]
    ]


def search(
    rows: list[tuple[int, str]],
    query: str,
    fold: Callable[[str], str],
    limit: int,
    search_offset: int,
) -> tuple[list[tuple[int, int, str]], int]:
    """Rank phrases before scattered terms, keeping document order within each rank."""
    phrase = fold(query).strip().strip('"“”')
    terms = set(re.findall(r"\w+", phrase))
    if not terms:
        raise ValueError("Search with words or an identifier")
    exact = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, phrase.split())) + r"(?!\w)")
    ranked: list[tuple[int, int, int]] = []
    for index, (_, body) in enumerate(rows):
        normalized = fold(body)
        match = exact.search(normalized)
        if match:
            score, position = len(terms) + 1, match.start()
        else:
            positions = [at for word in terms if (at := normalized.find(word)) >= 0]
            if not positions:
                continue
            score, position = len(positions), min(positions)
        ranked.append((-score, index, position))
    ranked.sort()
    hits = []
    for _, index, position in ranked[search_offset : search_offset + limit]:
        key, body = rows[index]
        offset = max(0, position - 60)
        hits.append((key, offset, body[offset : offset + 240]))
    return hits, max(0, len(ranked) - search_offset - limit)


def read_window(
    rows: list[tuple[int, str]], offset: int, limit: int
) -> tuple[str, int, int, int | None]:
    """Join only the visible window, keeping the exact range for its citation."""
    parts = []
    first = last = None
    cursor = 0
    for index, (key, body) in enumerate(rows):
        if index:
            body = "\n" + body
        start = cursor
        cursor += len(body)
        if cursor <= offset:
            continue
        if start >= offset + limit:
            break
        if first is None:
            first = key
        last = key
        parts.append(body[max(0, offset - start) : offset + limit - start])
        if cursor > offset + limit:
            break
    if first is None or last is None:
        if not offset:
            return "", rows[0][0], rows[-1][0], None
        raise ValueError("Offset is past the selected text")
    return "".join(parts), first, last, offset + limit if cursor > offset + limit else None
