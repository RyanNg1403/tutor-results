"""Accent-sensitive BM25 over one class's pages, cells and transcript segments."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

_WORD = re.compile(r"\w+")
_STOP = frozenset(
    """a an the and or but as at by for from in into of on to with without about than that
    these those this there it its is are am was were be been being do does did can could
    should would will have has had how why what when where which who i we you they my your
    their our then if so such also more most some each both other any very between during
    hãy là và hay hoặc mà thì vì có sẽ đã đang được bị với của cho để trong ngoài trên
    dưới ở tại từ đến vào khi về theo như bằng bởi các những một này đó đây cũng còn lại
    nào gì sao thế nếu rất hơn nhất mỗi mọi em tôi bạn mình chúng ta nó họ ra rằng
    nhiều chỉ đều nữa dùng""".split()
)
_K1 = 1.2
_B = 0.75


@dataclass(frozen=True, slots=True)
class SearchHit:
    index: int
    excerpt: str
    matched_terms: list[str]


def _terms(queries: list[str]) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, ...]]]:
    singles: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    phrases: set[tuple[str, ...]] = set()
    for query in queries:
        words = _WORD.findall(unicodedata.normalize("NFC", query))
        tokens = tuple(w.casefold() for w in words)
        content = set(tokens) - _STOP
        if not content:
            continue
        phrases.add(tokens)
        # Keep accented Vietnamese syllables in adjacent pairs, so e.g. "trọng số"
        # cannot match either half in isolation. Preserve acronyms and model names.
        paired = set()
        for pair in pairwise(tokens):
            if not _STOP.isdisjoint(pair):
                continue
            pairs.add(pair)
            if any(not word.isascii() for word in pair):
                paired.update(pair)
        for word, token in zip(words, tokens, strict=True):
            if token in _STOP:
                continue
            # Short plain syllables such as "chia" in "chia sẻ" need their neighbour.
            if token not in paired or (word.isascii() and (len(word) > 4 or not word.islower())):
                singles.add(token)
    return singles, pairs, phrases


def search_passages(
    bodies: Iterable[str], queries: list[str], limit: int, offset: int
) -> tuple[list[SearchHit], int]:
    """Collect only query-term frequencies, using all searchable passages for BM25."""
    singles, pairs, phrases = _terms(queries)
    if not phrases:
        return [], 0
    starts = {first for first, _ in pairs}
    df: Counter[str] = Counter()
    candidates = []
    count = total_length = 0
    for index, body in enumerate(bodies):
        body = unicodedata.normalize("NFC", body)
        words = list(_WORD.finditer(body))
        tokens = [word.group().casefold() for word in words]
        length = sum(token not in _STOP for token in tokens)
        if not length:
            continue
        count += 1
        total_length += length
        frequencies: Counter[str] = Counter()
        positions: dict[str, int] = {}
        for i, token in enumerate(tokens):
            if token in singles:
                frequencies[token] += 1
                positions.setdefault(token, words[i].start())
            if token in starts and i + 1 < len(tokens) and (token, tokens[i + 1]) in pairs:
                term = token + " " + tokens[i + 1]
                frequencies[term] += 1
                positions.setdefault(term, words[i].start())
        if not frequencies:
            continue
        df.update(frequencies.keys())
        exact = next(
            (
                words[i].start()
                for i, token in enumerate(tokens)
                for phrase in phrases
                if token == phrase[0] and tuple(tokens[i : i + len(phrase)]) == phrase
            ),
            None,
        )
        candidates.append((index, body, length, frequencies, positions, exact))

    if not candidates:
        return [], 0
    avg_length = total_length / count
    idf = {term: math.log1p((count - n + 0.5) / (n + 0.5)) for term, n in df.items()}
    ranked = []
    for index, body, length, frequencies, positions, exact in candidates:
        norm = _K1 * (1 - _B + _B * length / avg_length)
        weights = {
            term: idf[term] * tf * (_K1 + 1) / (tf + norm) for term, tf in frequencies.items()
        }
        position = exact if exact is not None else positions[max(weights, key=weights.__getitem__)]
        start = max(0, position - 60)
        hit = SearchHit(index, body[start : start + 240], list(frequencies))
        ranked.append((exact is None, -sum(weights.values()), index, hit))
    ranked.sort()
    return [row[-1] for row in ranked[offset : offset + limit]], max(
        0, len(ranked) - offset - limit
    )
