"""The student's own course evidence for the Tutor's read tools: topics, colours, graded answers and cited passages.

Each view is small and points to the next one by id, so the agent reads only what a question needs: an overview of a
class, then topics, then the graded answers or source passages behind one topic. Everything is read once per turn
from the class's graph, the student's results and object storage, and kept for the rest of the turn.

Cited passages are cut by the exam engine's rules, so the student reads the passage a question was written from:
pages from extracted text, transcript paragraphs whose marker falls in the cited range, and notebook cells or code
lines from the original file of the cited revision.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from uuid import UUID, uuid5

from application.generation.errors import ObjectStorageOperationFailed
from application.knowledge_graph import (
    KnowledgeGraphSourceFileLocator,
    KnowledgeGraphSourceTextLocator,
)
from application.knowledge_graph.ports import KnowledgeGraphObjectStorage
from application.tutor import link_guard
from application.tutor.material_search import search_passages
from application.tutor.tagged_source import read_window, sample, search, source_unit
from application.tutor.ports import CitedPassageCutter, TutorProgressRepository
from domain.auth import AuthenticatedActor
from domain.knowledge_graph import CodeLineLocator, NotebookCellLocator
from domain.tutor.lecturer_style import StyleEntry
from domain.tutor import (
    STYLE_ASPECTS,
    STYLE_BLOCK_SECONDS,
    Attempt,
    BloomLevel,
    Cell,
    ClassGraph,
    Colour,
    GradedAnswer,
    LecturerStyle,
    Reference,
    Rules,
    Source,
    Topic,
    TopicColours,
    TutorNotFound,
    TutorUnavailable,
    colour_tree,
    effective_evidence,
    rank_style_entries,
)

# Output limits that keep one tool result to a few thousand tokens.
PASSAGE_CHAR_LIMIT = 6_000
MATERIAL_HITS = 10
TOPIC_CONTENT_LIMIT = 1_500
RESPONSE_TEXT_LIMIT = 3_000
WEAKEST_LEAVES_SHOWN = 8
TOPICS_SHOWN_LIMIT = 30
ANSWER_ROWS_LIMIT = 30
CHILDREN_SHOWN = 20
QUESTIONS_PER_TOPIC_SHOWN = 10
SUBTOPIC_REFERENCES_SHOWN = 10
# Lecturer style entries: the most one read_lecturer_style page gives, and how many a topic row shows.
STYLE_ENTRIES_LIMIT = 30
STYLE_ENTRIES_PER_TOPIC_SHOWN = 3
# A source's whole extracted text or original file is read before its cited passages are cut out of it, the same
# limit as a graph-based exam's evidence.
SOURCE_TEXT_MAX_BYTES = 2 * 1024 * 1024
# Slide files are read whole to show slides as images; decks with large pictures exceed 2 MB.
SLIDE_FILE_MAX_BYTES = 100 * 1024 * 1024
# The most slides one read shows as images, and the most images it returns.
IMAGE_PAGE_LIMIT = 8
IMAGE_LIMIT = 12


@dataclass(frozen=True, slots=True)
class Passage:
    label: str
    text: str


def _clock(seconds: int) -> str:
    """``1:05`` under an hour and ``1:02:05`` past it, the way a video player shows a time."""

    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _folded(text: str) -> str:
    """Lowercase without Vietnamese diacritics, so ``hoi quy`` finds ``hồi quy``."""

    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit].rstrip()} [...]"


def _percent(share: float) -> str:
    return f"{share * 100:.4g}%"


def _score(value: float) -> str:
    """A topic score from 0 to 10 as a percentage, so it reads as a share and not as exam points."""
    return _percent(value / 10)


def _points(earned: float, total: float) -> str:
    return f"{earned:.2f}/{total:g} points"


# The Tutor reads the colour the student sees: the API's "blue" status for passing is drawn green.
COLOUR_NAMES = {Colour.BLUE: "green", Colour.RED: "red", Colour.GREY: "grey"}


def _cell_text(cell: Cell) -> str:
    return f"{cell.passed}/{cell.total} passed, {COLOUR_NAMES[cell.colour]}"


def _levels(colours: TopicColours) -> dict[str, str]:
    """The Bloom levels that have evidence; a level left out is grey."""

    return {
        level.label: _cell_text(cell) for level, cell in colours.levels.items() if cell.total > 0
    }


def _topic_link(evidence: ClassEvidence, topic_id: UUID) -> str:
    """The chat opens this link as the topic's card; outside the chat it opens the class graph there."""

    return f"/student/classes/{evidence.graph.class_id}/topics/{topic_id}"


def _exam_link(class_code: str, attempt_id: UUID) -> str:
    """The chat opens this link as the graded exam paper; outside the chat it opens the Exams page there."""

    return f"/student/exams/{quote(class_code, safe='')}?{urlencode({'exam': str(attempt_id)})}"


def _question_link(class_code: str, question_id: str) -> str:
    """The graded paper that holds the student's latest answer to this question, scrolled to it."""

    return f"/student/exams/{quote(class_code, safe='')}?{urlencode({'question': question_id})}"


@dataclass
class ClassEvidence:
    """One class graph coloured by the student's latest graded answers; its lookups are cached, so no slots."""

    graph: ClassGraph
    attempts: tuple[Attempt, ...]
    rules: Rules = field(init=False)
    colours: dict[UUID, TopicColours] = field(init=False)

    def __post_init__(self) -> None:
        self.rules = Rules.of(self.graph)
        parents = {topic.id: topic.parent_id for topic in self.graph.topics}
        answers = [answer for attempt in self.attempts for answer in attempt.answers]
        self.colours = colour_tree(parents, self.rules, effective_evidence(answers))

    @cached_property
    def topics(self) -> dict[UUID, Topic]:
        return {topic.id: topic for topic in self.graph.topics}

    @cached_property
    def children(self) -> dict[UUID, list[Topic]]:
        children: dict[UUID, list[Topic]] = {}
        for topic in sorted(self.graph.topics, key=lambda item: item.position):
            if topic.parent_id is not None:
                children.setdefault(topic.parent_id, []).append(topic)
        return children

    @cached_property
    def root(self) -> Topic:
        return next(topic for topic in self.graph.topics if topic.parent_id is None)

    @cached_property
    def sources(self) -> dict[UUID, Source]:
        return {source.id: source for source in self.graph.sources}

    @cached_property
    def references(self) -> dict[UUID, Reference]:
        return {reference.id: reference for reference in self.graph.references}

    @cached_property
    def latest(self) -> list[tuple[Attempt, GradedAnswer]]:
        """Each question's latest graded answer, in exam and question order."""

        rows = [
            (attempt, answer)
            for attempt in self.attempts
            for answer in attempt.answers
            if answer.is_latest
        ]
        return sorted(
            rows, key=lambda row: (row[0].exam_title, row[0].exam_id, row[1].question.position)
        )

    def ancestors(self, topic_id: UUID) -> list[Topic]:
        """The topic's ancestors below the course root, outermost first."""

        chain: list[Topic] = []
        parent = self.topics[topic_id].parent_id
        while parent is not None and parent != self.root.id:
            chain.append(self.topics[parent])
            parent = self.topics[parent].parent_id
        return chain[::-1]

    def path(self, topic_id: UUID) -> str:
        return " > ".join(topic.title for topic in self.ancestors(topic_id))

    def subtree(self, topic_id: UUID) -> Iterator[Topic]:
        stack = [self.topics[topic_id]]
        while stack:
            topic = stack.pop()
            yield topic
            stack.extend(reversed(self.children.get(topic.id, [])))

    def title(self, topic_id: UUID) -> str | None:
        """A scored topic's title; None when the graph no longer has it."""

        topic = self.topics.get(topic_id)
        return topic.title if topic else None

    def topic(self, topic_id: UUID) -> Topic:
        if topic_id not in self.topics:
            raise LookupError(
                f"Topic {topic_id} is not in the {self.graph.class_code} graph. "
                "Call find_topics and copy the returned topic_id exactly."
            )
        return self.topics[topic_id]

    def colour(self, topic_id: UUID, level: BloomLevel | None) -> Colour:
        colours = self.colours[topic_id]
        return colours.colour if level is None else colours.levels[level].colour

    def topic_passed(self, answer: GradedAnswer, topic_id: UUID, score: float) -> bool:
        return self.rules.passes(score, self.rules.threshold(topic_id, answer.question.bloom_level))


@dataclass(frozen=True, slots=True)
class _Citation:
    """A viewer location. Keep notebook IDs private until the original file confirms their positions."""

    course_id: UUID
    graph_id: UUID
    source: Source
    unit: str | None = None
    start: int = 0
    end: int = 0
    notebook: NotebookCellLocator | None = None

    @property
    def address(self) -> str:
        if self.source.youtube_video_id:
            url = f"https://www.youtube.com/watch?v={self.source.youtube_video_id}&t={self.start}s"
            return f"{url}&end={self.end}" if self.unit == "time" else url
        query = {"graph": str(self.graph_id)}
        if self.unit:
            query.update(unit=self.unit, start=str(self.start), end=str(self.end))
        return f"/student/classes/{self.course_id}/sources/{self.source.id}?{urlencode(query)}"


class CourseKnowledge:
    """Read-only views of one student's classes, limited to the classes of the conversation."""

    def __init__(
        self,
        *,
        actor: AuthenticatedActor,
        course_ids_by_code: dict[str, UUID],
        progress: TutorProgressRepository,
        object_storage: KnowledgeGraphObjectStorage,
        passages: CitedPassageCutter,
        language: str = "en",
        earlier_turns: Iterable[Mapping[str, object]] = (),
    ) -> None:
        self._actor = actor
        # The language of the labels the server writes on source and video links: "vi" or "en".
        self._language = language
        self._course_ids_by_code = course_ids_by_code
        self._progress = progress
        self._object_storage = object_storage
        self._passages = passages
        self._evidence: dict[tuple[str, UUID | None], asyncio.Task[ClassEvidence]] = {}
        self._source_texts: dict[UUID, str] = {}
        self._source_files: dict[UUID, bytes] = {}
        self._slide_files: dict[tuple[UUID, bool], tuple[bytes, str]] = {}
        self._handed_out: dict[str, dict[str, object]] = {}
        # The chat's short links, handle -> address, and the handle given for each address. Later
        # turns still show the model earlier results, so a handle keeps its meaning all chat long.
        self._addresses, self._last_numbers = link_guard.earlier_handles(earlier_turns)
        self._handles = {address: handle for handle, address in self._addresses.items()}
        self._earlier = frozenset(self._addresses)
        self._citations: dict[str, _Citation] = {}
        self._mention_labels: dict[str, tuple[str, str]] = {}
        self._group_members: dict[str, list[str]] = {}
        # Direct locations are valid only after this class's search returned them in this turn.
        self._material_hits: dict[tuple[str, UUID], tuple[_Citation, Passage]] = {}
        # Lecturer style source links this turn gave, which read_reference opens.
        self._style_links: dict[tuple[str, str], _Citation] = {}
        self._tagged: dict[str, tuple[ClassEvidence, _Citation, str]] = {}
        self._tag_rows_by_source: dict[
            tuple[UUID, str], tuple[str | None, list[tuple[int, str]]]
        ] = {}
        self._tag_locks: dict[UUID, asyncio.Lock] = {}
        self._notebook_positions: dict[tuple[UUID, str], dict[str, int]] = {}
        self._styles: dict[str, asyncio.Task[LecturerStyle | None]] = {}

    async def evidence(self, class_code: str, graph_id: UUID | None = None) -> ClassEvidence:
        if class_code not in self._course_ids_by_code:
            raise PermissionError(f"Class {class_code} is not one of this conversation's classes")
        key = (class_code, graph_id)
        if key not in self._evidence:
            self._evidence[key] = asyncio.ensure_future(self._load(class_code, graph_id))
        try:
            return await self._evidence[key]
        except Exception:
            self._evidence.pop(key, None)
            raise

    async def _load(self, class_code: str, graph_id: UUID | None) -> ClassEvidence:
        course_id = self._course_ids_by_code[class_code]
        value = (
            await self._progress.get_student_class_progress(self._actor, course_id)
            if graph_id is None
            else await self._progress.get_student_class_progress(self._actor, course_id, graph_id)
        )
        return ClassEvidence(value.graph, value.attempts)

    async def revisions(
        self, class_code: str, *, all_versions: bool = False
    ) -> list[ClassEvidence]:
        default = await self.evidence(class_code)
        others = [
            version
            for version in default.graph.versions
            if version.graph_id != default.graph.graph_id and (all_versions or version.has_results)
        ]
        return [
            default,
            *(
                await asyncio.gather(
                    *(self.evidence(class_code, version.graph_id) for version in others)
                )
            ),
        ]

    async def _for_topic(self, class_code: str, topic_id: UUID) -> ClassEvidence:
        for evidence in await self.revisions(class_code, all_versions=True):
            if topic_id in evidence.topics:
                return evidence
        raise LookupError(
            f"Topic {topic_id} is not in the {class_code} graph. "
            "Call find_topics and copy the returned topic_id exactly."
        )

    async def _for_question(self, class_code: str, question_id: str) -> ClassEvidence:
        for evidence in await self.revisions(class_code):
            if any(
                answer.question.id == question_id
                for attempt in evidence.attempts
                for answer in attempt.answers
            ):
                return evidence
        raise LookupError(
            f"Question {question_id} has no graded answer of this student in {class_code}. "
            "Call list_graded_answers for this class and copy the matching question_id exactly."
        )

    async def class_description(self, class_code: str) -> str:
        """Reuse the course root description; unavailable evidence stays explicitly unknown.

        This is an authorized server-side read, not an agent tool call. The same
        per-turn evidence cache serves subsequent tools without another DB read.
        """
        try:
            evidence = await self.evidence(class_code)
        except (TutorNotFound, TutorUnavailable):
            return ""
        # Bound untrusted lecturer text without rewriting the saved description.
        return _clip(evidence.root.content.strip(), 4_000)

    async def overview(self, class_code: str) -> dict[str, object]:
        evidence = await self.evidence(class_code)
        leaves = [topic for topic in evidence.graph.topics if topic.is_leaf]
        chapters = []
        for chapter in evidence.children.get(evidence.root.id, []):
            chapter_leaves = [topic for topic in evidence.subtree(chapter.id) if topic.is_leaf]
            chapters.append(
                {
                    "topic_id": str(chapter.id),
                    "title": chapter.title,
                    "colour": COLOUR_NAMES[evidence.colours[chapter.id].colour],
                    "levels": _levels(evidence.colours[chapter.id]),
                    "leaves": _colour_counts(evidence, chapter_leaves),
                    "link": self._handle(_topic_link(evidence, chapter.id), "T"),
                }
            )
        # The red leaves with the most failed evidence come first.
        weakest = sorted(
            (topic for topic in leaves if evidence.colours[topic.id].colour == Colour.RED),
            key=lambda topic: -_failed(evidence.colours[topic.id]),
        )
        exams: dict[UUID, dict[str, object]] = {}
        for attempt in [
            attempt for version in await self.revisions(class_code) for attempt in version.attempts
        ]:
            exam = exams.setdefault(
                attempt.exam_id,
                {
                    "exam_id": str(attempt.exam_id),
                    "title": attempt.exam_title,
                    "held_on": attempt.held_on,
                    "attempts": [],
                },
            )
            attempts = exam["attempts"]
            assert isinstance(attempts, list)
            attempts.append(
                {
                    "submitted_at": attempt.submitted_at,
                    "score": _points(attempt.earned_points, attempt.total_points),
                    "absent": attempt.absent,
                    "link": self._handle(_exam_link(class_code, attempt.id), "E"),
                }
            )
        root = evidence.colours[evidence.root.id]
        return {
            "class_code": class_code,
            "colour_rule": (
                "A leaf cell is green when most of its graded evidence passes the threshold, red when most fails, "
                "grey with no evidence; a topic's colour is that of its highest assessed level. "
                "An absent attempt scores 0 but is not evidence."
            ),
            "thresholds": {
                level.label: _percent(evidence.rules.thresholds[level]) for level in BloomLevel
            },
            "course_levels": {level.label: _cell_text(cell) for level, cell in root.levels.items()},
            "leaves": _colour_counts(evidence, leaves),
            "chapters": chapters,
            "weakest_leaves": [
                {
                    "topic_id": str(topic.id),
                    "title": topic.title,
                    "path": evidence.path(topic.id),
                    "levels": _levels(evidence.colours[topic.id]),
                    "link": self._handle(_topic_link(evidence, topic.id), "T"),
                }
                for topic in weakest[:WEAKEST_LEAVES_SHOWN]
            ],
            "red_leaves_not_shown": max(0, len(weakest) - WEAKEST_LEAVES_SHOWN),
            "exams": list(exams.values()),
            "graded_questions": len(evidence.latest),
        }

    async def find_topics(
        self,
        class_code: str,
        query: str | list[str] | None,
        colour: Colour | None,
        bloom_level: BloomLevel | None,
        within_topic_id: str | None,
        leaves_only: bool,
        limit: int,
    ) -> dict[str, object]:
        versions = (
            [await self._for_topic(class_code, _uuid(within_topic_id))]
            if within_topic_id
            else await self.revisions(class_code)
        )
        results = [
            self._find_topics_in(
                evidence,
                class_code,
                query,
                colour,
                bloom_level,
                within_topic_id,
                leaves_only,
                limit,
            )
            for evidence in versions
        ]
        topics = []
        for evidence, result in zip(versions, results, strict=True):
            for topic in result["topics"]:
                topics.append(
                    topic
                    if len(versions) == 1
                    else {
                        **topic,
                        "graph_id": str(evidence.graph.graph_id),
                        "graph_version": evidence.graph.version,
                    }
                )
        matches = sum(result["matches"] for result in results)
        return {
            "class_code": class_code,
            "matches": matches,
            "topics": topics[:limit],
            "more": max(0, matches - limit),
        }

    def _find_topics_in(
        self,
        evidence: ClassEvidence,
        class_code: str,
        query: str | list[str] | None,
        colour: Colour | None,
        bloom_level: BloomLevel | None,
        within_topic_id: str | None,
        leaves_only: bool,
        limit: int,
    ) -> dict[str, object]:
        within = _uuid(within_topic_id) if within_topic_id else None
        candidates = (
            list(evidence.subtree(evidence.topic(within).id))
            if within is not None
            else sorted(
                evidence.graph.topics, key=lambda topic: (evidence.path(topic.id), topic.position)
            )
        )
        alternatives = [
            _folded(term).split()
            for term in ([query] if isinstance(query, str) else query or [])
            if term.strip()
        ]
        ranked: list[tuple[int, Topic]] = []
        for topic in candidates:
            if topic.id == evidence.root.id or (leaves_only and not topic.is_leaf):
                continue
            if colour is not None and evidence.colour(topic.id, bloom_level) != colour:
                continue
            if (
                bloom_level is not None
                and colour is None
                and evidence.colours[topic.id].levels[bloom_level].total == 0
            ):
                continue
            if alternatives:
                title = _folded(topic.title)
                haystack = f"{title} {_folded(evidence.path(topic.id))} {_folded(topic.content)}"
                scores = [
                    0 if all(word in title for word in words) else 1
                    for words in alternatives
                    if all(word in haystack for word in words)
                ]
                if not scores:
                    continue
                ranked.append((min(scores), topic))
            else:
                ranked.append((0, topic))
        ranked.sort(key=lambda item: item[0])
        shown = [topic for _, topic in ranked[:limit]]
        return {
            "class_code": class_code,
            "matches": len(ranked),
            "topics": [
                {
                    "topic_id": str(topic.id),
                    "title": topic.title,
                    "link": self._handle(_topic_link(evidence, topic.id), "T"),
                    "path": evidence.path(topic.id),
                    "is_leaf": topic.is_leaf,
                    "colour": COLOUR_NAMES[evidence.colour(topic.id, bloom_level)],
                    "levels": _levels(evidence.colours[topic.id]),
                }
                for topic in shown
            ],
            "more": max(0, len(ranked) - len(shown)),
        }

    async def topic_details(
        self, class_code: str, topic_ids: list[str], *, include: list[str] | None = None
    ) -> list[dict[str, object]]:
        details = []
        for raw_topic_id in topic_ids:
            topic_id = _uuid(raw_topic_id)
            evidence = await self._for_topic(class_code, topic_id)
            topic = evidence.topic(topic_id)
            row: dict[str, object] = {
                "topic_id": str(topic.id),
                "title": topic.title,
                "link": self._handle(_topic_link(evidence, topic.id), "T"),
                "path": evidence.path(topic.id),
                "is_leaf": topic.is_leaf,
            }
            if include is None or "content" in include:
                row["content"] = _clip(topic.content, TOPIC_CONTENT_LIMIT)
            if include is None or "levels" in include:
                colours = evidence.colours[topic.id]
                row["colour"] = COLOUR_NAMES[colours.colour]
                row["levels"] = {
                    level.label: {
                        "passed": cell.passed,
                        "total": cell.total,
                        "threshold": _percent(cell.threshold),
                        "colour": COLOUR_NAMES[cell.colour],
                    }
                    for level, cell in colours.levels.items()
                }
            if include is None or "children" in include:
                children = evidence.children.get(topic.id, [])
                row["children"] = [
                    {
                        "topic_id": str(child.id),
                        "title": child.title,
                        "colour": COLOUR_NAMES[evidence.colours[child.id].colour],
                    }
                    for child in children[:CHILDREN_SHOWN]
                ]
                row["children_not_shown"] = max(0, len(children) - CHILDREN_SHOWN)
            # Only on request: a Tutor without lecturer style never reads it.
            if include is not None and "lecturer_style" in include:
                matches, entries = await self._style_entries(
                    class_code, evidence, topic.id, None, 0, STYLE_ENTRIES_PER_TOPIC_SHOWN
                )
                row["lecturer_style"] = entries
                row["lecturer_style_not_shown"] = matches - len(entries)
            if include is None or "references" in include or "graded_questions" in include:
                order = {item.id: index for index, item in enumerate(evidence.subtree(topic.id))}
                if include is None or "references" in include:
                    row.update(self._topic_references(evidence, topic.id, order))
                if include is None or "graded_questions" in include:
                    questions = self._topic_questions(evidence, order.keys())
                    row["graded_questions"] = questions[:QUESTIONS_PER_TOPIC_SHOWN]
                    row["graded_questions_not_shown"] = max(
                        0, len(questions) - QUESTIONS_PER_TOPIC_SHOWN
                    )
            details.append(row)
        return details

    async def lecturer_style(self, class_code: str) -> LecturerStyle | None:
        """The class's lecturer style profile, read once per turn; None when its subject has none."""

        if class_code not in self._course_ids_by_code:
            raise PermissionError(f"Class {class_code} is not one of this conversation's classes")
        if class_code not in self._styles:
            self._styles[class_code] = asyncio.ensure_future(
                self._progress.get_student_class_lecturer_style(
                    self._actor, self._course_ids_by_code[class_code]
                )
            )
        try:
            return await self._styles[class_code]
        except Exception:
            self._styles.pop(class_code, None)
            raise

    async def read_lecturer_style(
        self,
        class_code: str,
        topic_id: str | None = None,
        aspect: str | None = None,
        limit: int = 5,
        offset: int = 0,
    ) -> dict[str, object]:
        """One page of the lecturer's teaching habits, of one topic's videos when ``topic_id`` is given."""

        if aspect is not None and aspect not in STYLE_ASPECTS:
            raise ValueError(f"aspect must be one of {list(STYLE_ASPECTS)}")
        if topic_id is not None:
            topic = _uuid(topic_id)
            evidence = await self._for_topic(class_code, topic)
            evidence.topic(topic)
            return await self._style_page(class_code, evidence, topic, aspect, offset, limit)
        return await self._style_page(
            class_code, await self.evidence(class_code), None, aspect, offset, limit
        )

    async def _style_page(
        self,
        class_code: str,
        evidence: ClassEvidence,
        topic_id: UUID | None,
        aspect: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, object]:
        size = min(limit, STYLE_ENTRIES_LIMIT)
        matches, entries = await self._style_entries(
            class_code, evidence, topic_id, aspect, offset, size
        )
        return {
            "matches": matches,
            "entries": entries,
            "more": max(0, matches - offset - size),
        }

    async def _style_entries(
        self,
        class_code: str,
        evidence: ClassEvidence,
        topic_id: UUID | None,
        aspect: str | None,
        offset: int,
        size: int,
    ) -> tuple[int, list[dict[str, object]]]:
        """How many entries match, and the rows of ``size`` of them from ``offset``."""

        style = await self.lecturer_style(class_code)
        if style is None:
            return 0, []
        ranges: dict[UUID, list[tuple[int, int | None]]] | None = None
        if topic_id is not None:
            # An entry belongs to a topic when one of its blocks overlaps a video range the topic's subtree cites.
            ranges = {}
            subtree = {item.id for item in evidence.subtree(topic_id)}
            for reference in evidence.graph.references:
                source = evidence.sources.get(reference.source_id)
                if reference.topic_id not in subtree or source is None or source.kind != "video":
                    continue
                ranges.setdefault(source.id, []).append(
                    (reference.start_seconds, reference.end_seconds)
                    if reference.start_seconds is not None
                    else (0, None)
                )
        ranked = rank_style_entries(style.entries, aspect=aspect, video_ranges=ranges)
        return len(ranked), [
            self._style_row(evidence, entry) for entry in ranked[offset : offset + size]
        ]

    def _style_row(self, evidence: ClassEvidence, entry: StyleEntry) -> dict[str, object]:
        sources = []
        for item in entry.sources:
            source = evidence.sources.get(item.source_id)
            # A video this class's graph does not cite has no link here.
            if source is None:
                continue
            end = item.block_start + STYLE_BLOCK_SECONDS
            if source.duration_seconds:
                end = max(item.block_start + 1, min(end, source.duration_seconds))
            citation = _Citation(
                evidence.graph.class_id,
                evidence.graph.graph_id,
                source,
                "time",
                item.block_start,
                end,
            )
            link = self._source_link(citation, evidence.graph.class_code)
            self._style_links[evidence.graph.class_code, link] = citation
            sources.append({"link": link, "location": f"{_clock(item.block_start)}–{_clock(end)}"})
        return {
            "aspect": entry.aspect,
            "statement": entry.statement,
            "excerpt": entry.excerpt,
            "sources": sources,
        }

    async def lecturer_style_context(self, class_code: str) -> dict[str, str] | None:
        """The five summaries under their aspect names, for the starting context; None without a profile."""

        style = await self.lecturer_style(class_code)
        if style is None:
            return None
        return {
            name: style.summaries[key]
            for key, name in STYLE_ASPECTS.items()
            if style.summaries.get(key)
        }

    def _topic_references(
        self, evidence: ClassEvidence, topic_id: UUID, order: dict[UUID, int]
    ) -> dict[str, object]:
        references = sorted(
            (ref for ref in evidence.graph.references if ref.topic_id in order),
            key=lambda ref: (order[ref.topic_id], ref.position),
        )
        subtopics = [ref for ref in references if ref.topic_id != topic_id]
        return {
            "references": [
                self._reference_row(evidence, ref) for ref in references if ref.topic_id == topic_id
            ],
            "subtopic_references": [
                {"topic_id": str(ref.topic_id), **self._reference_row(evidence, ref)}
                for ref in subtopics[:SUBTOPIC_REFERENCES_SHOWN]
            ],
            "subtopic_references_not_shown": max(0, len(subtopics) - SUBTOPIC_REFERENCES_SHOWN),
        }

    @staticmethod
    def _topic_questions(
        evidence: ClassEvidence, subtree: Collection[UUID]
    ) -> list[dict[str, object]]:
        return [
            {
                "question_id": str(answer.question.id),
                "exam": attempt.exam_title,
                "number": answer.question.position + 1,
                "type": answer.question.type,
                "bloom_level": answer.question.bloom_level.label,
                "topic_scores": [
                    {
                        "topic_id": str(score.topic_id),
                        "score": _score(score.score),
                        "passed": evidence.topic_passed(answer, score.topic_id, score.score),
                    }
                    for score in answer.topics
                    if score.topic_id in subtree
                ],
            }
            for attempt, answer in evidence.latest
            if any(score.topic_id in subtree for score in answer.topics)
        ]

    async def list_graded_answers(
        self,
        class_code: str,
        exam_id: str | None,
        topic_id: str | None,
        only_failed: bool,
        limit: int = ANSWER_ROWS_LIMIT,
        offset: int = 0,
    ) -> dict[str, object]:
        versions = (
            [await self._for_topic(class_code, _uuid(topic_id))]
            if topic_id
            else await self.revisions(class_code)
        )
        subtree = {item.id for item in versions[0].subtree(_uuid(topic_id))} if topic_id else None
        rows = []
        for evidence in versions:
            for attempt, answer in evidence.latest:
                if exam_id is not None and str(attempt.exam_id) != exam_id:
                    continue
                if subtree is not None and not any(
                    score.topic_id in subtree for score in answer.topics
                ):
                    continue
                scores = [
                    {
                        "topic_id": str(score.topic_id),
                        "title": evidence.title(score.topic_id),
                        "score": _score(score.score),
                        "passed": evidence.topic_passed(answer, score.topic_id, score.score),
                    }
                    for score in answer.topics
                ]
                if only_failed and all(score["passed"] for score in scores):
                    continue
                rows.append(
                    {
                        "question_id": str(answer.question.id),
                        "exam": attempt.exam_title,
                        "number": answer.question.position + 1,
                        "type": answer.question.type,
                        "bloom_level": answer.question.bloom_level.label,
                        "score": _points(answer.earned_points, answer.question.points),
                        "topic_scores": scores,
                        "link": self._handle(
                            _question_link(class_code, str(answer.question.id)), "Q"
                        ),
                    }
                )
        return {
            "class_code": class_code,
            "matches": len(rows),
            "answers": rows[offset : offset + min(limit, ANSWER_ROWS_LIMIT)],
            "more": max(0, len(rows) - offset - min(limit, ANSWER_ROWS_LIMIT)),
        }

    def _material_references(
        self, evidence: ClassEvidence, answer: GradedAnswer
    ) -> list[dict[str, object]]:
        """Direct links for each assessed topic in the question's own graph revision."""
        topic_ids = (
            *answer.question.topic_ids,
            *(entry.topic_id for entry in answer.question.rubric),
            *(score.topic_id for score in answer.topics),
        )
        grouped: dict[UUID, list[Reference]] = {topic_id: [] for topic_id in topic_ids}
        for ref in evidence.graph.references:
            if ref.topic_id in grouped:
                grouped[ref.topic_id].append(ref)
        return [
            {
                "topic_id": str(topic_id),
                "topic": evidence.title(topic_id),
                "references": [
                    self._reference_row(evidence, ref)
                    for ref in sorted(refs, key=lambda item: item.position)
                ],
            }
            for topic_id, refs in grouped.items()
        ]

    async def read_graded_answers(
        self, class_code: str, question_ids: list[str]
    ) -> list[dict[str, object]]:
        output = []
        for question_id in question_ids:
            evidence = await self._for_question(class_code, question_id)
            rows = [
                (attempt, answer)
                for attempt in evidence.attempts
                for answer in attempt.answers
                if answer.question.id == question_id
            ]
            attempt, answer = next((row for row in rows if row[1].is_latest), rows[-1])
            question = answer.question
            output.append(
                {
                    "question_id": str(question.id),
                    "exam": attempt.exam_title,
                    "number": question.position + 1,
                    "type": question.type,
                    "bloom_level": question.bloom_level.label,
                    "question": question.content,
                    "choices": [
                        {
                            "label": choice.label,
                            "content": choice.content,
                            "is_correct": choice.is_correct,
                            "selected": choice.position in answer.selected_choices,
                        }
                        for choice in question.choices
                    ],
                    "explanation": question.explanation,
                    "rubric": [
                        {
                            "topic_id": str(entry.topic_id),
                            "topic": evidence.title(entry.topic_id),
                            "weight": entry.weight,
                            "criteria": entry.criteria,
                        }
                        for entry in question.rubric
                    ],
                    "student_response": _clip(answer.response_text, RESPONSE_TEXT_LIMIT)
                    if answer.response_text
                    else None,
                    "absent": attempt.absent,
                    # V174: the loader already blanked what the exam's switch hides; these say why a field is empty.
                    "paper": attempt.paper,
                    "details_hidden": attempt.details_hidden,
                    "score": _points(answer.earned_points, question.points),
                    "grader_feedback": answer.feedback,
                    "criterion_results": [
                        {
                            "topic": evidence.title(result.topic_id),
                            "criterion": result.criterion,
                            "points": _points(result.points, result.max_points),
                            "level": result.level,
                            "comment": result.comment,
                            "evidence": _clip(result.evidence, RESPONSE_TEXT_LIMIT)
                            if result.evidence
                            else None,
                        }
                        for result in answer.criteria
                    ],
                    "topic_scores": [
                        {
                            "topic_id": str(score.topic_id),
                            "topic": evidence.title(score.topic_id),
                            "score": _score(score.score),
                            "passed": evidence.topic_passed(answer, score.topic_id, score.score),
                            "feedback": score.feedback,
                        }
                        for score in answer.topics
                    ],
                    "material_references": self._material_references(evidence, answer),
                    "graded_at": answer.graded_at,
                    "link": self._handle(_question_link(class_code, str(question.id)), "Q"),
                    "earlier_attempts": [
                        {
                            "submitted_at": earlier.submitted_at,
                            "score": _points(earlier_answer.earned_points, question.points),
                            "absent": earlier.absent,
                        }
                        for earlier, earlier_answer in rows
                        if earlier_answer is not answer
                    ],
                }
            )
        return output

    async def topic_status(self, class_code: str, topic_id: str) -> dict[str, object]:
        """A topic's colour, its four Bloom cells and every child's colour, for a status card."""

        evidence = await self._for_topic(class_code, _uuid(topic_id))
        topic = evidence.topic(_uuid(topic_id))
        colours = evidence.colours[topic.id]
        children = evidence.children.get(topic.id, [])
        return {
            "class_code": class_code,
            "topic_id": str(topic.id),
            "title": topic.title,
            "path": evidence.path(topic.id),
            "colour": colours.colour,
            "levels": [
                {
                    "level": level.value,
                    "passed": cell.passed,
                    "total": cell.total,
                    "colour": cell.colour,
                }
                for level, cell in colours.levels.items()
            ],
            "children": [
                {
                    "topic_id": str(child.id),
                    "title": child.title,
                    "colour": evidence.colours[child.id].colour,
                }
                for child in children
            ],
        }

    async def exam_question(self, class_code: str, question_id: str) -> dict[str, object]:
        """The student's latest graded answer to one question, for a review card."""

        evidence = await self._for_question(class_code, question_id)
        row = next(
            (
                (attempt, answer)
                for attempt, answer in evidence.latest
                if str(answer.question.id) == question_id
            ),
            None,
        )
        if row is None:
            raise LookupError(
                f"Question {question_id} has no graded answer of this student in {class_code}. "
                "Call list_graded_answers for this class and copy the matching question_id exactly."
            )
        attempt, answer = row
        question = answer.question
        return {
            "class_code": class_code,
            "question_id": str(question.id),
            "exam": attempt.exam_title,
            "number": question.position + 1,
            "type": question.type,
            "bloom_level": question.bloom_level.value,
            "question": question.content,
            "choices": [
                {
                    "label": choice.label,
                    "content": choice.content,
                    "is_correct": choice.is_correct,
                    "selected": choice.position in answer.selected_choices,
                }
                for choice in question.choices
            ],
            "response": _clip(answer.response_text, RESPONSE_TEXT_LIMIT)
            if answer.response_text
            else None,
            "absent": attempt.absent,
            "earned_points": answer.earned_points,
            "points": question.points,
            "feedback": answer.feedback,
            "explanation": question.explanation,
        }

    def mention_link(
        self,
        evidence: ClassEvidence,
        *,
        topic_id: UUID | None = None,
        attempt_id: UUID | None = None,
        question_id: str | None = None,
        label: str,
    ) -> str:
        if topic_id is not None:
            address, kind, identifier = _topic_link(evidence, topic_id), "T", str(topic_id)
        elif attempt_id is not None:
            address, kind, identifier = (
                _exam_link(evidence.graph.class_code, attempt_id),
                "E",
                str(attempt_id),
            )
        elif question_id is not None:
            address, kind, identifier = (
                _question_link(evidence.graph.class_code, question_id),
                "Q",
                question_id,
            )
        else:
            raise ValueError("Missing reference")
        self._mention_labels[address] = (identifier, label)
        return self._handle(address, kind)

    async def source_location(
        self,
        evidence: ClassEvidence,
        source: Source,
        unit: str | None = None,
        start: int = 0,
        end: int = 0,
        *,
        inline_limit: int = 1200,
    ) -> dict[str, object]:
        """A tag grants only this turn's source and range. Whole files start as metadata."""
        graph = evidence.graph
        citation = _Citation(graph.class_id, graph.graph_id, source, unit, start, end)
        kind = unit or source_unit(graph, source) or "part"
        handle = self._source_link(citation, graph.class_code)
        self._tagged[handle] = (evidence, citation, kind)
        row: dict[str, object] = {
            "title": source.title,
            "unit": kind,
            "link": handle,
        }
        limit = (
            source.page_count
            if kind == "page"
            else source.duration_seconds
            if kind == "time"
            else None
        )
        if not unit:
            if limit:
                row["limit"] = limit
            return row
        row.update(start=start, end=end)
        # An explicit range must be valid before admission. Known page/time bounds
        # let us defer material I/O for broad selections until the agent needs it.
        small = end - start < {"page": 2, "cell": 4, "line": 40, "time": 90}[kind]
        if not small and limit:
            return row
        try:
            rows = await self._tag_rows(evidence, citation, kind)
        except _LocationOnly as error:
            if not limit:
                raise ValueError("Unverifiable source range") from error
            row["note"] = str(error)
            return row
        if not rows and not limit:
            raise ValueError("Invalid source range")
        if not rows:
            row["note"] = "No readable text at this location."
        if small and rows:
            snippet, _, _, more = read_window(rows, 0, inline_limit)
            row["excerpt"] = f"[{rows[0][0]}] {snippet}"
            if more:
                row["next_offset"] = more
        return row

    async def _tag_rows(
        self,
        evidence: ClassEvidence,
        citation: _Citation,
        kind: str,
    ) -> list[tuple[int, str]]:
        """Use the engine's page/time markers and the viewer's cell or line order."""
        source = citation.source
        key = (source.id, kind)
        if key not in self._tag_rows_by_source:
            async with self._tag_locks.setdefault(source.id, asyncio.Lock()):
                if key not in self._tag_rows_by_source:
                    self._tag_rows_by_source[key] = await self._load_tag_rows(citation, kind)
        digest, rows = self._tag_rows_by_source[key]
        if digest and any(
            ref.document_locator and ref.document_locator.source_revision_sha256 != digest
            for ref in evidence.graph.references
            if ref.source_id == source.id
        ):
            raise ValueError("Stale document revision")
        if not citation.unit:
            return rows
        if kind in ("cell", "line") and citation.end > len(rows):
            raise ValueError("Invalid document range")
        stop = citation.end if kind == "time" else citation.end + 1
        return [row for row in rows if citation.start <= row[0] < stop]

    async def _load_tag_rows(
        self, citation: _Citation, kind: str
    ) -> tuple[str | None, list[tuple[int, str]]]:
        source = citation.source
        if kind in ("line", "cell"):
            raw = await self._source_file(citation.course_id, source.id)
            text = raw.decode("utf-8")
            bodies = self._passages.notebook_sources(text) if kind == "cell" else text.splitlines()
            return hashlib.sha256(raw).hexdigest(), list(enumerate(bodies, 1))
        text = await self._source_text(citation.course_id, source.id)
        if kind == "part":
            return None, list(enumerate((text[i : i + 1600] for i in range(0, len(text), 1600)), 1))
        timed = kind == "time"
        rows = self._passages.marked_segments(
            text,
            page_start=None if timed else 1,
            page_end=None if timed else source.page_count or 999999999,
            start_seconds=0 if timed else None,
            end_seconds=(source.duration_seconds or 999999999) if timed else None,
        )
        return None, list(rows)

    async def read_tagged_source(
        self,
        link: str,
        query: str = "",
        start: int | None = None,
        end: int | None = None,
        offset: int = 0,
        *,
        limit: int = 4,
        search_offset: int = 0,
        include_images: bool = False,
        see_as_image: bool = False,
    ) -> dict[str, object]:
        """Search or read a passage within the original tag, continuing at the returned offset."""
        _check_image_flags(include_images, see_as_image)
        if link not in self._tagged:
            raise ValueError(
                "Use a source link from this message's tagged_evidence only. "
                "For a course reference, call read_reference with the reference_id "
                "from topic_details or read_graded_answers."
            )
        evidence, tag, kind = self._tagged[link]
        try:
            rows = await self._tag_rows(evidence, tag, kind)
        except _LocationOnly as error:
            return {"note": str(error)}
        if not rows:
            return {"note": "No readable text at this location."}
        timed = kind == "time"
        if start is not None:
            stop = end if end is not None else start + int(timed)
            if start < (0 if timed else 1) or stop < start + int(timed):
                raise ValueError("Invalid range")
            if tag.unit and (start < tag.start or stop > tag.end):
                raise ValueError("Stay within the selected range")
            rows = [row for row in rows if start <= row[0] < stop + int(not timed)]
        elif end is not None:
            raise ValueError("Supply start with end")
        if not rows:
            return {"note": "No readable text at this location."}

        def cite(first: int, last: int) -> str:
            if kind == "part":
                return link
            if timed:
                # A transcript marker starts a paragraph, not a one-second clip.
                bound = tag.end if tag.unit else tag.source.duration_seconds
                following = next(
                    (
                        key
                        for key, _ in self._tag_rows_by_source[tag.source.id, kind][1]
                        if key > last
                    ),
                    None,
                )
                last = (
                    min(following, bound) if following and bound else following or bound or last + 1
                )
                if end is not None:
                    last = min(last, end)
            return self._source_link(
                replace(tag, unit=kind, start=first, end=last), evidence.graph.class_code
            )

        if query or start is None:
            if query:
                matches, more = search(rows, query, _folded, limit, search_offset)
            else:
                matches, more = sample(rows), 0
            hits = [
                {"at": key, "offset": pos, "text": text, "link": cite(key, key)}
                for key, pos, text in matches
            ]
            found: dict[str, object] = {"unit": kind, "matches": hits, "more": more}
            if include_images or see_as_image:
                found["note"] = "Images come with a read, not a search; read start=at for them."
            return found
        text, first, last, more = read_window(rows, offset, PASSAGE_CHAR_LIMIT)
        row: dict[str, object] = {"text": text, "link": cite(first, last)}
        if more:
            row["next_offset"] = more
        pages = list(range(first, last + 1)) if kind == "page" else []
        await self._attach_slide_images(
            row, "text", tag.course_id, tag.source, pages, include_images, see_as_image
        )
        return row

    def _source_link(self, citation: _Citation, class_code: str) -> str:
        source, unit = citation.source, citation.unit
        start, end = citation.start, citation.end
        if unit == "time":
            location = f"{_clock(start)} to {_clock(end)}"
        elif unit == "page":
            location = f"page {start}" if start == end else f"pages {start}-{end}"
        elif unit:
            location = f"{unit}s {start} to {end}"
        else:
            location = "whole source"
        address = citation.address
        handle = self._handle(address, "V" if source.youtube_video_id else "S")
        self._citations[address] = citation
        self._handed_out[address] = {
            "kind": "source",
            "id": address,
            "source_id": str(source.id),
            "class_code": class_code,
            "title": source.title,
            "source_kind": source.kind,
            "location": location,
            "topic": "",
            "link": address,
        }
        return handle

    async def _material_rows(
        self,
        evidence: ClassEvidence,
        source: Source,
    ) -> list[tuple[_Citation, str]]:
        graph = evidence.graph
        unit = source_unit(graph, source)
        if source.kind == "document" and unit is None:
            # A notebook may have neither an extension in its title nor a graph reference.
            unit = "cell"
        if (
            unit is None
            or source.kind == "syllabus"
            or (source.kind == "document" and unit != "cell")
        ):
            return []
        whole = _Citation(graph.class_id, graph.graph_id, source)
        rows = await self._tag_rows(evidence, whole, unit)
        locations = []
        for index, (start, body) in enumerate(rows):
            end = start
            if unit == "time":
                end = (
                    rows[index + 1][0]
                    if index + 1 < len(rows)
                    else source.duration_seconds or start + 1
                )
            locations.append((replace(whole, unit=unit, start=start, end=end), body))
        return locations

    def _material_row(
        self, class_code: str, ref_id: UUID, citation: _Citation
    ) -> dict[str, object]:
        link = self._source_link(citation, class_code)
        return {
            "reference_id": str(ref_id),
            "source": citation.source.title,
            "kind": citation.source.kind,
            "location": _range_label(citation.unit, citation.start, citation.end, "en"),
            "link": link,
        }

    async def search_materials(
        self, class_code: str, queries: list[str], offset: int = 0
    ) -> dict[str, object]:
        """Search authorized class sources in graph order, independent of topic links."""
        if offset < 0 or not any(re.search(r"\w", q) for q in queries):
            raise ValueError("Provide search words and a non-negative offset")
        # Different graph revisions can share the same course files.
        sources: dict[UUID, tuple[ClassEvidence, Source]] = {}
        for evidence in await self.revisions(class_code, all_versions=True):
            for source in evidence.graph.sources:
                sources.setdefault(source.id, (evidence, source))
        ordered = list(sources.values())
        locations: list[tuple[_Citation, str]] = []
        skipped = 0
        # Bound storage concurrency and preserve source order even if reads finish out of order.
        for start in range(0, len(sources), 4):
            batch = await asyncio.gather(
                *(self._material_rows(*pair) for pair in ordered[start : start + 4]),
                return_exceptions=True,
            )
            for rows in batch:
                if isinstance(rows, (_LocationOnly, ValueError, TutorUnavailable)):
                    skipped += 1
                elif isinstance(rows, BaseException):
                    raise rows
                else:
                    locations.extend(rows)
        matches, more = await asyncio.to_thread(
            search_passages,
            (body for _, body in locations),
            queries,
            MATERIAL_HITS,
            offset,
        )
        hits = []
        for match in matches:
            citation, body = locations[match.index]
            ref_id = uuid5(citation.source.id, citation.address)
            row = self._material_row(class_code, ref_id, citation)
            label = _clock(citation.start) if citation.unit == "time" else str(citation.start)
            self._material_hits[class_code, ref_id] = (citation, Passage(label, body))
            hits.append({**row, "matched_terms": match.matched_terms, "excerpt": match.excerpt})
        result: dict[str, object] = {"hits": hits, "more": more}
        if more:
            result["next_offset"] = offset + len(hits)
        if skipped:
            result["note"] = f"Could not search {skipped} source(s)."
        return result

    async def read_reference(
        self,
        class_code: str,
        reference_id: str,
        *,
        offset: int = 0,
        char_limit: int = PASSAGE_CHAR_LIMIT,
        include_images: bool = False,
        see_as_image: bool = False,
    ) -> dict[str, object]:
        """The passages a reference cites, cut to ``char_limit`` characters in all.

        The tool keeps the default; the evaluation's judge reads passages whole with a larger limit.
        """

        _check_image_flags(include_images, see_as_image)
        style = self._style_links.get((class_code, reference_id.strip()))
        if style is None and reference_id.strip().startswith("/l/"):
            raise LookupError(
                f"{reference_id} is not a lecturer style source link of {class_code} from this turn; "
                "call read_lecturer_style again and copy a returned link"
            )
        ref_id = None if style else _uuid(reference_id, recover_with="topic_details")
        direct = self._material_hits.get((class_code, ref_id)) if ref_id else None
        if style is not None:
            row = {
                "reference_id": reference_id.strip(),
                "source": style.source.title,
                "kind": style.source.kind,
                "location": _range_label("time", style.start, style.end, "en"),
                "link": self._source_link(style, class_code),
            }
            try:
                text = await self._source_text(style.course_id, style.source.id)
            except _LocationOnly as error:
                row["note"] = f"{error}; cite its location only."
                return row
            segments = self._passages.marked_segments(
                text,
                page_start=None,
                page_end=None,
                start_seconds=style.start,
                end_seconds=style.end,
            )
            passages = [Passage(_clock(key), body) for key, body in segments]
            course_id, source = style.course_id, style.source
            whole_source = paged = False
        elif direct and ref_id:
            citation, passage = direct
            row = self._material_row(class_code, ref_id, citation)
            passages = [passage]
            course_id, source = citation.course_id, citation.source
            whole_source = False
            paged = citation.unit == "page"
        else:
            assert ref_id is not None
            versions = await self.revisions(class_code, all_versions=True)
            evidence = next((item for item in versions if ref_id in item.references), versions[0])
            reference = evidence.references.get(ref_id)
            if reference is None:
                raise LookupError(
                    f"Reference {reference_id} is not in the {class_code} graph; use topic_details"
                )
            row = self._reference_row(evidence, reference)
            row["topic"] = evidence.topics[reference.topic_id].title
            try:
                passages = await self._cited_passages(evidence.graph.class_id, reference)
            except _LocationOnly as error:
                row["note"] = f"{error}; cite its location only."
                return row
            course_id = evidence.graph.class_id
            source = evidence.sources.get(reference.source_id)
            whole_source = _cites_whole_source(reference)
            paged = reference.page_start is not None
        total = sum(len(passage.text) for passage in passages)
        if offset < 0 or (offset and offset >= total):
            raise ValueError("Offset is outside the cited passage")
        if whole_source and not offset:
            row["note"] = "The reference cites the whole source; this is its beginning."
        stop = offset + char_limit
        excerpt: list[dict[str, str]] = []
        cursor = 0
        for passage in passages:
            if cursor >= stop:
                break
            start = max(0, offset - cursor)
            text = passage.text[start : stop - cursor]
            if text:
                excerpt.append({"at": passage.label, "text": text})
            cursor += len(passage.text)
        row["passages"] = excerpt
        row["truncated"] = stop < total
        if stop < total:
            row["next_offset"] = stop
        pages = [int(item["at"]) for item in excerpt if item["at"].isdigit()] if paged else []
        await self._attach_slide_images(
            row,
            "passages",
            course_id,
            source,
            pages,
            include_images,
            see_as_image,
        )
        return row

    async def _attach_slide_images(
        self,
        row: dict[str, object],
        text_field: str,
        course_id: UUID,
        source: Source | None,
        pages: list[int],
        include_images: bool,
        see_as_image: bool,
    ) -> None:
        """Add the read slides' images under ``_images``; ``see_as_image`` drops their text."""

        if not (include_images or see_as_image):
            return
        if source is None or source.kind != "slides" or not pages:
            row["note"] = "Images are available for slide pages only; this is the text."
            return
        pages = sorted(set(pages))[:IMAGE_PAGE_LIMIT]
        try:
            raw, media_type = await self._slide_file(course_id, source.id, pdf=see_as_image)
            if see_as_image:
                images = await asyncio.to_thread(self._passages.slide_page_images, raw, pages)
            else:
                images = await asyncio.to_thread(
                    self._passages.slide_pictures, raw, media_type, pages
                )
        except _LocationOnly as error:
            row["note"] = f"{error}; this is the text."
            return
        except TutorUnavailable:
            raise
        except Exception:
            row["note"] = "The slides could not be turned into images; this is the text."
            return
        images = images[:IMAGE_LIMIT]
        if not images:
            row["note"] = (
                "These slides could not be rendered; this is the text."
                if see_as_image
                else "These slides place no pictures of their own."
            )
            return
        label = "slide {}" if see_as_image else "picture on slide {}"
        row["images"] = [label.format(page) for page, _ in images]
        row["_images"] = [data for _, data in images]
        if see_as_image:
            row.pop(text_field, None)

    async def _slide_file(
        self, course_id: UUID, source_id: UUID, *, pdf: bool
    ) -> tuple[bytes, str]:
        """The slide source's original file, or with ``pdf`` the PDF its pages render from."""

        key = (source_id, pdf)
        if key not in self._slide_files:
            try:
                if pdf:
                    locator = await self._progress.get_student_class_source_slide_pdf_locator(
                        self._actor, course_id, source_id
                    )
                else:
                    locator = await self._progress.get_student_class_source_file_locator(
                        self._actor, course_id, source_id
                    )
            except TutorNotFound as error:
                raise _LocationOnly("No PDF of these slides is available yet") from error
            raw = await self._read(locator, "The slide file", SLIDE_FILE_MAX_BYTES)
            self._slide_files[key] = (raw, locator.media_type)
        return self._slide_files[key]

    async def _cited_passages(self, course_id: UUID, reference: Reference) -> list[Passage]:
        """The passages a reference cites, cut by the exam engine's rules; ``_LocationOnly`` when none can be read."""

        document = reference.document_locator
        if document is not None:
            raw = await self._source_file(course_id, reference.source_id)
            # Cells and lines are numbered in the cited revision only, as in the viewer and the exam's evidence.
            if hashlib.sha256(raw).hexdigest() != document.source_revision_sha256:
                raise _LocationOnly("The file has changed since this reference was made")
            try:
                cut = self._passages.document_range(raw.decode("utf-8"), document)
            except UnicodeDecodeError as error:
                raise _LocationOnly("The source file could not be read") from error
            if cut is None:
                cited = "cells" if isinstance(document, NotebookCellLocator) else "lines"
                raise _LocationOnly(f"The cited {cited} are not in the file")
            return [Passage(_location(reference), cut)] if cut.strip() else []
        text = await self._source_text(course_id, reference.source_id)
        if _cites_whole_source(reference):
            return [Passage("start", text)]
        timed = reference.start_seconds is not None
        segments = self._passages.marked_segments(
            text,
            page_start=reference.page_start,
            page_end=reference.page_end,
            start_seconds=reference.start_seconds,
            end_seconds=reference.end_seconds,
        )
        return [Passage(_clock(key) if timed else str(key), body) for key, body in segments]

    async def _source_text(self, course_id: UUID, source_id: UUID) -> str:
        if source_id not in self._source_texts:
            try:
                locator = await self._progress.get_student_class_source_text_locator(
                    self._actor,
                    course_id,
                    source_id,
                )
            except TutorNotFound as error:
                raise _LocationOnly("There is no extracted text for this source") from error
            raw = await self._read(locator, "The source text")
            try:
                self._source_texts[source_id] = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise _LocationOnly("The source text could not be read") from error
        return self._source_texts[source_id]

    async def _source_file(self, course_id: UUID, source_id: UUID) -> bytes:
        """The source's original file, which notebook and code references are cut from."""

        if source_id not in self._source_files:
            try:
                locator = await self._progress.get_student_class_source_file_locator(
                    self._actor,
                    course_id,
                    source_id,
                )
            except TutorNotFound as error:
                raise _LocationOnly("The source file is not available") from error
            self._source_files[source_id] = await self._read(locator, "The source file")
        return self._source_files[source_id]

    async def _read(
        self,
        locator: KnowledgeGraphSourceTextLocator | KnowledgeGraphSourceFileLocator,
        name: str,
        maximum_size_bytes: int = SOURCE_TEXT_MAX_BYTES,
    ) -> bytes:
        try:
            return await self._object_storage.read_bytes(
                locator.object_key_ref,
                version_ref=locator.version_ref,
                maximum_size_bytes=maximum_size_bytes,
            )
        except ObjectStorageOperationFailed as error:
            # Only a transient failure is worth retrying; an oversized or broken object stays unreadable.
            if error.retryable:
                raise TutorUnavailable(f"{name} is temporarily unavailable") from error
            raise _LocationOnly(f"{name} could not be read") from error

    def cited_in(self, text: str) -> list[dict[str, object]]:
        """The references handed out this turn whose links the reply uses, in order of first use."""

        cited: dict[str, dict[str, object]] = {}
        for href in link_guard.links_in(text):
            for link in self._group_members.get(href, [href]):
                if link in self._handed_out:
                    cited[link] = self._handed_out[link]
        return list(cited.values())

    async def _number_cells(self, address: str, citation: _Citation) -> _Citation:
        locator = citation.notebook
        if locator is None:
            return citation
        key = (citation.source.id, locator.source_revision_sha256)
        if key not in self._notebook_positions:
            positions = {}
            try:
                raw = await self._source_file(citation.course_id, citation.source.id)
                if hashlib.sha256(raw).hexdigest() == locator.source_revision_sha256:
                    ids = self._passages.notebook_ids(raw.decode("utf-8"))
                    positions = {cell: index for index, cell in enumerate(ids, 1)}
            except (_LocationOnly, TutorUnavailable, UnicodeDecodeError):
                # Leave the original viewer link intact when the file cannot be verified.
                pass
            self._notebook_positions[key] = positions
        positions = self._notebook_positions[key]
        start, end = positions.get(locator.start_cell_id), positions.get(locator.end_cell_id)
        if not start or not end or end < start:
            self._handed_out[address]["location"] = "notebook cells"
            return citation
        self._handed_out[address]["location"] = f"cells {start} to {end}"
        return replace(citation, unit="cell", start=start, end=end, notebook=None)

    def _citation_group(self, addresses: list[str]) -> str:
        """One title per file, with separate viewer links for disjoint ranges."""
        groups: dict[tuple[UUID, UUID, UUID], list[str]] = {}
        for address in dict.fromkeys(addresses):
            item = self._citations[address]
            groups.setdefault((item.course_id, item.graph_id, item.source.id), []).append(address)
        links = []
        for group in groups.values():
            # A whole-file link carries the title when followed by specific passages.
            group.sort(
                key=lambda key: (self._citations[key].unit or "", self._citations[key].start)
            )
            ranges: list[tuple[_Citation, list[str]]] = []
            for address in group:
                item = self._citations[address]
                # Transcript ranges are half open. All other viewer positions are inclusive.
                if (
                    ranges
                    and item.unit == ranges[-1][0].unit
                    and item.start <= ranges[-1][0].end + (item.unit != "time")
                ):
                    earlier, members = ranges[-1]
                    members.append(address)
                    ranges[-1] = (replace(earlier, end=max(earlier.end, item.end)), members)
                else:
                    ranges.append((item, [address]))
            for index, (item, members) in enumerate(ranges):
                target = members[0]
                if item.end != self._citations[target].end:
                    target = item.address
                if len(members) > 1:
                    self._group_members[target] = list(
                        dict.fromkeys([*self._group_members.get(target, []), *members])
                    )
                label = (
                    _range_label(item.unit, item.start, item.end, self._language)
                    if index
                    else _label(item.source.title, item, self._language)
                )
                links.append(link_guard.markdown_link(label, target))
        return " ".join(links)

    async def guard_links(self, text: str) -> str:
        """The text with the chat's handles turned back into addresses, and every link that points
        to nothing in this chat's classes made plain text.

        A link handed out this turn passes as it is. Any other topic, source or YouTube link passes
        when its class graph has that item, and an exam or question link when the student has that
        graded attempt or answer in the class, which keeps a link copied from an earlier reply. A
        class whose evidence cannot be read keeps its own app links, since they cannot be checked.
        """

        self._group_members.clear()
        text = link_guard.expand_handles(text, self._addresses)
        await self._recall_citations(link_guard.links_in(text))
        if self._citations or self._mention_labels:
            labels = {}
            for href in dict.fromkeys(link_guard.links_in(text)):
                citation = self._citations.get(href)
                if citation:
                    self._citations[href] = await self._number_cells(href, citation)
                    labels[href] = citation.source.title
            text = link_guard.label_handles(
                text, labels, self._citation_group, fallbacks=self._mention_labels
            )
        unchecked = [
            href
            for href in link_guard.links_in(text)
            if href not in self._handed_out and href not in self._group_members
        ]
        if not unchecked:
            return text
        codes_by_id = {str(course_id): code for code, course_id in self._course_ids_by_code.items()}
        needed: set[str] = set()
        for href in unchecked:
            app = link_guard.app_link(href)
            exam = link_guard.exam_link(href)
            if app is not None and app[0] in codes_by_id:
                needed.add(codes_by_id[app[0]])
            elif exam is not None and exam[0] in self._course_ids_by_code:
                needed.add(exam[0])
            elif link_guard.youtube_video(href) is not None:
                needed.update(codes_by_id.values())
        loaded: dict[str, list[ClassEvidence] | None] = {}
        for code in sorted(needed):
            try:
                loaded[code] = await self.revisions(code, all_versions=True)
            except (TutorNotFound, TutorUnavailable):
                loaded[code] = None
        videos = {
            source.youtube_video_id
            for versions in loaded.values()
            if versions is not None
            for evidence in versions
            for source in evidence.graph.sources
            if source.youtube_video_id
        }

        def known(href: str) -> bool:
            if href in self._handed_out or href in self._group_members:
                return True
            app = link_guard.app_link(href)
            if app is not None:
                code = codes_by_id.get(app[0])
                if code is None:
                    return False
                evidence = loaded.get(code)
                return evidence is None or any(
                    _app_item_exists(item, *app[1:]) for item in evidence
                )
            exam = link_guard.exam_link(href)
            if exam is not None:
                if exam[0] not in self._course_ids_by_code:
                    return False
                evidence = loaded.get(exam[0])
                return evidence is None or any(
                    _exam_item_exists(item, *exam[1:]) for item in evidence
                )
            video = link_guard.youtube_video(href)
            if video is not None:
                return video in videos or None in loaded.values()
            return False

        return link_guard.guard_links(text, known)

    async def _recall_citations(self, hrefs: list[str]) -> None:
        """Register the source links an earlier turn handed out, so they get their title and location."""

        earlier = {self._addresses[handle] for handle in self._earlier if handle[3] in "SV"}
        wanted = [
            href for href in dict.fromkeys(hrefs) if href in earlier and href not in self._citations
        ]
        if not wanted:
            return
        for code in self._course_ids_by_code:
            try:
                versions = await self.revisions(code, all_versions=True)
            except (TutorNotFound, TutorUnavailable):
                continue
            for evidence in versions:
                wanted = [href for href in wanted if not self._recall_citation(evidence, href)]

    def _recall_citation(self, evidence: ClassEvidence, href: str) -> bool:
        """Register ``href`` when it is a source link of this class revision."""

        for reference in evidence.references.values():
            source = evidence.sources.get(reference.source_id)
            if source and _reference_address(evidence, source, reference) == href:
                self._reference_row(evidence, reference)
                return True
        query = parse_qs(urlsplit(href).query)
        unit = query.get("unit", ["time" if "end" in query else None])[0]
        start = int(query.get("start", query.get("t", ["0"]))[0].removesuffix("s"))
        end = int(query.get("end", ["0"])[0])
        graph = evidence.graph
        for source in evidence.sources.values():
            citation = _Citation(graph.class_id, graph.graph_id, source, unit, start, end)
            if citation.address == href:
                self._source_link(citation, graph.class_code)
                return True
        return False

    def _reference_row(self, evidence: ClassEvidence, reference: Reference) -> dict[str, object]:
        source = evidence.sources.get(reference.source_id)
        row: dict[str, object] = {
            "reference_id": str(reference.id),
            "role": reference.role,
            "source": source.title if source else None,
            "kind": source.kind if source else None,
            "location": _location(reference),
        }
        if source is None:
            return row
        address = _reference_address(evidence, source, reference)
        row["link"] = self._handle(address, "V" if source.youtube_video_id else "S")
        unit, start, end = _reference_range(reference)
        locator = reference.document_locator
        self._citations[address] = _Citation(
            evidence.graph.class_id,
            evidence.graph.graph_id,
            source,
            unit,
            start,
            end,
            locator if isinstance(locator, NotebookCellLocator) else None,
        )
        self._handed_out[address] = {
            "kind": "source",
            "id": str(reference.id),
            "class_code": evidence.graph.class_code,
            "source_id": str(source.id),
            "title": source.title,
            "source_kind": source.kind,
            "location": row["location"],
            "topic": evidence.topics[reference.topic_id].title,
            "link": address,
        }
        return row

    def _handle(self, address: str, kind: str) -> str:
        """The short link a tool result gives for ``address``: T topic, E exam, Q question, S source, V video."""

        handle = self._handles.get(address)
        if handle is None:
            number = self._last_numbers.get(kind, 0) + 1
            self._last_numbers[kind] = number
            handle = link_guard.handle(kind, number)
            self._handles[address] = handle
            self._addresses[handle] = address
        return handle

    @property
    def link_handles(self) -> dict[str, str]:
        """Every handle of the chat so far and the address it stands for."""

        return dict(self._addresses)

    @property
    def new_handles(self) -> dict[str, str]:
        """The handles this turn added, which are saved with it for the chat's later turns."""

        return {key: value for key, value in self._addresses.items() if key not in self._earlier}

    def with_handles(self, text: str) -> str:
        """Saved text, such as a plan step, as a tool result shows it: its own links as handles.

        A handle stands for the address only; the address is still checked when it is saved again.
        """

        for href in dict.fromkeys(link_guard.links_in(text)):
            if (
                link_guard.app_link(href) is not None
                or link_guard.exam_link(href) is not None
                or link_guard.youtube_video(href) is not None
            ):
                kind = "V" if link_guard.youtube_video(href) else _link_kind(href)
                text = re.sub(
                    rf"(\(\s*<?){re.escape(href)}(?=[\s>)])",
                    lambda match, kind=kind, href=href: match[1] + self._handle(href, kind),
                    text,
                )
        return text


class _LocationOnly(Exception):
    """Nothing of the cited source can be shown; the message says why."""


def _reference_address(evidence: ClassEvidence, source: Source, reference: Reference) -> str:
    if source.youtube_video_id:
        address = f"https://www.youtube.com/watch?v={source.youtube_video_id}"
        if reference.start_seconds is not None:
            address += f"&t={reference.start_seconds}s"
        return address
    # The app's own viewer opens the file at the cited page, time, cell or line.
    query = urlencode({"topic": str(reference.topic_id), "ref": str(reference.id)})
    return f"/student/classes/{evidence.graph.class_id}/sources/{source.id}?{query}"


def _app_item_exists(
    evidence: ClassEvidence, kind: str, item: str, query: dict[str, list[str]]
) -> bool:
    """Whether a topic or source link names a topic, source and reference of this class."""

    item_id = _maybe_uuid(item)
    if kind == "topics":
        return item_id in evidence.topics
    if item_id not in evidence.sources:
        return False
    for value in query.get("ref", []):
        reference = evidence.references.get(_maybe_uuid(value))
        if reference is None or reference.source_id != item_id:
            return False
    return all(_maybe_uuid(value) in evidence.topics for value in query.get("topic", []))


def _exam_item_exists(evidence: ClassEvidence, kind: str, item: str) -> bool:
    """Whether an exam link names one of the student's graded attempts, or a question they answered."""

    if kind == "exam":
        return any(str(attempt.id) == item for attempt in evidence.attempts)
    return any(
        str(answer.question.id) == item
        for attempt in evidence.attempts
        for answer in attempt.answers
    )


def _link_kind(href: str) -> str:
    app = link_guard.app_link(href)
    if app is not None:
        return "T" if app[1] == "topics" else "S"
    exam = link_guard.exam_link(href)
    return "E" if exam is not None and exam[1] == "exam" else "Q"


def _maybe_uuid(value: str) -> UUID | None:
    try:
        return UUID(value)
    except ValueError:
        return None


def _cites_whole_source(reference: Reference) -> bool:
    """A reference without pages, a time range, cells or lines cites its whole source."""

    return (
        reference.document_locator is None
        and reference.page_start is None
        and reference.start_seconds is None
    )


def _uuid(value: str, *, recover_with: str = "find_topics") -> UUID:
    try:
        return UUID(value)
    except ValueError as error:
        raise LookupError(
            f"Invalid identifier {value!r}. Call {recover_with} and copy the returned ID exactly."
        ) from error


def _location(reference: Reference) -> str:
    if reference.page_start is not None:
        if reference.page_end in (None, reference.page_start):
            return f"page {reference.page_start}"
        return f"pages {reference.page_start}-{reference.page_end}"
    if reference.start_seconds is not None and reference.end_seconds is not None:
        return f"{_clock(reference.start_seconds)} to {_clock(reference.end_seconds)}"
    if isinstance(reference.document_locator, NotebookCellLocator):
        return f"cells {reference.document_locator.start_cell_id} to {reference.document_locator.end_cell_id}"
    if isinstance(reference.document_locator, CodeLineLocator):
        return f"lines {reference.document_locator.line_start} to {reference.document_locator.line_end}"
    return "whole source"


def reply_language(message: str) -> str:
    """ "vi" when the student's message has Vietnamese letters, else "en": the reply's language."""

    return "vi" if re.search("[đĐ\u0300-\u036f]", unicodedata.normalize("NFD", message)) else "en"


def _reference_range(reference: Reference) -> tuple[str | None, int, int]:
    if reference.page_start is not None:
        return "page", reference.page_start, reference.page_end or reference.page_start
    if reference.start_seconds is not None and reference.end_seconds is not None:
        return "time", reference.start_seconds, reference.end_seconds
    locator = reference.document_locator
    if isinstance(locator, CodeLineLocator):
        return "line", locator.line_start, locator.line_end
    return None, 0, 0


def _range_label(unit: str | None, start: int, end: int, language: str) -> str:
    if unit is None:
        return ""
    if unit == "time":
        return f"{_clock(start)}–{_clock(end)}"
    if language == "vi":
        noun = {"page": "trang", "cell": "ô", "line": "dòng"}[unit]
    else:
        noun = unit if start == end else f"{unit}s"
    return f"{noun} {start}" if start == end else f"{noun} {start}–{end}"


def _label(title: str, reference: Reference | _Citation, language: str) -> str:
    """A label that never exposes internal cell identifiers."""
    unit, start, end = (
        (reference.unit, reference.start, reference.end)
        if isinstance(reference, _Citation)
        else _reference_range(reference)
    )
    where = _range_label(unit, start, end, language)
    if unit == "cell":
        return f"{title} · {where.capitalize()}"
    return f"{title}, {where}" if where else title


def _failed(colours: TopicColours) -> int:
    return sum(cell.total - cell.passed for cell in colours.levels.values())


def _colour_counts(evidence: ClassEvidence, topics: list[Topic]) -> dict[str, int]:
    colours = [evidence.colours[topic.id].colour for topic in topics]
    return {name: colours.count(colour) for colour, name in COLOUR_NAMES.items()}


__all__ = [
    "CourseKnowledge",
    "PASSAGE_CHAR_LIMIT",
    "Passage",
    "SOURCE_TEXT_MAX_BYTES",
    "reply_language",
]


def _check_image_flags(include_images: bool, see_as_image: bool) -> None:
    if include_images and see_as_image:
        raise ValueError("Use include_images or see_as_image, not both")
