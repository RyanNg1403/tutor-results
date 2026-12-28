"""Three reduced Tutors for the Source Grounding benchmark. The deployed configuration is only read.

topics     topics are a plain list: no hierarchy, colours, levels or links to materials and answers
full       every search returns full content, so no tool opens a found item
embedding  search_materials ranks by Nemotron embedding and reranking instead of BM25
"""

import argparse
import asyncio
import copy
import os
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
from uuid import UUID, uuid5

from pydantic import Field

from application.tutor.course_knowledge import (
    MATERIAL_HITS,
    TOPIC_CONTENT_LIMIT,
    CourseKnowledge,
    Passage,
    _clip,
    _clock,
    _folded,
    _points,
    _question_link,
    _topic_link,
)
from domain.tutor import BloomLevel
from infrastructure.tutor import runtime, tool_factory
from infrastructure.tutor.tool_inputs import (
    FindTopicsInput,
    ListGradedAnswersInput,
    SearchMaterialsInput,
)
from infrastructure.tutor.tool_specs import ToolSpec, ToolSpecs, call_arguments, project
from infrastructure.tutor.tutor_config import TutorConfig, deployed_tutor_config
from tests.tutor.rqa import grounding_run as runner

VERSIONS = ("topics", "full", "embedding")
REMOVED = {
    "topics": ("topic_details", "show_topic_status"),
    "full": ("topic_details", "read_graded_answers", "read_reference"),
    "embedding": (),
}
EXCERPT = 240


def edit(text, *pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"Expected once in the deployed text, found {text.count(old)}: {old}")
        text = text.replace(old, new)
    return text


# --- Versions as configurations -----------------------------------------------------------------

CONTINUE = "For truncated passages, repeat the call with passage_offset=next_offset; finished passages are left out."

DESCRIPTIONS = {
    "topics": {
        "find_topics": 'Find topics by alternative names. Put aliases in separate phrases, e.g. ["merge sort", "sắp xếp trộn"]. One call searches all aliases.',
        "class_overview": "Read the student's exam scores; each exam attempt has a `link` to cite it. Not needed for concept explanations or source-only lookups.",
        "list_graded_answers": (
            ("with its score per topic and", "with its score and"),
            (
                "filter by exam, topic subtree or failed topics.",
                "filter by exam or by questions that lost points.",
            ),
        ),
        "read_graded_answers": (
            (
                "topic scores, material links per assessed topic, earlier",
                "grader comments, earlier",
            ),
            (
                "Use read_reference to open relevant passages",
                "Use search_materials to find relevant passages and read_reference to open them",
            ),
        ),
        "read_reference": (
            ("Open a linked course passage.", "Open a course passage found with search_materials."),
        ),
        "search_materials": (
            (" Use it when the topic's linked passages do not cover the question.", ""),
        ),
    },
    "full": {
        "find_topics": (
            (
                "returns ids for topic_details.",
                "returns topics in full: content, results per Bloom level, subtopics, graded questions and the full text of linked passages. "
                + CONTINUE,
            ),
        ),
        "list_graded_answers": "Read the student's latest graded answers in full: question, choices, key, rubric, the student's response, grader feedback, per-criterion results, topic scores, the full text of linked passages per assessed topic, earlier attempts and a `link` to cite the question; filter by exam, topic subtree or failed topics. `more` counts the rows after this page. "
        + CONTINUE,
        "search_materials": (
            (
                "Open the passages you plan to cite with read_reference.",
                "Returns full passages. " + CONTINUE,
            ),
        ),
        "show_exam_question": (("read_graded_answers adds", "list_graded_answers adds"),),
    },
    "embedding": {
        "search_materials": (("of a class by keywords.", "of a class by meaning."),),
    },
}

PROMPTS = {
    "topics": (
        (
            "Each class has a topic tree from the course materials, coloured by the student's latest graded exam answers. A cell is one topic at one Bloom level (Nhận biết, Thông hiểu, Vận dụng, Vận dụng cao, lowest first): green when most of its graded evidence passes the threshold, red when most fails, grey when nothing has assessed it yet. Grey means untested, never weak. A topic's colour is the colour of its highest assessed level.",
            "Each class has a list of topics from the course materials. Each topic has a title, a description and a link. The student's results are in their graded exam answers.",
        ),
        (
            "These terms are for your reasoning only. Speak to the student in plain words: say topic, never leaf, cell or node; say strong, weak or not tested yet, never green, red or grey; never mention",
            "Speak to the student in plain words: never mention",
        ),
        (
            "then check the responses, feedback and assessed topics with `read_graded_answers`. Open the linked passages you need with `read_reference` and cite the ones that support your answer.",
            "then check the responses and feedback with `read_graded_answers`. Find the passages you need with `search_materials`, open them with `read_reference` and cite the ones that support your answer.",
        ),
        (
            "Use `class_overview` only for results, strengths or weaknesses, once per class per turn.",
            "Use `class_overview` only for exam scores, once per class per turn. For strengths or weaknesses, read the graded answers, then find their topics with `find_topics`.",
        ),
        (
            " Use `topic_details` with `include` for the sections needed. Use `read_reference` to check or quote passages. If the linked passages do not cover the question, search the course materials with `search_materials` using several phrasings, including English/Vietnamese.",
            " Search the course materials with `search_materials` using several phrasings, including English/Vietnamese. Use `read_reference` to check or quote passages.",
        ),
        (
            "works on the red cells first, the ones with the most failed evidence and the lower Bloom levels of a topic before the higher ones, then on grey cells the student wants to check before an exam.",
            "works on the topics of the lowest-scoring answers first, then on topics the student wants to check before an exam.",
        ),
        (
            "link every step about a topic with its `class_code`, `topic_id` and the `bloom_level` of the cell it targets.",
            "give every step about a topic its `class_code`.",
        ),
        (
            'such as "Gradient descent (Vận dụng): 0 of 1 passed".',
            'such as "Question 4 of the midterm: 0.5 of 2.5 points".',
        ),
        (
            "such as every grey topic of a class, give each step one chapter or small group, link it to their parent topic, call `topic_details` only for the topics the steps link, and open the relevant subtopic passages with",
            "give each step a small group of topics, and open the relevant passages with",
        ),
    ),
    "full": (
        (
            "Find question IDs with `list_graded_answers` if needed, then check the responses, feedback and assessed topics with `read_graded_answers`. Open the linked passages you need with `read_reference` and cite the ones that support your answer.",
            "Use `list_graded_answers` to read the responses, feedback, assessed topics and linked passages. Cite the passages that support your answer.",
        ),
        (
            "Use `topic_details` with `include` for the sections needed. Use `read_reference` to check or quote passages.",
            "`find_topics` returns each topic's details and linked passages in full.",
        ),
        (
            "For graded work use `read_graded_answers` with known IDs or find them via `list_graded_answers`. Batch IDs, run",
            "For graded work use `list_graded_answers`. Run",
        ),
        (
            "call `topic_details` only for the topics the steps link, and open the relevant subtopic passages with `read_reference` before citing them.",
            "call `find_topics` only for the topics the steps link, and read the relevant subtopic passages before citing them.",
        ),
    ),
    "embedding": (),
}


class FullTopicsInput(FindTopicsInput):
    """Search or filter topics, with their passages."""

    include_images: bool = False
    see_as_image: bool = False
    passage_offset: int = Field(default=0, ge=0)


class FullAnswersInput(ListGradedAnswersInput):
    """Read graded answers, with their passages."""

    include_images: bool = False
    see_as_image: bool = False
    passage_offset: int = Field(default=0, ge=0)


class FullSearchInput(SearchMaterialsInput):
    """Search materials for full passages."""

    include_images: bool = False
    see_as_image: bool = False
    passage_offset: int = Field(default=0, ge=0)


FULL_INPUTS = {
    "find_topics": FullTopicsInput,
    "list_graded_answers": FullAnswersInput,
    "search_materials": FullSearchInput,
}


def _keep(fields, *names):
    return [field for field in fields if field["name"] in names]


def _drop(fields, *names):
    return [field for field in fields if field["name"] not in names]


def _topics_schemas(tools):
    def inputs(name, *removed):
        for key in removed:
            del tools[name]["parameters"]["properties"][key]

    def step_inputs(steps):
        for key in ("topic_id", "bloom_level"):
            del steps["items"]["properties"][key]
        steps["items"]["description"] = "One concrete next action."
        steps["items"]["properties"]["class_code"]["description"] = "The class the step is about"

    inputs("find_topics", "colour", "bloom_level", "within_topic_id", "leaves_only")
    tools["find_topics"]["output"]["fields"][1]["items"] = {
        "fields": [{"name": "title"}, {"name": "description"}, {"name": "link"}]
    }
    overview = tools["class_overview"]["output"]
    overview["fields"] = _keep(overview["fields"], "exams", "graded_questions")
    inputs("list_graded_answers", "topic_id")
    answers = tools["list_graded_answers"]
    answers["parameters"]["properties"]["only_failed"]["description"] = (
        "Only questions that did not get full points"
    )
    row = ("question_id", "exam", "number", "type", "bloom_level", "score", "link")
    answers["output"]["fields"][1]["items"] = {"fields": [{"name": name} for name in row]}
    fields = []
    for field in tools["read_graded_answers"]["output"]["items"]["fields"]:
        if field["name"] == "rubric":
            field["items"] = {"fields": [{"name": "weight"}, {"name": "criteria"}]}
        if field["name"] == "criterion_results":
            names = ("criterion", "points", "level", "comment", "evidence")
            field["items"] = {"fields": [{"name": name} for name in names]}
        if field["name"] not in ("topic_scores", "material_references"):
            fields.append(field)
        if field["name"] == "criterion_results":
            fields.append({"name": "topic_comments"})
    tools["read_graded_answers"]["output"]["items"]["fields"] = fields
    reference = tools["read_reference"]
    reference["output"]["fields"] = _drop(reference["output"]["fields"], "role", "topic")
    reference["parameters"]["properties"]["reference_id"]["description"] = (
        "A reference id from search_materials"
    )
    inputs("show_practice_question", "topic_id")
    tools["show_practice_question"]["parameters"]["properties"]["class_code"]["description"] = (
        "Class it practises"
    )
    step_inputs(tools["create_study_plan"]["parameters"]["properties"]["steps"])
    step_inputs(tools["update_study_plan"]["parameters"]["properties"]["steps"]["anyOf"][0])


def _full_schemas(tools):
    images = {
        key: tools["read_reference"]["parameters"]["properties"][key]
        for key in ("include_images", "see_as_image")
    }
    passage_offset = {
        "default": 0,
        "description": "Characters to skip in each passage. Use its next_offset to continue.",
        "minimum": 0,
        "type": "integer",
    }
    for name in FULL_INPUTS:
        tools[name]["parameters"]["properties"].update(
            copy.deepcopy(images), passage_offset=dict(passage_offset)
        )
    hits = tools["search_materials"]["output"]["fields"][0]["items"]
    fields = _drop(hits["fields"], "excerpt")
    fields.extend(
        {"name": name} for name in ("note", "passages", "truncated", "next_offset", "images")
    )
    hits["fields"] = fields
    only = (("A topic id from find_topics or topic_details", "A topic id from find_topics"),)
    plans = (
        tools["create_study_plan"]["parameters"]["properties"]["steps"],
        tools["update_study_plan"]["parameters"]["properties"]["steps"]["anyOf"][0],
    )
    for properties in (
        tools["show_topic_status"]["parameters"]["properties"],
        *(steps["items"]["properties"] for steps in plans),
    ):
        properties["topic_id"]["description"] = edit(properties["topic_id"]["description"], *only)


def _embedding_schemas(tools):
    hits = tools["search_materials"]["output"]["fields"][0]["items"]
    hits["fields"] = _drop(hits["fields"], "matched_terms")


def ablation_config(version):
    """The deployed configuration with this version's edits; a drifted deployed text stops here."""
    base = deployed_tutor_config()
    tools = {tool["name"]: tool for tool in copy.deepcopy(base.tool_specs.to_json()["tools"])}
    {"topics": _topics_schemas, "full": _full_schemas, "embedding": _embedding_schemas}[version](
        tools
    )
    for name, change in DESCRIPTIONS[version].items():
        old = tools[name]["description"]
        tools[name]["description"] = change if isinstance(change, str) else edit(old, *change)
    return TutorConfig(
        version=f"ablation-{version}",
        system_prompt=edit(base.system_prompt, *PROMPTS[version]),
        tool_specs=ToolSpecs(
            tuple(ToolSpec(**tool) for name, tool in tools.items() if name not in REMOVED[version])
        ),
    )


def benchmark_search(version):
    if version != "topics":
        return runner.BENCHMARK_SEARCH
    return edit(
        runner.BENCHMARK_SEARCH,
        (
            "After reading the linked passages, search for other relevant locations in other lectures, labs or videos with",
            "Search for relevant locations in lectures, labs and videos with",
        ),
    )


# --- What each version reads --------------------------------------------------------------------


class TopicListKnowledge(CourseKnowledge):
    """Topics without their hierarchy, results or links; answers without topics."""

    async def find_topics(
        self, class_code, query, colour, bloom_level, within_topic_id, leaves_only, limit
    ):
        alternatives = [_folded(term).split() for term in query or [] if term.strip()]
        ranked = {}
        for evidence in await self.revisions(class_code):
            for topic in evidence.graph.topics:
                if topic.id == evidence.root.id or topic.id in ranked:
                    continue
                title = _folded(topic.title)
                text = f"{title} {_folded(topic.content)}"
                scores = [
                    0 if all(word in title for word in words) else 1
                    for words in alternatives
                    if all(word in text for word in words)
                ]
                if alternatives and not scores:
                    continue
                ranked[topic.id] = (min(scores, default=0), title, str(topic.id)), evidence, topic
        rows = sorted(ranked.values(), key=lambda row: row[0])
        return {
            "matches": len(rows),
            "topics": [
                {
                    "title": topic.title,
                    "description": _clip(topic.content, TOPIC_CONTENT_LIMIT),
                    "link": self._handle(_topic_link(evidence, topic.id), "T"),
                }
                for _, evidence, topic in rows[:limit]
            ],
            "more": max(0, len(rows) - limit),
        }

    async def list_graded_answers(
        self, class_code, exam_id, topic_id, only_failed, limit=30, offset=0
    ):
        rows = [
            {
                "question_id": str(answer.question.id),
                "exam": attempt.exam_title,
                "number": answer.question.position + 1,
                "type": answer.question.type,
                "bloom_level": answer.question.bloom_level.label,
                "score": _points(answer.earned_points, answer.question.points),
                "link": self._handle(_question_link(class_code, str(answer.question.id)), "Q"),
            }
            for evidence in await self.revisions(class_code)
            for attempt, answer in evidence.latest
            if (exam_id is None or str(attempt.exam_id) == exam_id)
            and not (only_failed and answer.earned_points >= answer.question.points)
        ]
        return {
            "matches": len(rows),
            "answers": rows[offset : offset + limit],
            "more": max(0, len(rows) - offset - limit),
        }

    def _material_references(self, evidence, answer):
        return []

    async def read_graded_answers(self, class_code, question_ids):
        rows = await super().read_graded_answers(class_code, question_ids)
        for row in rows:
            row["topic_comments"] = [s["feedback"] for s in row["topic_scores"] if s["feedback"]]
        return rows


class FullKnowledge(CourseKnowledge):
    """Every search row carries what topic_details, read_graded_answers and read_reference return."""

    async def _with_passages(self, class_code, rows, offset, include_images, see_as_image):
        """The rows with their passages from ``offset``, without the ones that end before it."""
        output, images = [], []
        for row in rows:
            slides = row["kind"] == "slides"
            try:
                read = await self.read_reference(
                    class_code,
                    row["reference_id"],
                    offset=offset,
                    include_images=include_images and slides,
                    see_as_image=see_as_image and slides,
                )
            except ValueError as error:
                if offset and str(error) == "Offset is outside the cited passage":
                    continue
                raise
            if offset and "passages" not in read and "images" not in read:
                continue
            images.extend(read.pop("_images", []))
            read.pop("topic", None)
            output.append({**{k: v for k, v in row.items() if k != "excerpt"}, **read})
        return output, images

    async def full_topics(self, class_code, offset, include_images, see_as_image, **filters):
        found = await self.find_topics(class_code, **filters)
        images = []
        topics = []
        for row in found["topics"]:
            (details,) = await self.topic_details(class_code, [row["topic_id"]])
            for key in ("references", "subtopic_references"):
                details[key], added = await self._with_passages(
                    class_code, details[key], offset, include_images, see_as_image
                )
                images.extend(added)
            topics.append(
                {**details, **{k: row[k] for k in ("graph_id", "graph_version") if k in row}}
            )
        return {**found, "topics": topics, "_images": images}

    async def full_answers(self, class_code, offset, include_images, see_as_image, *filters):
        found = await self.list_graded_answers(class_code, *filters)
        images = []
        answers = await self.read_graded_answers(
            class_code, [row["question_id"] for row in found["answers"]]
        )
        for answer in answers:
            for group in answer["material_references"]:
                group["references"], added = await self._with_passages(
                    class_code, group["references"], offset, include_images, see_as_image
                )
                images.extend(added)
        return {**found, "answers": answers, "_images": images}

    async def full_search(
        self, class_code, queries, offset, passage_offset, include_images, see_as_image
    ):
        found = await self.search_materials(class_code, queries, offset)
        hits, images = await self._with_passages(
            class_code, found["hits"], passage_offset, include_images, see_as_image
        )
        return {**found, "hits": hits, "_images": images}


class EmbeddingKnowledge(CourseKnowledge):
    """search_materials ranked by the Modal app, over the same pages, cells and transcript segments."""

    def __init__(self, *, rank, **kwargs):
        super().__init__(**kwargs)
        self._rank = rank
        self._rankings = {}

    async def search_materials(self, class_code, queries, offset=0):
        if offset < 0 or not any(any(char.isalnum() for char in query) for query in queries):
            raise ValueError("Provide search words and a non-negative offset")
        sources = {}
        for evidence in await self.revisions(class_code, all_versions=True):
            for source in evidence.graph.sources:
                sources.setdefault(source.id, (evidence, source))
        key = class_code, tuple(queries)
        if key not in self._rankings:
            self._rankings[key] = await self._rank(class_code, list(queries))
        ranking = self._rankings[key]
        hits = []
        for source_id, start in ranking[offset : offset + MATERIAL_HITS]:
            rows = await self._material_rows(*sources[UUID(source_id)])
            place = [row for row in rows if row[0].start == start]
            if len(place) != 1:
                raise RuntimeError(f"Indexed passage {source_id} {start} has {len(place)} places")
            [(citation, body)] = place
            ref_id = uuid5(citation.source.id, citation.address)
            label = _clock(start) if citation.unit == "time" else str(start)
            self._material_hits[class_code, ref_id] = citation, Passage(label, body)
            hits.append(
                {**self._material_row(class_code, ref_id, citation), "excerpt": body[:EXCERPT]}
            )
        more = max(0, len(ranking) - offset - len(hits))
        result = {"hits": hits, "more": more}
        if more:
            result["next_offset"] = offset + len(hits)
        return result


KNOWLEDGE = {
    "topics": TopicListKnowledge,
    "full": FullKnowledge,
    "embedding": EmbeddingKnowledge,
}
# Error texts of the shared code that send the model to a tool this version does not have.
ERROR_TEXT = {
    "topics": (
        ("topic_details or read_graded_answers", "search_materials"),
        ("topic_details", "search_materials"),
    ),
    "full": (
        (
            " For a course reference, call read_reference with the reference_id "
            "from topic_details or read_graded_answers.",
            "",
        ),
    ),
    "embedding": (),
}


# --- Tools --------------------------------------------------------------------------------------


def _full_tools(knowledge, specs, fetched):
    def tool(run):
        spec, model = specs[run.__name__], FULL_INPUTS[run.__name__]

        async def call(**raw):
            data = await run(**call_arguments(spec.parameters, model, raw))
            images = data.pop("_images")
            call_id = tool_factory._CALL_ID.get()
            if fetched is not None and call_id:
                fetched[call_id] = data
            text = tool_factory._json(project(data, spec.output))
            if not images:
                return text
            encode = tool_factory.base64.b64encode
            return [
                {"type": "text", "text": text},
                *(
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + encode(raw).decode()},
                    }
                    for raw in images
                ),
            ]

        return tool_factory._SpecTool(
            name=spec.name,
            description=spec.model_description,
            args_schema=spec.parameters,
            coroutine=call,
        )

    async def find_topics(
        class_code,
        queries=None,
        colour=None,
        bloom_level=None,
        within_topic_id=None,
        leaves_only=False,
        limit=15,
        include_images=False,
        see_as_image=False,
        passage_offset=0,
    ):
        _check_images(include_images, see_as_image)
        return await knowledge.full_topics(
            class_code,
            passage_offset,
            include_images,
            see_as_image,
            query=queries,
            colour=tool_factory._COLOURS[colour] if colour else None,
            bloom_level=BloomLevel.from_label(bloom_level) if bloom_level else None,
            within_topic_id=within_topic_id,
            leaves_only=leaves_only,
            limit=limit,
        )

    async def list_graded_answers(
        class_code,
        exam_id=None,
        topic_id=None,
        only_failed=False,
        limit=5,
        offset=0,
        include_images=False,
        see_as_image=False,
        passage_offset=0,
    ):
        _check_images(include_images, see_as_image)
        return await knowledge.full_answers(
            class_code,
            passage_offset,
            include_images,
            see_as_image,
            exam_id,
            topic_id,
            only_failed,
            limit,
            offset,
        )

    async def search_materials(
        class_code, queries, offset=0, include_images=False, see_as_image=False, passage_offset=0
    ):
        _check_images(include_images, see_as_image)
        return await knowledge.full_search(
            class_code, queries, offset, passage_offset, include_images, see_as_image
        )

    return {run.__name__: tool(run) for run in (find_topics, list_graded_answers, search_materials)}


def _check_images(include_images, see_as_image):
    if include_images and see_as_image:
        raise ValueError("Use include_images or see_as_image, not both")


def _own_errors(tool, version):
    """Keep the shared error texts from naming a removed tool."""
    run = tool.coroutine

    async def call(**raw):
        try:
            return await run(**raw)
        except (LookupError, ValueError) as error:
            text = message = str(error.args[0]) if error.args else ""
            for old, new in ERROR_TEXT[version]:
                text = text.replace(old, new)
            if text == message:
                raise
            raise type(error)(text) from None

    tool.coroutine = call
    return tool


def ablation_tools(version, create, context, knowledge, storage, specs=None, fetched=None):
    """The deployed tools under this version's specs, without the removed ones."""
    deployed = deployed_tutor_config().tool_specs
    own = _full_tools(knowledge, specs, fetched) if version == "full" else {}
    # The deployed builder needs a spec for every tool, so removed ones keep theirs until dropped here.
    complete = ToolSpecs(
        tuple(
            specs[spec.name] if spec.name in specs.names and spec.name not in own else spec
            for spec in deployed.tools
        )
    )
    built = create(context, knowledge, storage, specs=complete, fetched=fetched)
    return [
        _own_errors(own.get(tool.name, tool), version) for tool in built if tool.name in specs.names
    ]


@contextmanager
def ablation(version, rank=None):
    """Make the runner's Tutor this version, for one isolated run."""
    config = ablation_config(version)
    knowledge = KNOWLEDGE[version]
    if version == "embedding":
        knowledge = partial(knowledge, rank=rank)
    tools = partial(ablation_tools, version, tool_factory.create_tutor_tools)
    engine = partial(runtime.LangChainTutorRuntime, config=config)
    with (
        patch.object(runtime, "create_tutor_tools", tools),
        patch.object(runtime, "LangChainTutorRuntime", engine),
        patch.object(runner, "CourseKnowledge", knowledge),
        patch.object(runner, "BENCHMARK_SEARCH", benchmark_search(version)),
        patch.object(runner, "SETUPS", ((version, "tutor"),)),
        patch.object(runner, "APPS", {}),
    ):
        yield config


async def main(args):
    if not args.approved_paid_run:
        for version in VERSIONS:
            with ablation(version) as config:
                print(version, len(config.tool_specs.names), "tools", config.sha256[:12])
        await runner.main(False, None)
        return
    rank = None
    if args.version == "embedding":
        import modal

        app = os.environ.get("SG_MATERIALS_APP", "source-grounding-materials")
        rank = modal.Cls.from_name(app, "Materials")().rank.remote.aio
    every = runner.pending_jobs

    def chosen(inputs, outputs, setups):
        jobs = every(inputs, outputs, setups)
        if not args.ids:
            return jobs
        return {pair: [r for r in rows if r["id"] in args.ids] for pair, rows in jobs.items()}

    with ablation(args.version, rank), patch.object(runner, "pending_jobs", chosen):
        await runner.main(
            True,
            args.limit,
            concurrency=args.concurrency,
            key_env=args.key_env,
            setups=runner.SETUPS,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=VERSIONS, nargs="?", default="topics")
    parser.add_argument("--approved-paid-run", action="store_true")
    parser.add_argument("--limit", type=int, help="first N instances (default: all)")
    parser.add_argument("--ids", nargs="+", help="run only these instances")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--key-env", default="OPENAI_API_KEY")
    asyncio.run(main(parser.parse_args()))
