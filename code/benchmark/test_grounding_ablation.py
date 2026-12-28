"""The reduced Tutors of the Source Grounding benchmark differ from the deployed one only as intended."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from application.tutor.course_knowledge import PASSAGE_CHAR_LIMIT
from domain.knowledge_graph import NotebookCellLocator
from domain.tutor import TopicScore
from infrastructure.tutor.tool_factory import TutorToolContext, create_tutor_tools
from infrastructure.tutor.tutor_config import deployed_tutor_config
from tests.tutor.rqa import grounding_ablation as ablation
from tests.tutor.test_agent import Storage, _context
from tests.tutor.test_course_knowledge import (
    COURSE_CODE,
    GRADIENT_ID,
    GRADIENT_QUESTION_ID,
    NOTEBOOK_SOURCE_ID,
    OLS_QUESTION_ID,
    SLIDES_SOURCE_ID,
    VIDEO_SOURCE_ID,
    ObjectStorage,
    _knowledge,
    _rich_progress,
)

SLIDES = "[slide 1]\nIntro\n[slide 2]\nLoss\n[slide 3]\nLeast squares\n[slide 4]\nResiduals"
VIDEO = "[00:00:00]\nIntro\n[00:01:00]\nGradient update"
NOTEBOOK = json.dumps(
    {
        "cells": [
            {"id": "c1", "cell_type": "code", "source": "Intro"},
            {"id": "c2", "cell_type": "code", "source": "Logistic"},
        ]
    }
)


def class_progress():
    """The shared fixture, with its notebook link pointing at this file's notebook."""
    progress = _rich_progress()
    locator = NotebookCellLocator(sha256(NOTEBOOK.encode()).hexdigest(), "c1", "c2")
    references = tuple(
        replace(reference, document_locator=locator) if reference.document_locator else reference
        for reference in progress.graph.references
    )
    return replace(progress, graph=replace(progress.graph, references=references))


def knowledge_for(version, progress=None, texts=(SLIDES, VIDEO, NOTEBOOK), **extra):
    base, storage = _knowledge(ObjectStorage(NOTEBOOK.encode()), progress or class_progress())
    knowledge = ablation.KNOWLEDGE[version](
        actor=base._actor,
        course_ids_by_code=base._course_ids_by_code,
        progress=base._progress,
        object_storage=storage,
        passages=base._passages,
        **extra,
    )
    sources = (SLIDES_SOURCE_ID, VIDEO_SOURCE_ID, NOTEBOOK_SOURCE_ID)
    knowledge._source_texts.update(zip(sources, texts, strict=True))
    return knowledge


def tools_for(version, knowledge):
    specs = ablation.ablation_config(version).tool_specs
    tools = ablation.ablation_tools(
        version, create_tutor_tools, TutorToolContext(_context()), knowledge, Storage(), specs=specs
    )
    return {tool.name: tool for tool in tools}


async def call(tool, **arguments):
    result = await tool.coroutine(**arguments)
    return json.loads(result[0] if isinstance(result, tuple) else result)


@pytest.mark.parametrize("version", ablation.VERSIONS)
def test_a_version_never_names_a_tool_it_lacks_and_leaves_the_deployed_tutor_alone(version):
    before = deployed_tutor_config().sha256
    config = ablation.ablation_config(version)
    text = config.system_prompt + ablation.benchmark_search(version) + str(config.tool_specs)
    assert not [name for name in ablation.REMOVED[version] if name in text]
    assert set(deployed_tutor_config().tool_specs.names) - set(config.tool_specs.names) == set(
        ablation.REMOVED[version]
    )
    assert deployed_tutor_config().sha256 == before


@pytest.mark.asyncio
async def test_topics_are_found_by_title_and_description_without_hierarchy_or_results():
    tools = tools_for("topics", knowledge_for("topics"))
    assert "topic_details" not in tools and "show_topic_status" not in tools
    found = await call(tools["find_topics"], class_code=COURSE_CODE, queries=["gradient descent"])
    assert found["matches"] == 1
    assert set(found["topics"][0]) == {"title", "description", "link"}
    # "Phân loại" is only the chapter of the logistic topic, so it finds the chapter alone.
    chapter = await call(tools["find_topics"], class_code=COURSE_CODE, queries=["phan loai"])
    assert [topic["title"] for topic in chapter["topics"]] == ["Phân loại"]
    overview = await call(tools["class_overview"], class_code=COURSE_CODE)
    assert set(overview) == {"exams", "graded_questions"}


@pytest.mark.asyncio
async def test_topic_list_answers_keep_the_grading_but_not_the_topics():
    progress = class_progress()
    latest = progress.attempts[1]
    answers = tuple(
        replace(answer, topics=(TopicScore(GRADIENT_ID, 2, "Review the update rule."),))
        if answer.question.id == GRADIENT_QUESTION_ID
        else replace(answer, overall_score=10)
        if answer.question.id == OLS_QUESTION_ID
        else answer
        for answer in latest.answers
    )
    progress = replace(progress, attempts=(progress.attempts[0], replace(latest, answers=answers)))
    tools = tools_for("topics", knowledge_for("topics", progress))
    every = await call(tools["list_graded_answers"], class_code=COURSE_CODE)
    lost = await call(tools["list_graded_answers"], class_code=COURSE_CODE, only_failed=True)
    assert every["matches"] == 3 and lost["matches"] == 2
    assert OLS_QUESTION_ID not in {row["question_id"] for row in lost["answers"]}
    [row] = await call(
        tools["read_graded_answers"], class_code=COURSE_CODE, question_ids=[GRADIENT_QUESTION_ID]
    )
    assert row["topic_comments"] == ["Review the update rule."]
    assert not {"topic_scores", "material_references"} & set(row)
    assert set(row["rubric"][0]) == {"weight", "criteria"}


@pytest.mark.asyncio
async def test_full_results_carry_passages_and_continue_only_the_truncated_ones():
    long = SLIDES.replace("Least squares", "Least squares " + "x" * PASSAGE_CHAR_LIMIT)
    tools = tools_for("full", knowledge_for("full", texts=(long, VIDEO, NOTEBOOK)))
    assert not {"topic_details", "read_graded_answers", "read_reference"} & set(tools)
    query = {"class_code": COURSE_CODE, "within_topic_id": None, "leaves_only": True}
    first = await call(tools["find_topics"], **query)
    references = {t["title"]: t["references"] for t in first["topics"] if t["references"]}
    assert len(references) == 3
    [slides] = references["Bình phương tối thiểu"]
    assert slides["truncated"] and slides["next_offset"] == PASSAGE_CHAR_LIMIT
    assert references["Gradient descent"][0]["passages"][0]["text"] == "Gradient update"
    rest = await call(tools["find_topics"], **query, passage_offset=slides["next_offset"])
    [(title, [continued])] = [
        (t["title"], t["references"]) for t in rest["topics"] if t["references"]
    ]
    assert title == "Bình phương tối thiểu" and not continued["truncated"]

    answers = await call(tools["list_graded_answers"], class_code=COURSE_CODE)
    assert all(row["question"] for row in answers["answers"])
    assert all(
        reference["passages"]
        for row in answers["answers"]
        for group in row["material_references"]
        for reference in group["references"]
    )


@pytest.mark.asyncio
async def test_full_search_returns_passages_instead_of_excerpts():
    tools = tools_for("full", knowledge_for("full"))
    found = await call(tools["search_materials"], class_code=COURSE_CODE, queries=["gradient"])
    [hit] = found["hits"]
    assert hit["passages"] == [{"at": "1:00", "text": "Gradient update"}]
    assert "excerpt" not in hit and hit["matched_terms"]


@pytest.mark.asyncio
async def test_embedding_search_keeps_the_ranking_pages_it_and_opens_hits():
    calls = []

    async def rank(course, queries):
        calls.append((course, queries))
        places = [(VIDEO_SOURCE_ID, 60), (SLIDES_SOURCE_ID, 4), (NOTEBOOK_SOURCE_ID, 2)]
        return [[str(source), start] for source, start in places]

    knowledge = knowledge_for("embedding", rank=rank)
    tools = tools_for("embedding", knowledge)
    query = {"class_code": COURSE_CODE, "queries": ["how weights change"]}
    found = await call(tools["search_materials"], **query)
    assert [hit["location"] for hit in found["hits"]] == ["1:00–10:00", "page 4", "cell 2"]
    assert all("matched_terms" not in hit for hit in found["hits"])
    page = await call(tools["search_materials"], **query, offset=2)
    assert [hit["location"] for hit in page["hits"]] == ["cell 2"] and len(calls) == 1
    opened = await call(
        tools["read_reference"],
        class_code=COURSE_CODE,
        reference_id=found["hits"][1]["reference_id"],
    )
    assert opened["passages"] == [{"at": "4", "text": "Residuals"}]
