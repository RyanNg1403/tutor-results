"""The saved Tutor record must distinguish evidence returned by tools from final citations."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from domain.tutor import RuntimeFinal
from tests.tutor.rqa import grounding_run as runner


@pytest.mark.asyncio
async def test_saved_tutor_trace_preserves_parallel_calls_results_and_links(monkeypatch):
    course = SimpleNamespace(course_code="sample", course_id=uuid4())
    copy = SimpleNamespace(
        classes=SimpleNamespace(get_student_classes=AsyncMock(return_value=[course])),
        progress=None,
        objects=None,
        passages=None,
    )
    storage = SimpleNamespace(
        create_conversation=AsyncMock(return_value=SimpleNamespace(classes=[course]))
    )
    steps = [
        {
            "type": "model",
            "tool_calls": [
                {"name": "read_reference", "id": "a", "args": {"reference_id": "ref"}},
                {"name": "find_topics", "id": "b", "args": {"names": ["Dropout"]}},
            ],
        },
        {"type": "tool", "call_id": "b", "content": "Dropout"},
        {
            "type": "tool",
            "call_id": "a",
            "content": [
                {"type": "text", "text": "[slide](/l/S1)"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
            ],
        },
    ]
    handles = {"/l/S1": "/student/classes/example/sources/slide?ref=ref"}

    async def stream(self, ctx, history, knowledge, trace=None):
        trace.steps = steps
        yield RuntimeFinal("No citations.")

    monkeypatch.setattr(runner.runtime.LangChainTutorRuntime, "respond_stream", stream)
    monkeypatch.setattr(runner.Meter, "usage", lambda self, policy: {})
    monkeypatch.setattr(
        runner,
        "CourseKnowledge",
        lambda **kwargs: SimpleNamespace(
            link_handles=handles, guard_links=AsyncMock(side_effect=lambda text: text)
        ),
    )
    record = await runner._turn(
        copy,
        storage,
        object(),
        {"course_code": "sample", "id": "sample", "question": "Why?"},
        "tutor",
        SimpleNamespace(max_tool_rounds=8),
        None,
        SimpleNamespace(trace=[]),
    )
    saved = json.loads(json.dumps(record))
    assert saved["steps"] == steps
    assert saved["link_handles"] == handles
    assert saved["reply"] == "No citations."


@pytest.mark.asyncio
async def test_resume_skips_success_and_keeps_failed_attempt(tmp_path):
    search = runner.Retrieval({}, [], None, None)
    row = {"id": "sample"}
    scorer = SimpleNamespace(reply=lambda row, reply: {"precision": 1})
    execute = AsyncMock(side_effect=[TimeoutError("sensitive"), {"reply": "ok"}])
    for _ in range(3):
        await runner.checkpoint(tmp_path, row, "tutor", search, scorer, None, execute)
    assert execute.await_count == 2
    (error,) = (tmp_path / "errors").glob("*.json")
    assert json.loads(error.read_text())["error"] == "TimeoutError"
    assert "sensitive" not in error.read_text()
    assert json.loads((tmp_path / "sample-tutor.json").read_text())["metrics"] == {"precision": 1}


@pytest.mark.asyncio
async def test_top_twenty_in_combined_and_individual_tools():
    docs = [dict(kind="slides", course="class", title="Page", link=f"/page/{i}") for i in range(20)]
    search = runner.Retrieval(
        {"course_code": "class", "student": "sample"},
        docs,
        None,
        AsyncMock(return_value=list(range(20))),
    )
    assert len(await search.search("topic")) == 20
    assert len(await search.tool("slides").ainvoke({"query": "topic"})) == 20
    assert "up to twenty results" in runner.AGENT


@pytest.mark.asyncio
async def test_shared_reply_rules_are_benchmark_only(monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    from langchain_core.messages import AIMessage

    ctx = SimpleNamespace(content="Why?", model="gpt-6-luna", budget_tokens=None)
    policy = SimpleNamespace(priced_model=lambda _: None, default_model=None, max_tool_rounds=6)
    search = runner.Retrieval({}, [], None, None)
    monkeypatch.setattr(search, "search", AsyncMock(return_value="Evidence"))
    monkeypatch.setattr(runner.runtime, "_class_context", AsyncMock(return_value="Class"))
    monkeypatch.setattr(runner.runtime, "_plan_digest_note", AsyncMock(return_value=None))
    response = AIMessage(content="Answer")
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=response))
    factory = Mock(
        return_value=SimpleNamespace(ainvoke=AsyncMock(return_value={"messages": [response]}))
    )
    monkeypatch.setattr(runner, "create_agent", factory)
    original = runner.runtime._system_message
    cached = original(ctx.model, 6)
    with runner.benchmark_tutor_prompt():
        for system in ("traditional", "agentic"):
            await runner.rag(system, ctx, None, None, model, policy, search)
        traditional_prompt = model.ainvoke.call_args.args[0][0]
        agentic_prompt = factory.call_args.kwargs["system_prompt"]
        # Both RAG prompts carry the Tutor's explicit cache breakpoint on one text block.
        for prompt in (traditional_prompt, agentic_prompt):
            assert len(prompt.content) == 1
            assert prompt.content[0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
        traditional = runner.system_text(traditional_prompt.content)
        agentic = runner.system_text(agentic_prompt.content)
        tutor = runner.runtime._system_message(ctx.model, 6)
        plain = runner.runtime._system_message("gpt-5", 6)
        suffix = "\n\n" + runner.REPLY_RULES
        assert traditional == runner.PROMPT + suffix
        assert agentic == runner.PROMPT + "\n" + runner.AGENT + suffix
        extra = (
            "After reading the linked passages, search for other relevant locations "
            "in other lectures, labs or videos with `search_materials`, using several phrasings, "
            "including English/Vietnamese."
        )
        assert "If the linked passages do not cover the question" in cached.content[0]["text"]
        assert extra not in Path(runner.runtime.__file__).read_text()
        assert extra not in agentic + traditional
        appended = suffix + "\n\n" + extra
        assert tutor.content == [*cached.content, {"type": "text", "text": appended}]
        assert plain.content == original("gpt-5", 6).content + appended
    assert runner.runtime._system_message(ctx.model, 6) == cached
    assert runner.runtime._system_message is original
    assert runner.REPLY_RULES not in runner.runtime.system_prompt(6)
    assert runner.REPLY_RULES.splitlines()[0] not in Path(runner.runtime.__file__).read_text()


@pytest.mark.asyncio
async def test_rate_limit_backoff_preserves_work(monkeypatch):
    class Throttled(Exception):
        status_code = 429

    sleep = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "sleep", sleep)
    run = AsyncMock(side_effect=[Throttled(), Throttled(), "saved"])
    assert await runner.retry_limited(run) == "saved"
    assert [c.args[0] for c in sleep.await_args_list] == [2, 4]


def test_five_independent_checkpoints(tmp_path):
    outputs = {stack: tmp_path / stack for stack, _ in runner.SETUPS}
    rows = [{"id": "first"}, {"id": "second"}]
    outputs["qwen"].mkdir()
    (outputs["qwen"] / "first-agentic.json").touch()
    pending = runner.pending_jobs(rows, outputs)
    assert len(pending) == 5
    assert sum(map(len, pending.values())) == 9
    assert pending["qwen", "agentic"] == rows[1:]
    assert pending["nemotron", "agentic"] == rows


def test_rag_prompt_has_no_breakpoint_without_explicit_caching():
    assert runner.cached_system("gpt-5", "Prompt").content == "Prompt"
    assert runner.system_text("Prompt") == "Prompt"


def test_reuse_turns_copies_only_missing_earlier_turns(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "a-tutor.json").write_text('{"reply": "old"}')
    (source / "b-tutor.json").write_text('{"reply": "old"}')
    (output / "b-tutor.json").write_text('{"reply": "kept"}')
    runner.reuse_turns(source, output, [{"id": "a"}, {"id": "b"}, {"id": "c"}], "tutor")
    assert (output / "a-tutor.json").read_text() == '{"reply": "old"}'
    assert (output / "b-tutor.json").read_text() == '{"reply": "kept"}'
    assert not (output / "c-tutor.json").exists()
