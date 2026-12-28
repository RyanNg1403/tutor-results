"""Source Grounding regression tests using links from the two saved smoke instances."""

import pytest

from .grounding_score import Scorer, citations

# rqa-0085, Tutor, agentic and traditional. No student data needed.
BASE = "/student/classes/eda65b03-ae4d-4992-8bfb-f40d9a506c73"
SLIDE = "7878baa4-15d2-40ed-950d-4bc021f8c0d3"
TOPIC = "afc0cf9a-d765-43cd-9219-04478b8a7a0f"
REF = "224f17fe-8abd-4923-bd6a-0e52368abee4"
GRAPH = "05de2a6e-1873-4a5f-a17f-a0203d51f4a9"
TUTOR = f"{BASE}/sources/{SLIDE}?topic={TOPIC}&ref={REF}"
RAG = f"{BASE}/sources/{SLIDE}?graph={GRAPH}&unit=page&start=20&end=20"
VIDEO = "https://www.youtube.com/watch?v=GA7IpvwIQTQ&t=300s"
RAG_VIDEO = VIDEO + "&end=600"
COURSE = "CS116.KHSK.2026"
# rqa-0003, Tutor and both RAG systems.
QUESTION = "q_f5108124-0abb-4cab-a451-24725de91eae_thong_hieu_926b199a9ba8"
ANSWER = f"/student/exams/CS431.R11?question={QUESTION}"


def instance(*units):
    return {
        "course_code": COURSE,
        "student": "sample",
        "key": {"passages": [{"unit": u} for u in units]},
    }


def pages(start, end):
    return dict(source_id=SLIDE, page_start=start, page_end=end)


def video(start, end):
    return dict(source_id="video", start_seconds=start, end_seconds=end)


@pytest.fixture
def scorer():
    docs = [
        dict(kind="slides", course=COURSE, link=RAG, source_id=SLIDE),
        dict(kind="topics", course=COURSE, link=f"{BASE}/topics/{TOPIC}", topic=TOPIC),
        dict(kind="videos", course=COURSE, link=RAG_VIDEO, source_id="video"),
        dict(
            kind="answers",
            course="CS431.R11",
            link=ANSWER,
            question=QUESTION,
            student="sample",
            attempt="attempt",
            answer="latest",
        ),
    ]
    for n in range(1, 5):
        docs.append(
            dict(
                kind="notebooks",
                course=COURSE,
                cell=f"cell-{n}",
                number=n,
                source_id="lab",
                link=f"{BASE}/sources/lab?graph={GRAPH}&unit=cell&start={n}&end={n}",
            )
        )
    refs = [
        dict(id=REF, topic_id=TOPIC, **pages(20, 20)),
        dict(
            id="cells",
            topic_id=TOPIC,
            source_id="lab",
            document_locator={"start_cell_id": "cell-2", "end_cell_id": "cell-4"},
        ),
        dict(id="whole", topic_id=TOPIC, source_id="lab", document_locator=None),
    ]
    return Scorer(docs, {COURSE: {"references": refs}})


def test_tutor_smoke_citations(scorer):
    row = instance(
        pages(20, 20),
        video(300, 600),
        dict(source_id="other", start_seconds=300, end_seconds=600),
        dict(source_id="third", start_seconds=600, end_seconds=759),
    )
    text = f"""[topic]({BASE}/topics/{TOPIC})
[Slide bài 4: Tiền xử lý dữ liệu, trang 20]({TUTOR})
[Video 4.3: Tạo mới đặc trưng Feature extraction, 5:00–12:53]({VIDEO})
[Học không giám sát và bài toán gom cụm]({BASE}/topics/1aaffb94-6193-43ed-a3a4-3a69cc4be7e7)"""
    result = scorer.reply(row, text)
    assert result["hits"] == {"slides": 1, "videos": 1}
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_rag_and_reference_agree(scorer):
    row = instance(pages(20, 20), video(300, 600))
    a = scorer.reply(row, f"[slide Bài 4]({RAG}) [Video 4.3]({RAG_VIDEO})")
    b = scorer.reply(row, f"[slide]({TUTOR}) [video]({VIDEO})")
    assert a == b and a["f1"] == 1


@pytest.mark.parametrize(
    "url",
    [
        VIDEO,
        "https://youtu.be/GA7IpvwIQTQ?t=5m",
        "https://www.youtube-nocookie.com/embed/GA7IpvwIQTQ?start=300",
        "https://m.youtube.com/shorts/GA7IpvwIQTQ#t=300",
        "www.youtube.com/watch?v=GA7IpvwIQTQ&amp;t=300s",
    ],
)
def test_instant_counts_only_in_containing_range(scorer, url):
    row = instance(video(0, 300), video(300, 600), video(600, 900))
    result = scorer.reply(row, f"[5:00–12:53]({url})")
    assert result["recall"] == pytest.approx(1 / 3)
    assert not scorer.reply(instance(video(0, 300), video(600, 900)), f"[v]({url})")["hits"]


def test_range_coverage_and_repetitions(scorer):
    row = instance(pages(3, 4), pages(7, 8))
    span = RAG.replace("start=20&end=20", "start=4&end=7")
    result = scorer.reply(row, f"[a]({span}) [a]({span}) [b]({RAG})")
    assert result["recall"] == 1
    assert result["precision"] == pytest.approx(2 / 3)
    assert scorer.reply(
        instance(video(0, 300), video(300, 600), video(600, 900)), f"[v]({RAG_VIDEO})"
    )["hits"] == {"videos": 1}


def test_notebook_reference_and_direct_cell(scorer):
    row = instance(
        dict(source_id="lab", document_locator={"start_cell_id": "cell-4", "end_cell_id": "cell-4"})
    )
    for link in (
        f"{BASE}/sources/lab?topic={TOPIC}&ref=cells",
        f"{BASE}/sources/lab?graph={GRAPH}&unit=cell&start=4&end=4",
    ):
        assert scorer.reply(row, f"[cell]({link})")["f1"] == 1


def test_student_and_question_scope(scorer):
    row = {"course_code": "CS431.R11", "student": "sample", "key": {"graded_answers": ["latest"]}}
    for text in (f"[câu 5]( {ANSWER} )", f"[Bài làm và điểm câu hỏi]({ANSWER})"):
        assert scorer.reply(row, text)["f1"] == 1
        for change in (
            {"student": "other"},
            {"course_code": COURSE},
            {"key": {"graded_answers": ["older"]}},
        ):
            assert scorer.reply(row | change, text)["f1"] == 0
    assert scorer.reply(row, "[exam](/student/exams/CS431.R11?exam=attempt)")["f1"] == 0


def test_topic_is_not_a_source(scorer):
    row = instance()
    row["key"]["topics"] = [TOPIC]
    assert scorer.reply(row, f"[topic]({BASE}/topics/{TOPIC}/)")["f1"] == 1
    assert scorer.reply(row, f"[slide]({TUTOR})")["f1"] == 0


def test_wrong_or_unlocated_citations(scorer):
    row = instance(pages(20, 20), video(300, 600))
    bad = [
        TUTOR.replace(TOPIC, "wrong"),
        TUTOR.replace(SLIDE, "lab"),
        TUTOR.replace(REF, "wrong"),
        RAG.replace(GRAPH, "wrong"),
        RAG.replace("page", "cell"),
        RAG.replace("start=20", "start=0"),
        f"{BASE}/sources/lab?ref=whole",
        VIDEO.split("&")[0],
        VIDEO + "&end=300",
        VIDEO + "&t=2",
        VIDEO.replace("300s", "bad"),
        "https://[",
        "/l/S2",
    ]
    assert all(scorer.location(row, url) is None for url in bad)
    assert scorer.reply(row | {"course_code": "other"}, f"[a]({TUTOR}) [b]({VIDEO})")["f1"] == 0


def test_guard_markdown_forms():
    text = f"""[used][src] [src][] [src] <{VIDEO}> {VIDEO}.
![image]({VIDEO}) `[code]({VIDEO})`

[src]: <{TUTOR}> "title"
[unused]: {RAG}

```
[code]({RAG_VIDEO})
```"""
    assert list(citations(text)) == [TUTOR, TUTOR, TUTOR, VIDEO, VIDEO]
    assert not list(citations("No citations"))
