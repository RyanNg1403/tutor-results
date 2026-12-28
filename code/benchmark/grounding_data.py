"""Build pseudonymous retrieval inputs. No reference answers or student directory leave here."""

import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf
from examgen.graph.slicing import notebook_cell_ids, slice_marked_text

# SG_ROOT selects another dataset folder, such as var/rqa-v2; the default is the original 300.
ROOT = Path(os.environ.get("SG_ROOT") or Path(__file__).resolve().parents[4] / "var/rqa")


def rows(name):
    with (ROOT / name).open() as stream:
        for line in stream:
            yield json.loads(line)


def materials(out, course, graph, texts):
    for src in graph["sources"]:
        sid = src["id"]
        base = {"source_id": sid, "title": src["title"], "course": course}
        address = f"/student/classes/{graph['class_id']}/sources/{sid}?graph={graph['graph_id']}"
        raw = texts.get(sid, "")
        if src["kind"] == "slides":
            pages = {
                s.key: s.text
                for s in slice_marked_text(raw, page_start=1, page_end=src["page_count"])
            }
            with pymupdf.open(ROOT / f"raw/slides/{sid}.pdf") as pdf:
                if len(pdf) != src["page_count"]:
                    raise ValueError(sid)
                for i, page in enumerate(pdf, 1):
                    scale = 1120 / max(page.rect.width, page.rect.height)
                    file = f"{sid}-{i}.jpg"
                    # Classes of one subject share slide sources; write each page image once.
                    if file not in out.NameToInfo:
                        out.writestr(
                            file,
                            page.get_pixmap(
                                matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB
                            ).tobytes("jpeg", jpg_quality=93),
                        )
                    yield dict(
                        base,
                        kind="slides",
                        text=pages.get(i, ""),
                        page=i,
                        image=file,
                        link=f"{address}&unit=page&start={i}&end={i}",
                    )
        elif src["kind"] == "document":
            cells = json.loads((ROOT / f"raw/labs/{sid}.ipynb").read_text())["cells"]
            for i, (cell, cid) in enumerate(zip(cells, notebook_cell_ids(cells), strict=True), 1):
                yield dict(
                    base,
                    kind="notebooks",
                    text=re.sub(
                        r"data:image/[^;]+;base64,[^)]*", "", "".join(cell.get("source", []))
                    ),
                    cell=cid,
                    number=i,
                    link=f"{address}&unit=cell&start={i}&end={i}",
                )
        elif src["kind"] == "video":
            stamps = list(re.finditer(r"(?m)^\[(\d\d):(\d\d):(\d\d)\] *$", raw))
            if not stamps:
                raise ValueError(sid)
            times = [
                sum(x * int(y) for x, y in zip((3600, 60, 1), m.groups(), strict=True))
                for m in stamps
            ]
            for i, m in enumerate(stamps):
                start = times[i]
                end = (
                    times[i + 1] if i + 1 < len(times) else max(start + 1, src["duration_seconds"])
                )
                text = raw[m.end() : stamps[i + 1].start() if i + 1 < len(times) else None].strip()
                if not text:
                    continue
                url = f"https://www.youtube.com/watch?v={src['youtube_video_id']}&t={start}s&end={end}"
                yield dict(base, kind="videos", text=text, start=start, end=end, link=url)


def criterion_results():
    """Per-criterion grading of each latest answer, as the Tutor's graded-answer reads show it."""
    result = {}
    for row in rows("raw/students.jsonl"):
        for attempt in row["progress"]["attempts"]:
            for answer in attempt["answers"]:
                if answer.get("is_latest") and answer.get("criteria"):
                    result[attempt["id"], answer["question"]["id"]] = [
                        " | ".join(
                            f"{label}: {value}"
                            for label, value in (
                                ("Tiêu chí", c["criterion"]),
                                ("Mức", c["level"]),
                                ("Điểm", f"{c['points']}/{c['max_points']}"),
                                ("Nhận xét", c["comment"]),
                                ("Bằng chứng", c["evidence"]),
                            )
                            if value not in (None, "")
                        )
                        for c in answer["criteria"]
                    ]
    return result


def documents(out):
    graphs = {}
    for row in rows("raw/students.jsonl"):
        g = row["progress"]["graph"]
        graphs[g["class_code"]] = g
    texts = {r["source_id"]: r["text"] for r in rows("raw/source_texts.jsonl")}
    for course, info in json.loads((ROOT / "classes.json").read_text()).items():
        graph = graphs[course]
        if graph["graph_id"] != info["graph_id"]:
            raise ValueError(course)
        yield from materials(out, course, graph, texts)
        for tid, t in info["topics"].items():
            yield dict(
                kind="topics",
                topic=tid,
                title=t["title"],
                text=t["content"] or "",
                course=course,
                link=f"/student/classes/{graph['class_id']}/topics/{tid}",
            )
    criteria = criterion_results()
    for row in rows("students.jsonl"):
        course = row["course_code"]
        for a in row["graded_answers"]:
            choices = [f"{c['label']}. {c['content']}" for c in a["choices"]]
            answer = a["response_text"] or ", ".join(choices[j] for j in a["selected"])
            text = "\n".join(
                [
                    a["content"],
                    *choices,
                    f"Bài làm: {answer}",
                    f"Điểm: {a['score']}/10",
                    a["feedback"] or "",
                    *criteria.get((a["attempt_id"], a["question_id"]), ()),
                ]
            )
            url = f"/student/exams/{quote(course, safe='')}?" + urlencode(
                {"question": a["question_id"]}
            )
            yield dict(
                kind="answers",
                course=course,
                student=row["student"],
                title=f"{a['exam_title']}, câu {a['position'] + 1}",
                text=text,
                answer=a["id"],
                attempt=a["attempt_id"],
                question=a["question_id"],
                link=url,
            )


if __name__ == "__main__":
    with ZipFile(ROOT / "corpus.zip", "w", ZIP_DEFLATED) as out:
        docs = list(documents(out))
        print(Counter(d["kind"] for d in docs), max(len(d["text"]) for d in docs))
        out.writestr("docs.json", json.dumps(docs, ensure_ascii=False))
        out.writestr(
            "queries.json",
            json.dumps(
                [
                    {k: r[k] for k in ("id", "student", "course_code", "question")}
                    for r in rows("dataset.jsonl")
                ],
                ensure_ascii=False,
            ),
        )
