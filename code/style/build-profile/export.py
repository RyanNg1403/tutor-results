"""Export one subject's lecture material from the pilot for the lecturer-style extraction.

Reads the pilot read-only: the database over ssh and psql, objects over ssh and the MinIO client
(the same fetch as the Tutor evaluation). Writes under var/style/<subject>/input/, never committed:

    videos.json                     every video: id, title, duration, the transcript's block starts
    transcripts/<video_id>.txt      the transcript, a [hh:mm:ss] stamp every 5 minutes
    slides/<slide_id>/p<NNN>.txt    the extracted text of one cited slide page
    slides/<slide_id>/p<NNN>.png    the same page as an image
    pairing.json                    per video, its graph ranges and the slide pages those topics cite

The pairing comes from the subject's own graph (the one with no class): a video range is paired with
every slide page cited by a topic that also cites an overlapping range of that video.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import fitz

from tests.tutor.quality.env import PILOT_HOST, PILOT_POSTGRES, REPOSITORY
from tests.tutor.quality.objects import _fetch

STYLE_ROOT = REPOSITORY / "var" / "style"
STAMP = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]$", re.MULTILINE)
PAGE = re.compile(r"^\[page (\d+)\]$", re.MULTILINE)
SLIDE_ZOOM = 1.5


def query(sql: str) -> object:
    """Run one read-only statement on the pilot that returns a single JSON value."""
    inner = 'psql -qAt -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
    remote = f"docker exec -i {PILOT_POSTGRES} sh -c {shlex.quote(inner)}"
    script = f"BEGIN READ ONLY;\n{sql};\nROLLBACK;\n"
    done = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", PILOT_HOST, remote],
        input=script.encode(),
        capture_output=True,
        timeout=120,
    )
    if done.returncode != 0:
        raise RuntimeError(done.stderr.decode(errors="replace")[-500:])
    return json.loads(done.stdout.decode())


def subject_rows(subject: str) -> dict:
    code = subject.replace("'", "''")
    return query(f"""
WITH subj AS (SELECT id FROM app.subjects WHERE subject_code = '{code}'),
graph AS (
  SELECT g.id FROM kg.graphs g JOIN subj ON subj.id = g.subject_id
  WHERE g.is_current AND g.course_id IS NULL
)
SELECT json_build_object(
  'graphs', (SELECT json_agg(id) FROM graph),
  'sources', (
    SELECT json_agg(json_build_object(
      'id', s.id, 'kind', s.source_kind, 'title', s.title, 'duration', s.duration_seconds,
      'pages', s.page_count, 'key', s.object_key, 'version', s.object_version_id,
      'text_key', s.text_object_key, 'text_version', s.text_object_version_id))
    FROM kg.sources s JOIN subj ON subj.id = s.subject_id
    WHERE s.source_kind IN ('video', 'slides')),
  'references', (
    SELECT json_agg(json_build_object(
      'topic', r.topic_id, 'source', r.source_id, 'page_start', r.page_start,
      'page_end', r.page_end, 'start', r.start_seconds, 'end', r.end_seconds))
    FROM kg.topic_references r JOIN graph ON graph.id = r.graph_id),
  'topics', (
    SELECT json_object_agg(t.id, t.title) FROM kg.topics t JOIN graph ON graph.id = t.graph_id)
)""")


def block_starts(transcript: str) -> list[int]:
    return [int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in STAMP.findall(transcript)]


def split_pages(text: str) -> dict[int, str]:
    marks = list(PAGE.finditer(text))
    return {
        int(mark.group(1)): text[
            mark.end() : marks[i + 1].start() if i + 1 < len(marks) else None
        ].strip()
        for i, mark in enumerate(marks)
    }


def pairing(rows: dict) -> dict[str, list[dict]]:
    """Per video, its cited ranges with the slide pages the same topics cite."""
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for ref in rows["references"] or []:
        by_topic[ref["topic"]].append(ref)
    kinds = {s["id"]: s["kind"] for s in rows["sources"]}
    out: dict[str, list[dict]] = defaultdict(list)
    for topic, refs in by_topic.items():
        pages = sorted(
            {
                (ref["source"], page)
                for ref in refs
                if kinds.get(ref["source"]) == "slides" and ref["page_start"]
                for page in range(ref["page_start"], (ref["page_end"] or ref["page_start"]) + 1)
            }
        )
        for ref in refs:
            if kinds.get(ref["source"]) != "video" or ref["start"] is None:
                continue
            out[ref["source"]].append(
                {
                    "start": ref["start"],
                    "end": ref["end"],
                    "topic": rows["topics"].get(topic, ""),
                    "slide_pages": [{"slide_id": s, "page": p} for s, p in pages],
                }
            )
    for ranges in out.values():
        ranges.sort(key=lambda r: (r["start"], r["end"] or 0))
    return dict(out)


def export(subject: str, root: Path) -> dict:
    rows = subject_rows(subject)
    if len(rows["graphs"] or []) != 1:
        raise RuntimeError(f"{subject}: expected one current subject graph, found {rows['graphs']}")
    out = root / subject / "input"
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    videos = sorted((s for s in rows["sources"] if s["kind"] == "video"), key=lambda s: s["title"])
    index = []
    for video in videos:
        path = out / "transcripts" / f"{video['id']}.txt"
        if not path.exists():
            path.write_bytes(_fetch(video["text_key"], video["text_version"]))
        text = path.read_text()
        index.append(
            {
                "video_id": video["id"],
                "title": video["title"],
                "duration_seconds": video["duration"],
                "block_starts": block_starts(text),
            }
        )
    paired = pairing(rows)
    wanted: dict[str, set[int]] = defaultdict(set)
    for ranges in paired.values():
        for item in ranges:
            for page in item["slide_pages"]:
                wanted[page["slide_id"]].add(page["page"])
    slides = {s["id"]: s for s in rows["sources"] if s["kind"] == "slides"}
    rendered = 0
    for slide_id, pages in wanted.items():
        folder = out / "slides" / slide_id
        folder.mkdir(parents=True, exist_ok=True)
        if all((folder / f"p{p:03d}.png").exists() for p in pages):
            continue
        slide = slides[slide_id]
        texts = split_pages(_fetch(slide["text_key"], slide["text_version"]).decode())
        pdf = folder / "deck.pdf"
        pdf.write_bytes(_fetch(slide["key"], slide["version"]))
        with fitz.open(pdf) as deck:
            for page in sorted(pages):
                if page > deck.page_count:
                    continue
                (folder / f"p{page:03d}.txt").write_text(texts.get(page, ""))
                deck[page - 1].get_pixmap(matrix=fitz.Matrix(SLIDE_ZOOM, SLIDE_ZOOM)).save(
                    folder / f"p{page:03d}.png"
                )
                rendered += 1
        pdf.unlink()
    (out / "videos.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    (out / "pairing.json").write_text(json.dumps(paired, ensure_ascii=False, indent=1))
    return {
        "subject": subject,
        "videos": len(index),
        "hours": round(sum(v["duration_seconds"] or 0 for v in index) / 3600, 2),
        "videos_paired": sum(1 for v in index if v["video_id"] in paired),
        "slide_pages": sum(len(p) for p in wanted.values()),
        "pages_rendered_now": rendered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subjects", nargs="+")
    parser.add_argument("--root", type=Path, default=STYLE_ROOT)
    args = parser.parse_args()
    for subject in args.subjects:
        print(
            json.dumps(export(subject, args.root), ensure_ascii=False), file=sys.stdout, flush=True
        )


if __name__ == "__main__":
    main()
