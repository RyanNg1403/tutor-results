"""Offline access and course file verification, in the isolated sbx copy only."""

import asyncio
import json
from uuid import UUID

import psycopg
from infrastructure.storage.minio.object_metadata import reveal_object_key, reveal_version_id
from tests.tutor.quality.env import ADMIN_DSN
from tests.tutor.quality.evalcopy import student_actor
from tests.tutor.quality.reader import CopyReader
from tests.tutor.rqa.grounding_data import ROOT, rows


def actors():
    if (
        not (ROOT.parent / "tutor-eval/dumps/pilot.dump").exists()
        or str(ROOT) != "/home/agent/workspace/var/rqa"
    ):
        raise RuntimeError("Use only inside sg-comparison")
    directory = json.loads((ROOT / "raw/pseudonyms.json").read_text())
    result = {}
    with psycopg.connect(ADMIN_DSN) as db:
        for student, code in sorted(
            {(r["student"], r["course_code"]) for r in rows("dataset.jsonl")}
        ):
            entry = directory[student]
            if entry["course_code"] != code:
                raise ValueError("Class mismatch")
            users = db.execute(
                "SELECT DISTINCT auth.student_user_id(institution_id,%s) FROM app.courses WHERE course_code=%s",
                (entry["student_number"], code),
            ).fetchall()
            ids = {u for (u,) in users if u}
            if len(ids) != 1:
                raise ValueError("Missing or ambiguous enrollment")
            result[student, code] = student_actor(ids.pop())
    return result


async def prepare():
    classes = json.loads((ROOT / "classes.json").read_text())
    texts = {r["source_id"]: r["text"] for r in rows("raw/source_texts.jsonl")}
    students = {r["student"]: r["graded_answers"] for r in rows("students.jsonl")}
    originals = []
    done = set()
    n = 0
    marker = ROOT / "verified-copy"
    marker.unlink(missing_ok=True)
    roster = actors()
    async with CopyReader(fetch_objects=False) as copy:
        for (student, code), actor in roster.items():
            enrolled = {
                c.course_code: c.course_id for c in await copy.classes.get_student_classes(actor)
            }
            cid = enrolled[code]
            evidence = await copy.knowledge(actor, {code: cid}).evidence(code)
            if str(evidence.graph.graph_id) != classes[code]["graph_id"]:
                raise ValueError("Graph version mismatch")
            actual = {
                (str(a.id), str(r.question.id)): r.overall_score
                for a in evidence.attempts
                for r in a.answers
                if r.is_latest
            }
            expected = {
                (a["attempt_id"], a["question_id"]): float(a["score"]) for a in students[student]
            }
            if actual != expected:
                raise ValueError(f"Graded evidence mismatch: {len(actual)} vs {len(expected)}")
            if code in done:
                continue
            done.add(code)
            for sid, src in classes[code]["sources"].items():
                args = (actor, cid, UUID(sid))
                files = []
                if sid in texts and src["kind"] != "document":
                    files.append(
                        (
                            await copy.progress.get_student_class_source_text_locator(*args),
                            texts[sid].encode(),
                        )
                    )
                if src["kind"] == "slides":
                    files.append(
                        (
                            await copy.progress.get_student_class_source_slide_pdf_locator(*args),
                            (ROOT / f"raw/slides/{sid}.pdf").read_bytes(),
                        )
                    )
                    loc = await copy.progress.get_student_class_source_file_locator(*args)
                    key, version = (
                        reveal_object_key(loc.object_key_ref),
                        reveal_version_id(loc.version_ref),
                    )
                    originals.append((key, version))
                if src["kind"] == "document":
                    files.append(
                        (
                            await copy.progress.get_student_class_source_file_locator(*args),
                            (ROOT / f"raw/labs/{sid}.ipynb").read_bytes(),
                        )
                    )
                for loc, data in files:
                    path = copy.objects._path(
                        reveal_object_key(loc.object_key_ref), reveal_version_id(loc.version_ref)
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    n += 1
    (ROOT / "originals.json").write_text(json.dumps(originals))
    if any(not copy.objects._path(k, v).is_file() for k, v in originals):
        raise RuntimeError("Missing slide originals")
    marker.write_text("verified")
    print("Students", len(roster), "classes", len(done), "file bindings", n)


if __name__ == "__main__":
    asyncio.run(prepare())
