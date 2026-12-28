"""Validate student-selected references against the evidence available for this turn."""

from __future__ import annotations

from uuid import UUID

from application.tutor.course_knowledge import ClassEvidence, CourseKnowledge
from application.tutor.tagged_source import source_unit
from domain.tutor import StudyPlan, TutorInvalid, TutorNotFound

INVALID = "A tagged item is unavailable. Remove it or select it again."


async def resolve_mentions(
    knowledge: CourseKnowledge,
    content: str,
    mentions: tuple[dict[str, object], ...],
    classes: dict[str, UUID],
    plans: tuple[StudyPlan, ...],
) -> tuple[dict[str, object], ...]:
    rows = []
    previous_end = 0
    for item in mentions:
        offset, token = item["offset"], str(item["text"])
        code = str(item["class_code"])
        if (
            not isinstance(offset, int)
            or offset < previous_end
            or not content.startswith(token, offset)
            or code not in classes
        ):
            raise TutorInvalid(INVALID)
        previous_end = offset + len(token)
        target = item["target"]
        location = item.get("location")
        if (
            (location is not None and target != "source")
            or (location is None and ("start" in item or "end" in item))
            or ("attempt_id" in item) != (target == "question")
        ):
            raise TutorInvalid(INVALID)
        row = {"target": target, "class_code": code}
        if target == "plan":
            plan = next(
                (p for p in plans if str(p.id) == item["id"] and p.status != "deleted"), None
            )
            if (
                not plan
                or "graph_id" in item
                or classes[code] not in plan.course_ids
                or not set(plan.course_ids) <= set(classes.values())
            ):
                raise TutorInvalid(INVALID)
            row.update(
                plan_id=str(plan.id),
                title=plan.title,
                status=plan.status,
                rationale=plan.rationale[:800],
                step_count=len(plan.steps),
            )
        else:
            try:
                graph_id = UUID(str(item.get("graph_id")))
                evidence = await knowledge.evidence(code)
                if evidence.graph.graph_id != graph_id:
                    if not any(v.graph_id == graph_id for v in evidence.graph.versions):
                        raise TutorInvalid(INVALID)
                    evidence = await knowledge.evidence(code, graph_id)
                if evidence.graph.graph_id != graph_id:
                    raise TutorInvalid(INVALID)
                row.update(await _resolve(knowledge, evidence, item, len(mentions)))
            except (ValueError, TutorNotFound) as error:
                raise TutorInvalid(INVALID) from error
        rows.append(row)
    return tuple(rows)


async def _resolve(
    knowledge: CourseKnowledge, evidence: ClassEvidence, item: dict[str, object], count: int
) -> dict[str, object]:
    target, identifier = item["target"], str(item["id"])
    if target == "source":
        source = evidence.sources.get(UUID(identifier))
        if not source:
            raise TutorInvalid(INVALID)
        unit = item.get("location")
        start, end = item.get("start"), item.get("end")
        if unit is not None:
            limit = (
                source.duration_seconds
                if unit == "time"
                else source.page_count
                if unit == "page"
                else None
            )
            if (
                unit != source_unit(evidence.graph, source)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < (0 if unit == "time" else 1)
                or end < start
                or (unit == "time" and end == start)
                or (limit is not None and end > limit)
            ):
                raise TutorInvalid(INVALID)
            return await knowledge.source_location(
                evidence, source, str(unit), start, end, inline_limit=min(1200, 3000 // count)
            )
        return await knowledge.source_location(evidence, source)
    if target == "topic":
        topic = evidence.topics.get(UUID(identifier))
        if not topic or topic.parent_id is None:
            raise TutorInvalid(INVALID)
        return {
            "title": topic.title,
            "path": evidence.path(topic.id),
            "topic_id": identifier,
            "content": topic.content[: min(1000, 3000 // count)],
            "link": knowledge.mention_link(evidence, topic_id=topic.id, label=topic.title),
        }
    attempt_id = item.get("attempt_id", identifier)
    attempt = next((a for a in evidence.attempts if str(a.id) == attempt_id and not a.absent), None)
    if not attempt:
        raise TutorInvalid(INVALID)
    if target == "exam":
        return {
            "title": attempt.exam_title,
            "exam_id": str(attempt.exam_id),
            "earned": attempt.earned_points,
            "total": attempt.total_points,
            "link": knowledge.mention_link(
                evidence, attempt_id=attempt.id, label=attempt.exam_title
            ),
        }
    answer = next((a for a in attempt.answers if a.question.id == identifier), None)
    if target != "question" or not answer or attempt.details_hidden:
        raise TutorInvalid(INVALID)
    question = answer.question
    return {
        "title": attempt.exam_title,
        "question_id": identifier,
        "number": question.position + 1,
        "question": question.content[: min(1200, 3000 // count)],
        "earned": answer.earned_points,
        "total": question.points,
        "choices": [
            {
                "label": choice.label,
                "text": choice.content[: min(180, 480 // count)],
                "selected": choice.position in answer.selected_choices,
            }
            for choice in question.choices[:8]
        ],
        "response": None
        if attempt.paper
        else (answer.response_text or "")[: min(1000, 2500 // count)],
        "feedback": (answer.feedback or "")[: min(600, 1500 // count)],
        "rubric": [
            criterion[: min(180, 480 // count)]
            for entry in question.rubric[:4]
            for criterion in entry.criteria[:2]
        ],
        "link": knowledge.mention_link(
            evidence,
            question_id=identifier,
            label=f"{attempt.exam_title} · Q{question.position + 1}",
        )
        if answer.is_latest
        else knowledge.mention_link(evidence, attempt_id=attempt.id, label=attempt.exam_title),
    }
