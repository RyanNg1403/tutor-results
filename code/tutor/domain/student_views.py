"""Những gì sinh viên đọc được về một bài thi do Grading quản lý (công tắc "Cho sinh viên xem chi tiết bài", V174).

Mỗi đề trong lớp có một công tắc, mặc định TẮT. Với lần thi của một đề Grading quản lý:

- Tắt: sinh viên chỉ thấy tổng điểm, từng câu (số thứ tự, điểm đạt/tối đa), topic của câu kèm kết quả topic và
  đạt/chưa đạt, mức Bloom, và phúc khảo. Các trường trong `HIDDEN_WHEN_OFF` bị xoá.
- Bật: thấy hết như bài online; riêng bài giấy (scan) thì các trường trong `PAPER_NEVER_SENT` vẫn bị xoá (không bản
  đọc nào của bài giấy ra khỏi Grading).

Đề không do Grading quản lý (chỉ có trong kg, ví dụ origin external) giữ nguyên. Việc xoá làm ở phía đọc, trước khi
trả API cho sinh viên và trước khi công cụ đọc của tutor dùng, nên chỉ cần sửa danh sách ở đây.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any
from uuid import UUID

from domain.tutor.entities import GradedAnswer, StudentClassProgress

# ĐÂY là danh sách duy nhất các trường bị xoá khi công tắc tắt. Mỗi mục là đường dẫn trong một câu trả lời
# (GradedAnswer); đường dẫn đi qua tuple thì áp cho từng phần tử. Muốn cho sinh viên thấy thêm/bớt thì sửa ở đây.
HIDDEN_WHEN_OFF: tuple[str, ...] = (
    "question.content",  # nội dung câu hỏi
    "question.choices",  # các lựa chọn kèm đáp án đúng
    "question.explanation",  # lời giải / đáp án mẫu
    "question.rubric.criteria",  # chữ của barem (topic và trọng số vẫn giữ)
    "selected_choices",  # lựa chọn sinh viên đã chọn
    "response_text",  # bài làm đã gõ
    "feedback",  # nhận xét chung của câu
    "criteria",  # kết quả từng tiêu chí (chữ tiêu chí, nhận xét, trích bài làm)
    "topics.feedback",  # nhận xét theo topic (điểm topic vẫn giữ)
)

# Bài giấy, kể cả khi công tắc bật: chữ viết (bản đọc) không bao giờ gửi cho sinh viên.
PAPER_NEVER_SENT: tuple[str, ...] = (
    "response_text",
    "criteria.evidence",
)


@dataclass(frozen=True, slots=True)
class AttemptView:
    """Công tắc của đề mà lần thi thuộc về, và lần thi có phải bài giấy không."""

    show_details: bool
    paper: bool


def _empty(value: Any, name: str, current: Any) -> Any:
    """Giá trị rỗng của một trường: () cho tuple, "" cho chữ bắt buộc (như `Question.content`), còn lại None."""

    if isinstance(current, tuple):
        return ()
    declared = next(item.type for item in fields(value) if item.name == name)
    return "" if declared in (str, "str") else None


def _blank(value: Any, path: list[str]) -> Any:
    if isinstance(value, tuple):
        return tuple(_blank(item, path) for item in value)
    head, rest = path[0], path[1:]
    current = getattr(value, head)
    return replace(value, **{head: _blank(current, rest) if rest else _empty(value, head, current)})


def blank_answer(answer: GradedAnswer, paths: tuple[str, ...]) -> GradedAnswer:
    for path in paths:
        answer = _blank(answer, path.split("."))
    return answer


def apply_student_views(progress: StudentClassProgress, views: Mapping[UUID, AttemptView]) -> StudentClassProgress:
    """Áp công tắc cho từng lần thi có trong `views` (lần thi của đề Grading quản lý); lần thi khác giữ nguyên."""

    if not views:
        return progress
    attempts = []
    for attempt in progress.attempts:
        view = views.get(attempt.id)
        if view is None:
            attempts.append(attempt)
            continue
        paths = HIDDEN_WHEN_OFF if not view.show_details else ()
        if view.paper:
            paths = paths + PAPER_NEVER_SENT
        attempts.append(
            replace(
                attempt,
                paper=view.paper,
                details_hidden=not view.show_details,
                answers=tuple(blank_answer(answer, paths) for answer in attempt.answers),
            )
        )
    return replace(progress, attempts=tuple(attempts))


__all__ = ["HIDDEN_WHEN_OFF", "PAPER_NEVER_SENT", "AttemptView", "apply_student_views", "blank_answer"]
