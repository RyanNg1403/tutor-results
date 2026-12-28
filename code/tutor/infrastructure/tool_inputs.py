"""Agent-facing input schemas with bounded, human-readable parameters."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

ClassCode = Annotated[str, Field(min_length=1, max_length=64)]

BloomLevelName = Literal["Nhận biết", "Thông hiểu", "Vận dụng", "Vận dụng cao"]


class StudyPlanStepInput(BaseModel):
    """One concrete next action, linked to the topic it works on when there is one."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=3, max_length=2_000)
    class_code: str | None = Field(default=None, max_length=64)
    topic_id: str | None = Field(default=None, max_length=64)
    bloom_level: BloomLevelName | None = None

    @model_validator(mode="after")
    def validate_link(self) -> "StudyPlanStepInput":
        if self.topic_id is not None and self.class_code is None:
            raise ValueError("A step linked to a topic needs its class_code")
        if self.bloom_level is not None and self.topic_id is None:
            raise ValueError("A step's bloom_level needs its topic_id")
        return self


class ClassOverviewInput(BaseModel):
    """One class at a glance."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode


class FindTopicsInput(BaseModel):
    """Search or filter the class's topics."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    queries: (
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]]
        | None
    ) = Field(default=None, min_length=1, max_length=3)
    colour: Literal["green", "red", "grey"] | None = None
    bloom_level: BloomLevelName | None = None
    within_topic_id: str | None = Field(default=None, max_length=64)
    leaves_only: bool = False
    limit: int = Field(default=15, ge=1, le=30)


class TopicDetailsInput(BaseModel):
    """Read selected sections of course topics."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    topic_ids: list[str] = Field(min_length=1, max_length=5)
    include: (
        list[
            Literal[
                "content", "references", "levels", "children", "graded_questions", "lecturer_style"
            ]
        ]
        | None
    ) = Field(default=None, min_length=1)


class ReadLecturerStyleInput(BaseModel):
    """Read the class lecturer's teaching habits, one page at a time."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    topic_id: str | None = Field(default=None, max_length=64)
    aspect: (
        Literal[
            "communication",
            "terminology",
            "way_of_explaining",
            "examples_and_analogies",
            "emphasis",
        ]
        | None
    ) = None
    limit: int = Field(default=5, ge=1, le=30)
    offset: int = Field(default=0, ge=0)


class ListGradedAnswersInput(BaseModel):
    """List the student's latest graded answers."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    exam_id: str | None = Field(default=None, max_length=64)
    topic_id: str | None = Field(default=None, max_length=64)
    only_failed: bool = False
    limit: int = Field(default=5, ge=1, le=30)
    offset: int = Field(default=0, ge=0)


class ListStudyPlansInput(BaseModel):
    """List saved study plans, newest first, one page at a time."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=5, ge=1, le=20)
    offset: int = Field(default=0, ge=0)


class ReadGradedAnswersInput(BaseModel):
    """Read graded answers in full."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    question_ids: list[str] = Field(min_length=1, max_length=5)


class ReadTaggedSourceInput(BaseModel):
    """Browse, search or read part of a file selected in the current message."""

    model_config = ConfigDict(extra="forbid")

    link: str = Field(min_length=1, max_length=32)
    query: str = Field(default="", max_length=100)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=1)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=4, ge=1, le=25)
    search_offset: int = Field(default=0, ge=0)
    include_images: bool = False
    see_as_image: bool = False


class SearchMaterialsInput(BaseModel):
    """Search the selected class's materials with alternative phrasings."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    queries: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    ] = Field(min_length=1, max_length=3)
    offset: int = Field(default=0, ge=0)


class ReadReferenceInput(BaseModel):
    """Read the passage a reference cites."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    reference_id: str = Field(min_length=1, max_length=64)
    offset: int = Field(default=0, ge=0)
    include_images: bool = False
    see_as_image: bool = False


class ReadAttachmentInput(BaseModel):
    """Read a file the student attached: a PDF's pages, or an image."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=36)
    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)
    offset: int = Field(default=0, ge=0)


class CreateStudyPlanInput(BaseModel):
    """Persist a structured plan linked to its conversation and classes."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=512)
    rationale: str = Field(min_length=3, max_length=4_000)
    class_codes: list[str] | None = Field(default=None, min_length=1, max_length=20)
    steps: list[StudyPlanStepInput] = Field(min_length=1, max_length=12)

    @field_validator("class_codes")
    @classmethod
    def distinct_class_codes(cls, class_codes: list[str] | None) -> list[str] | None:
        if class_codes is not None and len(set(class_codes)) != len(class_codes):
            raise ValueError("class_codes must not contain duplicates")
        return class_codes


class StudyPlanStepStatusInput(BaseModel):
    """Set the progress of one existing step."""

    model_config = ConfigDict(extra="forbid")

    ordinal: int = Field(ge=1)
    status: Literal["pending", "done", "skipped"]


class UpdateStudyPlanInput(BaseModel):
    """Edit an existing plan in place instead of creating a replacement."""

    model_config = ConfigDict(extra="forbid")

    plan_id: UUID
    title: str | None = Field(default=None, min_length=3, max_length=512)
    rationale: str | None = Field(default=None, min_length=3, max_length=4_000)
    status: Literal["proposed", "active", "completed"] | None = None
    steps: list[StudyPlanStepInput] | None = Field(default=None, min_length=1, max_length=12)
    step_statuses: list[StudyPlanStepStatusInput] = Field(
        default_factory=list, max_length=12, validate_default=True
    )

    # On the last field rather than the model: the agent only relays errors that name a field.
    @field_validator("step_statuses")
    @classmethod
    def require_change(
        cls, step_statuses: list[StudyPlanStepStatusInput], info: ValidationInfo
    ) -> list[StudyPlanStepStatusInput]:
        earlier = ("title", "rationale", "status", "steps")
        # A field missing from info.data failed its own validation, which is reported already.
        if not step_statuses and all(
            name in info.data and info.data[name] is None for name in earlier
        ):
            raise ValueError(
                "Provide at least one change: title, rationale, status, steps, or step_statuses"
            )
        return step_statuses


class ProposePlanDeletionInput(BaseModel):
    """Plans the student asked to remove, for them to confirm."""

    model_config = ConfigDict(extra="forbid")

    plan_ids: list[UUID] = Field(min_length=1, max_length=50)


VisualText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

OPTION_LETTERS = ("A", "B", "C", "D")


class PracticeQuestionInput(BaseModel):
    """One multiple-choice practice question; the answer stays hidden until the student picks."""

    model_config = ConfigDict(extra="forbid")

    question: VisualText = Field(max_length=600)
    options: list[Annotated[VisualText, Field(max_length=200)]] = Field(min_length=2, max_length=4)
    answer: Literal["A", "B", "C", "D"]
    explanation: VisualText = Field(max_length=600)
    class_code: str | None = Field(default=None, max_length=64)
    topic_id: str | None = Field(default=None, max_length=64)

    # Checks sit on fields, not the model: the agent only relays errors that name a field.
    @field_validator("options")
    @classmethod
    def distinct_options(cls, options: list[str]) -> list[str]:
        if len({option.casefold() for option in options}) != len(options):
            raise ValueError("Options must be distinct")
        return options

    @field_validator("answer")
    @classmethod
    def answer_has_option(cls, answer: str, info: ValidationInfo) -> str:
        options = info.data.get("options")
        if options is not None and OPTION_LETTERS.index(answer) >= len(options):
            raise ValueError(f"answer {answer} has no option; there are {len(options)}")
        return answer

    @field_validator("topic_id")
    @classmethod
    def topic_has_class(cls, topic_id: str | None, info: ValidationInfo) -> str | None:
        if topic_id is not None and info.data.get("class_code") is None:
            raise ValueError("A question linked to a topic needs its class_code")
        return topic_id


class DiagramStepInput(BaseModel):
    """One box of a process diagram."""

    model_config = ConfigDict(extra="forbid")

    label: VisualText = Field(max_length=60)
    detail: str | None = Field(default=None, max_length=160)
    next_label: str | None = Field(default=None, max_length=40)


class DiagramLoopInput(BaseModel):
    """An arrow back from a later step to an earlier one, such as 'repeat until converged'."""

    model_config = ConfigDict(extra="forbid")

    from_step: int = Field(ge=2, le=8)
    to_step: int = Field(ge=1, le=7)
    label: str | None = Field(default=None, max_length=40)


class ProcessDiagramInput(BaseModel):
    """A vertical flow of 3 to 8 ordered steps."""

    model_config = ConfigDict(extra="forbid")

    title: VisualText = Field(max_length=80)
    steps: list[DiagramStepInput] = Field(min_length=3, max_length=8)
    loop: DiagramLoopInput | None = None

    @field_validator("loop")
    @classmethod
    def loop_goes_back(
        cls, loop: DiagramLoopInput | None, info: ValidationInfo
    ) -> DiagramLoopInput | None:
        steps = info.data.get("steps")
        if (
            loop is not None
            and steps is not None
            and not (1 <= loop.to_step < loop.from_step <= len(steps))
        ):
            raise ValueError(
                "loop must go from a later step back to an earlier existing step; "
                "a step cannot loop to itself"
            )
        return loop


class TopicStatusInput(BaseModel):
    """The student's results on one topic."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    topic_id: str = Field(max_length=64)


class ExamQuestionInput(BaseModel):
    """One of the student's graded exam questions."""

    model_config = ConfigDict(extra="forbid")

    class_code: ClassCode
    question_id: str = Field(max_length=64)


__all__ = [
    "BloomLevelName",
    "ClassOverviewInput",
    "CreateStudyPlanInput",
    "DiagramLoopInput",
    "DiagramStepInput",
    "ExamQuestionInput",
    "OPTION_LETTERS",
    "PracticeQuestionInput",
    "ProcessDiagramInput",
    "ProposePlanDeletionInput",
    "FindTopicsInput",
    "ListGradedAnswersInput",
    "ListStudyPlansInput",
    "ReadAttachmentInput",
    "ReadGradedAnswersInput",
    "ReadReferenceInput",
    "SearchMaterialsInput",
    "StudyPlanStepInput",
    "StudyPlanStepStatusInput",
    "TopicDetailsInput",
    "TopicStatusInput",
    "UpdateStudyPlanInput",
]
