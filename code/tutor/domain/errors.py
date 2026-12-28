"""Stable, transport-neutral failures for student progress reads."""


class TutorError(Exception):
    code = "tutor.failed"
    public_message = "The student progress request could not be completed."

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.public_message)


class TutorForbidden(TutorError):
    code = "tutor.forbidden"
    public_message = "You do not have permission to read this student progress."


class TutorNotFound(TutorError):
    code = "tutor.not_found"
    public_message = "The requested student progress was not found."


class TutorStudentNotFound(TutorNotFound):
    code = "tutor.student_not_found"
    public_message = "The requested student is not enrolled in this class."


class TutorUnavailable(TutorError):
    code = "tutor.unavailable"
    public_message = "Student progress is temporarily unavailable."


class TutorInvalid(TutorError):
    code = "tutor.invalid"
    public_message = "The Tutor request is invalid."


class TutorExamInProgress(TutorError):
    """An online exam of one of the conversation's classes is running; the tutor waits until it ends."""

    code = "tutor.exam_in_progress"
    public_message = "The tutor is paused while an exam of this class is running."


class TutorChatFull(TutorError):
    """The chat replays too much history to take another message; a new chat continues."""

    code = "tutor.chat_full"
    public_message = "This chat is full. Start a new chat to keep going."


class UsageLimitExceeded(TutorError):
    code = "tutor.usage_limit_exceeded"
    public_message = "The Tutor usage limit has been reached."

    def __init__(
        self,
        detail: str = public_message,
        *,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.public_message = detail
        self.retry_after_seconds = retry_after_seconds


__all__ = [
    "TutorChatFull",
    "TutorError",
    "TutorExamInProgress",
    "TutorForbidden",
    "TutorInvalid",
    "TutorNotFound",
    "TutorStudentNotFound",
    "TutorUnavailable",
    "UsageLimitExceeded",
]
