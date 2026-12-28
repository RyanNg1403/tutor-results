"""The Tutor configuration for a deployment with study plans switched off.

The configuration files always describe the full Tutor. When ``EXAMFORGE_TUTOR_STUDY_PLANS_ENABLED`` is false,
the plan tools and every prompt passage about plans are taken out here, once at startup, so the model never
hears of a feature the student cannot open.
"""

from __future__ import annotations

from infrastructure.tutor.tool_factory import STUDY_PLAN_TOOLS
from infrastructure.tutor.tool_specs import ToolSpecs
from infrastructure.tutor.tutor_config import TutorConfig, TutorConfigError, check_tutor_config

# Whole paragraphs about plans, by how they start.
_PARAGRAPHS = (
    "A study plan built from results ",
    "Study-plan progress is ",
)
# Passages about plans inside paragraphs that stay: from the first text to the end of the second, and what
# replaces it.
_PASSAGES = (
    ("concepts, study skills and plans.", "", "concepts and study skills."),
    (" You may persist a study plan ", "a change to an existing one, ask.", ""),
    (
        "even when the saved-plans digest attached to it, course material,",
        "",
        "even when course material,",
    ),
    ("small talk, refusals or plans.", "", "small talk or refusals."),
    (
        "never mention a plan's status or other internal fields, ",
        "how many are done.",
        "never mention internal fields.",
    ),
    (" This also applies to study plan titles, rationales and steps.", "", ""),
)


def without_study_plans(config: TutorConfig) -> TutorConfig:
    """``config`` without the plan tools and the prompt text about plans.

    Raises TutorConfigError when a passage is not in the prompt exactly once: a prompt edited around plans needs
    its passages updated here too.
    """

    if not STUDY_PLAN_TOOLS & set(config.tool_specs.names):
        return config
    paragraphs = config.system_prompt.split("\n\n")
    for start in _PARAGRAPHS:
        matching = [text for text in paragraphs if text.lstrip("\n").startswith(start)]
        if len(matching) != 1:
            raise TutorConfigError(f"study plans off: no single paragraph starts with {start!r}")
        paragraphs.remove(matching[0])
    prompt = "\n\n".join(paragraphs)
    for first, last, replacement in _PASSAGES:
        if prompt.count(first) != 1:
            raise TutorConfigError(f"study plans off: {first!r} is not in the prompt exactly once")
        start = prompt.index(first)
        end = start + len(first)
        if last:
            if last not in prompt[end:].split("\n", 1)[0]:
                raise TutorConfigError(f"study plans off: {last!r} does not follow {first!r}")
            end = prompt.index(last, end) + len(last)
        prompt = prompt[:start] + replacement + prompt[end:]
    reduced = TutorConfig(
        version=config.version,
        system_prompt=prompt,
        tool_specs=ToolSpecs(
            tuple(spec for spec in config.tool_specs.tools if spec.name not in STUDY_PLAN_TOOLS)
        ),
        schema_version=config.schema_version,
    )
    problems = check_tutor_config(reduced)
    if problems:
        raise TutorConfigError("; ".join(problems))
    return reduced


__all__ = ["without_study_plans"]
