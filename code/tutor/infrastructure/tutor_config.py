"""Versioned Tutor configuration: system prompt template and tool specs as one validated unit.

The deployed configuration lives in ``configs/v1.json`` and is resolved once at runtime startup.
Alternate configurations (e.g. a manually edited or offline-evaluated candidate) can be validated,
exported, reviewed via pull request, activated by setting ``EXAMFORGE_TUTOR_CONFIG_VERSION`` (or
``EXAMFORGE_TUTOR_CONFIG_PATH`` for a standalone file), and rolled back by switching the setting
back to a known version such as ``v1``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from infrastructure.tutor.tool_factory import check_tool_specs
from infrastructure.tutor.tool_specs import (
    ToolSpecError,
    ToolSpecs,
    check_output_schema,
    parse_tool_specs,
)

CONFIG_SCHEMA_VERSION = 1
DEFAULT_TUTOR_CONFIG_VERSION = "v1"
TUTOR_CONFIGS_DIR = Path(__file__).with_name("configs")
DEFAULT_TUTOR_CONFIG = TUTOR_CONFIGS_DIR / f"{DEFAULT_TUTOR_CONFIG_VERSION}.json"
MAX_TOOL_ROUNDS_PLACEHOLDER = "{max_tool_rounds}"

_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ALLOWED_TOP_KEYS = frozenset({"schema_version", "version", "system_prompt", "tools"})


class TutorConfigError(ValueError):
    """A Tutor configuration that fails schema, prompt, or tool-spec validation."""


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 preserving field and property order (relevant for cached prefixes)."""

    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_config_version(version: str) -> str:
    """Validate a safe version identifier (no path separators or traversal)."""

    if not isinstance(version, str) or _VERSION_PATTERN.fullmatch(version) is None:
        raise TutorConfigError(
            "version must be 1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
        )
    return version


def _check_fields(
    *,
    schema_version: Any,
    version: Any,
    system_prompt: Any,
    expected_version: str | None = None,
) -> list[str]:
    """Single source of truth for Tutor config metadata and prompt-template checks."""

    problems: list[str] = []
    if isinstance(schema_version, bool) or schema_version != CONFIG_SCHEMA_VERSION:
        problems.append(f"schema_version must be {CONFIG_SCHEMA_VERSION}")
    if not isinstance(version, str) or _VERSION_PATTERN.fullmatch(version) is None:
        problems.append("version must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    elif expected_version is not None and version != expected_version:
        problems.append(f"version {version!r} does not match expected {expected_version!r}")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        problems.append("system_prompt must be a non-empty string")
    else:
        if "\x00" in system_prompt:
            problems.append("system_prompt must not contain NUL bytes")
        if MAX_TOOL_ROUNDS_PLACEHOLDER not in system_prompt:
            problems.append(f"system_prompt must include {MAX_TOOL_ROUNDS_PLACEHOLDER}")
    return problems


@dataclass(frozen=True, slots=True)
class TutorConfig:
    """One immutable, validated Tutor configuration bundle (prompt template + tool specs)."""

    version: str
    system_prompt: str
    tool_specs: ToolSpecs
    schema_version: int = CONFIG_SCHEMA_VERSION
    sha256: str = field(init=False)
    tool_specs_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_specs_sha256", _canonical_sha256(self.tool_specs.to_json()))
        object.__setattr__(self, "sha256", _canonical_sha256(self.to_json()))

    def render_system_prompt(self, max_tool_rounds: int) -> str:
        """Render the system prompt for a turn policy without altering any other bytes."""

        return self.system_prompt.replace(MAX_TOOL_ROUNDS_PLACEHOLDER, str(max_tool_rounds))

    def prompt_sha256(self, max_tool_rounds: int) -> str:
        """SHA-256 of the rendered system prompt sent to the model."""

        return hashlib.sha256(self.render_system_prompt(max_tool_rounds).encode("utf-8")).hexdigest()

    def to_json(self) -> dict[str, Any]:
        """Serialize to the canonical on-disk configuration contract."""

        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "system_prompt": self.system_prompt,
            "tools": self.tool_specs.to_json()["tools"],
        }

    def trace_identity(self) -> dict[str, str]:
        """Compact, non-sensitive identifiers stored in each saved turn trace."""

        return {
            "config_version": self.version,
            "config_sha256": self.sha256,
            "tool_specs_sha256": self.tool_specs_sha256,
        }


def check_tutor_config(config: TutorConfig) -> list[str]:
    """Return every reason ``config`` is invalid; empty when ready to drive the Tutor."""

    problems = _check_fields(
        schema_version=config.schema_version,
        version=config.version,
        system_prompt=config.system_prompt,
    )
    problems.extend(check_tool_specs(config.tool_specs))
    return problems


def parse_tutor_config(
    document: Mapping[str, Any],
    *,
    expected_version: str | None = None,
) -> TutorConfig:
    """Parse and strictly validate a Tutor configuration JSON object."""

    if not isinstance(document, Mapping):
        raise TutorConfigError("Tutor config must be a JSON object")

    problems: list[str] = []
    unknown = sorted(set(document) - _ALLOWED_TOP_KEYS)
    if unknown:
        problems.append(f"unknown top-level keys {unknown}")

    problems.extend(
        _check_fields(
            schema_version=document.get("schema_version"),
            version=document.get("version"),
            system_prompt=document.get("system_prompt"),
            expected_version=expected_version,
        )
    )

    raw_tools = document.get("tools")
    tool_specs: ToolSpecs | None = None
    if not isinstance(raw_tools, list):
        problems.append("tools must be a list")
    else:
        try:
            tool_specs = parse_tool_specs({"tools": raw_tools})
        except (ToolSpecError, KeyError, TypeError, ValueError) as exc:
            problems.append(f"tools: {exc}")

    if tool_specs is not None:
        problems.extend(check_tool_specs(tool_specs))

    if problems:
        raise TutorConfigError("; ".join(problems))
    assert tool_specs is not None
    return TutorConfig(
        version=str(document["version"]),
        system_prompt=str(document["system_prompt"]),
        tool_specs=tool_specs,
        schema_version=CONFIG_SCHEMA_VERSION,
    )


def load_tutor_config(
    path: Path | str,
    *,
    expected_version: str | None = None,
) -> TutorConfig:
    """Load and validate a Tutor configuration JSON file from disk."""

    file_path = Path(path)
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TutorConfigError(
            f"Cannot read Tutor config {file_path}: {exc.strerror or exc}"
        ) from None
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TutorConfigError(f"Invalid JSON in Tutor config {file_path}: {exc.msg}") from None
    return parse_tutor_config(document, expected_version=expected_version)


def load_named_tutor_config(
    version: str,
    *,
    configs_dir: Path = TUTOR_CONFIGS_DIR,
) -> TutorConfig:
    """Load a checked-in versioned Tutor configuration by version name."""

    safe_version = validate_config_version(version)
    return load_tutor_config(configs_dir / f"{safe_version}.json", expected_version=safe_version)


def list_tutor_config_versions(configs_dir: Path = TUTOR_CONFIGS_DIR) -> tuple[str, ...]:
    """List available reviewed version names in ``configs_dir``."""

    if not configs_dir.is_dir():
        return ()
    return tuple(
        sorted(
            path.stem
            for path in configs_dir.glob("*.json")
            if _VERSION_PATTERN.fullmatch(path.stem) is not None
        )
    )


@cache
def deployed_tutor_config() -> TutorConfig:
    """The default checked-in Tutor configuration, loaded and validated once per process."""

    return load_named_tutor_config(DEFAULT_TUTOR_CONFIG_VERSION)


def resolve_tutor_config(
    *,
    version: str = DEFAULT_TUTOR_CONFIG_VERSION,
    path: Path | str | None = None,
    configs_dir: Path = TUTOR_CONFIGS_DIR,
) -> TutorConfig:
    """Resolve the active Tutor configuration once from version or explicit file path."""

    safe_version = validate_config_version(version)
    if path is not None:
        if safe_version != DEFAULT_TUTOR_CONFIG_VERSION:
            raise TutorConfigError(
                "Set either tutor_config_version or tutor_config_path, not both"
            )
        return load_tutor_config(path)
    if safe_version == DEFAULT_TUTOR_CONFIG_VERSION and configs_dir == TUTOR_CONFIGS_DIR:
        return deployed_tutor_config()
    return load_named_tutor_config(safe_version, configs_dir=configs_dir)


def tutor_config_with_tool_specs(
    tool_specs: ToolSpecs,
    *,
    version: str = "custom",
    system_prompt: str | None = None,
) -> TutorConfig:
    """Build a validated TutorConfig combining custom ``tool_specs`` with a prompt template."""

    base = deployed_tutor_config()
    complete_specs = tool_specs
    # Preserve backwards compatibility for standalone tool specs predating newer source tools.
    for name in ("read_tagged_source", "search_materials"):
        if name not in complete_specs.names:
            complete_specs = ToolSpecs((*complete_specs.tools, base.tool_specs[name]))
    config = TutorConfig(
        version=validate_config_version(version),
        system_prompt=base.system_prompt if system_prompt is None else system_prompt,
        tool_specs=complete_specs,
    )
    problems = check_tutor_config(config)
    if problems:
        raise TutorConfigError("; ".join(problems))
    return config


def export_tutor_config(
    config: TutorConfig,
    output_path: Path | str,
    *,
    version: str | None = None,
) -> Path:
    """Validate and export a Tutor configuration to a standalone JSON file for editing or handoff."""

    target = config
    if version is not None and version != config.version:
        target = TutorConfig(
            version=validate_config_version(version),
            system_prompt=config.system_prompt,
            tool_specs=config.tool_specs,
            schema_version=config.schema_version,
        )
    problems = check_tutor_config(target)
    if problems:
        raise TutorConfigError("; ".join(problems))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(target.to_json(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def check_config_against_traces(config: TutorConfig, traces_path: Path | str) -> list[str]:
    """Check each tool's output schema against recorded ``fetch`` results in a JSONL trace export."""

    samples_by_tool: dict[str, list[Any]] = {}
    file_path = Path(traces_path)
    try:
        lines: Iterable[str] = file_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TutorConfigError(f"Cannot read traces {file_path}: {exc.strerror or exc}") from None
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TutorConfigError(
                f"Invalid JSON in {file_path} line {line_no}: {exc.msg}"
            ) from None
        for step in record.get("steps", []) if isinstance(record, Mapping) else []:
            if (
                isinstance(step, Mapping)
                and step.get("type") == "tool"
                and isinstance(step.get("name"), str)
                and step.get("fetch") is not None
            ):
                samples_by_tool.setdefault(step["name"], []).append(step["fetch"])
    problems: list[str] = []
    for spec in config.tool_specs.tools:
        samples = samples_by_tool.get(spec.name)
        if samples:
            problems.extend(
                f"{spec.name}: {problem}" for problem in check_output_schema(spec.output, samples)
            )
    return problems


def diff_tutor_configs(base: TutorConfig, candidate: TutorConfig) -> dict[str, Any]:
    """Summarize prompt and per-tool differences between two validated Tutor configurations."""

    base_tools = {spec.name: spec for spec in base.tool_specs.tools}
    cand_tools = {spec.name: spec for spec in candidate.tool_specs.tools}
    changed_tools = sorted(
        name
        for name in set(base_tools) | set(cand_tools)
        if base_tools.get(name) != cand_tools.get(name)
    )
    return {
        "base_version": base.version,
        "candidate_version": candidate.version,
        "base_sha256": base.sha256,
        "candidate_sha256": candidate.sha256,
        "prompt_changed": base.system_prompt != candidate.system_prompt,
        "changed_tools": changed_tools,
    }


__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_TUTOR_CONFIG",
    "DEFAULT_TUTOR_CONFIG_VERSION",
    "MAX_TOOL_ROUNDS_PLACEHOLDER",
    "TUTOR_CONFIGS_DIR",
    "TutorConfig",
    "TutorConfigError",
    "check_config_against_traces",
    "check_tutor_config",
    "deployed_tutor_config",
    "diff_tutor_configs",
    "export_tutor_config",
    "list_tutor_config_versions",
    "load_named_tutor_config",
    "load_tutor_config",
    "parse_tutor_config",
    "resolve_tutor_config",
    "tutor_config_with_tool_specs",
    "validate_config_version",
]
