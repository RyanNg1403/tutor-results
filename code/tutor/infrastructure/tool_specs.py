"""The Tutor's tools as data: what the model reads of each tool, kept apart from the code that fetches results.

Each tool has a fixed fetch step in code that returns every field it computes. A tool spec says what the model sees:

- ``description``: the tool's description.
- ``parameters``: the input schema the model is given, as JSON schema. It may differ from the code's own input model
  (``tool_inputs``) only by narrowing it: field descriptions, an optional input left out, a default, or fewer allowed
  values (enum values, numeric bounds, lengths). ``check_input_schema`` enforces this; the code's model still
  validates every call, and the spec's narrower limits are checked after it.
- ``output``: the output schema, a projection of the fetch result (see ``project``): which fields the model reads,
  under which names, in which order and grouping, with optional field descriptions that are added to the tool's
  description. It can only show fields the fetch step returns. ``None`` for a tool whose result is fixed text.

The deployed specs live in ``configs/v1.json``. Another version of the specs, such as an evaluation candidate, is
loaded with ``load_tool_specs`` and passed to ``create_tutor_tools``; no Python changes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

DEFAULT_TOOL_SPECS = Path(__file__).with_name("configs") / "v1.json"

_FIELD_KEYS = frozenset({"name", "from", "description", "fields", "items", "group"})
_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minItems", "minLength")
_UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxItems", "maxLength")
_MISSING = object()


class ToolSpecError(ValueError):
    """A tool spec that does not fit its tool; the message lists every problem."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    output: dict[str, Any] | None

    @property
    def model_description(self) -> str:
        """The description the model reads: the spec's, then any output field descriptions."""

        described = output_field_descriptions(self.output)
        if not described:
            return self.description
        lines = "\n".join(f"- {path}: {text}" for path, text in described)
        return f"{self.description}\n\nResult fields:\n{lines}"


@dataclass(frozen=True, slots=True)
class ToolSpecs:
    tools: tuple[ToolSpec, ...]

    def __getitem__(self, name: str) -> ToolSpec:
        for spec in self.tools:
            if spec.name == name:
                return spec
        raise KeyError(f"No tool spec for {name}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.tools)

    def to_json(self) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                    "output": spec.output,
                }
                for spec in self.tools
            ]
        }


def parse_tool_specs(document: Mapping[str, Any]) -> ToolSpecs:
    """Specs from their JSON form, with each output schema's shape checked."""

    tools = []
    problems: list[str] = []
    for raw in document.get("tools", []):
        spec = ToolSpec(
            name=str(raw["name"]),
            description=str(raw["description"]),
            parameters=dict(raw["parameters"]),
            output=raw.get("output"),
        )
        problems.extend(f"{spec.name}: {problem}" for problem in check_output_schema(spec.output))
        tools.append(spec)
    names = [spec.name for spec in tools]
    problems.extend(f"{name}: listed twice" for name in {n for n in names if names.count(n) > 1})
    if problems:
        raise ToolSpecError("; ".join(problems))
    return ToolSpecs(tuple(tools))


def load_tool_specs(path: Path | str = DEFAULT_TOOL_SPECS) -> ToolSpecs:
    return parse_tool_specs(json.loads(Path(path).read_text(encoding="utf-8")))


@cache
def deployed_tool_specs() -> ToolSpecs:
    return load_tool_specs(DEFAULT_TOOL_SPECS)


# --- Input schemas -------------------------------------------------------------------------------------------------


@cache
def base_parameters(model: type[BaseModel]) -> dict[str, Any]:
    """The input schema the code's own input model gives the model, before a spec narrows it; do not mutate it."""

    async def _unused(**_: Any) -> None:
        return None

    probe = StructuredTool.from_function(
        coroutine=_unused, name="probe", description="probe", args_schema=model
    )
    return convert_to_openai_tool(probe)["function"]["parameters"]


def check_input_schema(
    spec: Mapping[str, Any], base: Mapping[str, Any], path: str = ""
) -> list[str]:
    """How ``spec`` goes beyond narrowing ``base``; empty when it only narrows it."""

    problems: list[str] = []
    where = path or "parameters"
    for key in set(spec) | set(base):
        mine, theirs = spec.get(key, _MISSING), base.get(key, _MISSING)
        if key == "description":
            if mine is not _MISSING and not isinstance(mine, str):
                problems.append(f"{where}: description must be text")
            continue
        if key == "default":
            continue
        if key == "properties":
            problems.extend(_check_properties(spec, base, where))
            continue
        if key == "items" and isinstance(mine, Mapping) and isinstance(theirs, Mapping):
            problems.extend(check_input_schema(mine, theirs, f"{where}[]"))
            continue
        if key == "anyOf" and isinstance(mine, list) and isinstance(theirs, list):
            if len(mine) != len(theirs):
                problems.append(f"{where}: anyOf must keep its {len(theirs)} branches")
            else:
                for index, (left, right) in enumerate(zip(mine, theirs, strict=True)):
                    problems.extend(check_input_schema(left, right, f"{where}|{index}"))
            continue
        if key == "enum" and isinstance(mine, list) and isinstance(theirs, list):
            if not mine or any(value not in theirs for value in mine):
                problems.append(f"{where}: enum must be a non-empty subset of {theirs}")
            continue
        if key in _LOWER_BOUNDS + _UPPER_BOUNDS:
            if not isinstance(mine, (int, float)) or isinstance(mine, bool):
                problems.append(f"{where}: {key} must be a number")
            elif theirs is not _MISSING and (
                mine < theirs if key in _LOWER_BOUNDS else mine > theirs
            ):
                problems.append(f"{where}: {key} {mine} is wider than the code's {theirs}")
            continue
        if mine != theirs:
            problems.append(f"{where}: {key} cannot change")
    for low, high in (("minimum", "maximum"), ("minItems", "maxItems"), ("minLength", "maxLength")):
        if isinstance(spec.get(low), (int, float)) and isinstance(spec.get(high), (int, float)):
            if spec[low] > spec[high]:
                problems.append(f"{where}: {low} is above {high}")
    if "default" in spec and spec.get("default") != base.get("default", _MISSING):
        problems.extend(
            f"{where}: default {problem}" for problem in _violations(spec, spec["default"], "")
        )
    return problems


def _check_properties(spec: Mapping[str, Any], base: Mapping[str, Any], where: str) -> list[str]:
    problems: list[str] = []
    mine = spec.get("properties", {})
    theirs = base.get("properties", {})
    required = set(base.get("required", []))
    for name in mine:
        if name not in theirs:
            problems.append(f"{where}: {name} is not an input of the tool")
    for name, schema in theirs.items():
        if name not in mine:
            if name in required:
                problems.append(f"{where}: required input {name} cannot be left out")
            continue
        problems.extend(check_input_schema(mine[name], schema, f"{where}.{name}"))
    if list(spec.get("required", [])) != list(base.get("required", [])):
        problems.append(f"{where}: required inputs cannot change")
    return problems


def call_arguments(
    spec: Mapping[str, Any], model: type[BaseModel], raw: Mapping[str, Any]
) -> dict[str, Any]:
    """A call's arguments as the fetch step takes them, checked by the code's model and the spec.

    The code's model validates first, so its errors read as they always have; the spec's narrower limits are
    checked after it. A spec default fills a missing input only where it differs from the code's.
    """

    properties: Mapping[str, Any] = spec.get("properties", {})
    left_out = [name for name in raw if name not in properties and name in model.model_fields]
    if left_out:
        raise ValueError(f"{', '.join(left_out)}: not an input of this tool")
    base = base_parameters(model).get("properties", {})
    args = dict(raw)
    for name, schema in properties.items():
        if name not in args and "default" in schema:
            if schema["default"] != base.get(name, {}).get("default", _MISSING):
                args[name] = schema["default"]
    validated = model.model_validate(args)
    problems = _violations(spec, args, "")
    if problems:
        raise ValueError("; ".join(problems))
    return {name: getattr(validated, name) for name in validated.model_dump() if name in args}


def _violations(schema: Mapping[str, Any], value: Any, path: str) -> list[str]:
    """Where ``value`` breaks the limits of ``schema``: enums, bounds, lengths, in nested values and branches."""

    where = path or "value"
    branches = schema.get("anyOf")
    if isinstance(branches, list):
        if value is None and any(branch.get("type") == "null" for branch in branches):
            return []
        results = [
            _violations(branch, value, path) for branch in branches if branch.get("type") != "null"
        ]
        return [] if any(not result for result in results) else (results[0] if results else [])
    problems: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where}: must be one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{where}: must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{where}: must be at most {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            problems.append(f"{where}: must have at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(f"{where}: must have at most {schema['maxLength']} characters")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            problems.append(f"{where}: must have at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{where}: must have at most {schema['maxItems']} items")
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                problems.extend(_violations(items, item, f"{path}[{index}]"))
    if isinstance(value, Mapping):
        for name, sub in schema.get("properties", {}).items():
            if name in value:
                problems.extend(_violations(sub, value[name], f"{path}.{name}" if path else name))
    return problems


# --- Output schemas ------------------------------------------------------------------------------------------------


def project(data: Any, schema: Mapping[str, Any] | None) -> Any:
    """The fetch result as the output schema shows it.

    An object schema is ``{"fields": [...]}`` and a list schema ``{"items": <schema>}``. A field is
    ``{"name": ...}`` with optional ``from`` (a dotted path in the source object, default ``name``),
    ``description``, and one of ``fields`` (project the nested object), ``items`` (project each element of the
    nested list) or ``group`` (a new object made of fields of the current source object). A field without one of
    those is copied whole. A field whose source is missing is left out.
    """

    if schema is None:
        return data
    if "items" in schema:
        if not isinstance(data, list):
            return data
        return [project(item, schema["items"]) for item in data]
    if not isinstance(data, Mapping):
        return data
    return _fields(data, schema.get("fields", []))


def _fields(source: Mapping[str, Any], fields: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in fields:
        name = field["name"]
        if "group" in field:
            out[name] = _fields(source, field["group"])
            continue
        value = _lookup(source, field.get("from", name))
        if value is _MISSING:
            continue
        if "fields" in field:
            value = project(value, {"fields": field["fields"]})
        elif "items" in field:
            value = project(value, {"items": field["items"]})
        out[name] = value
    return out


def _lookup(source: Mapping[str, Any], path: str) -> Any:
    value: Any = source
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return _MISSING
        value = value[part]
    return value


def check_output_schema(schema: Mapping[str, Any] | None, samples: Iterable[Any] = ()) -> list[str]:
    """Problems with an output schema's shape, and, given recorded fetch results, the fields none of them has."""

    if schema is None:
        return []
    problems = _check_schema(schema, "output")
    samples = list(samples)
    if samples and not problems:
        for path in _source_paths(schema, ""):
            if not any(_found(sample, path) for sample in samples):
                problems.append(f"output: no recorded fetch result has {path}")
    return problems


def _check_schema(schema: Any, where: str) -> list[str]:
    if not isinstance(schema, Mapping) or set(schema) not in ({"fields"}, {"items"}):
        return [f'{where}: a schema is {{"fields": [...]}} or {{"items": {{...}}}}']
    if "items" in schema:
        return _check_schema(schema["items"], f"{where}[]")
    return _check_fields(schema["fields"], where)


def _check_fields(fields: Any, where: str) -> list[str]:
    if not isinstance(fields, list):
        return [f"{where}: fields must be a list"]
    problems: list[str] = []
    names: list[str] = []
    for field in fields:
        if (
            not isinstance(field, Mapping)
            or not isinstance(field.get("name"), str)
            or not field["name"]
        ):
            problems.append(f"{where}: every field needs a name")
            continue
        name = field["name"]
        names.append(name)
        here = f"{where}.{name}"
        if set(field) - _FIELD_KEYS:
            problems.append(f"{here}: unknown keys {sorted(set(field) - _FIELD_KEYS)}")
        if len({"fields", "items", "group"} & set(field)) > 1:
            problems.append(f"{here}: at most one of fields, items and group")
        if "from" in field and (
            not isinstance(field["from"], str) or not _PATH.match(field["from"])
        ):
            problems.append(f"{here}: from must be a dotted field path")
        if "group" in field and "from" in field:
            problems.append(f"{here}: a group is built from the current object and has no from")
        if "description" in field and not isinstance(field["description"], str):
            problems.append(f"{here}: description must be text")
        if "fields" in field:
            problems.extend(_check_fields(field["fields"], here))
        if "items" in field:
            problems.extend(_check_schema(field["items"], f"{here}[]"))
        if "group" in field:
            problems.extend(_check_fields(field["group"], here))
    problems.extend(
        f"{where}: {name} appears twice"
        for name in sorted({n for n in names if names.count(n) > 1})
    )
    return problems


def _source_paths(schema: Mapping[str, Any], prefix: str) -> list[str]:
    if "items" in schema:
        return _source_paths(schema["items"], f"{prefix}[]")
    return _field_paths(schema["fields"], prefix)


def _field_paths(fields: Sequence[Mapping[str, Any]], prefix: str) -> list[str]:
    paths: list[str] = []
    for field in fields:
        if "group" in field:
            paths.extend(_field_paths(field["group"], prefix))
            continue
        path = (
            f"{prefix}.{field.get('from', field['name'])}"
            if prefix
            else field.get("from", field["name"])
        )
        paths.append(path)
        if "fields" in field:
            paths.extend(_field_paths(field["fields"], path))
        if "items" in field:
            paths.extend(_source_paths(field["items"], f"{path}[]"))
    return paths


def _found(data: Any, path: str) -> bool:
    """Whether ``data`` has ``path``; ``a[].b`` holds when any element of ``a`` has ``b``."""

    if not path:
        return True
    if path.startswith("[]"):
        rest = path[2:].lstrip(".")
        return isinstance(data, list) and any(_found(item, rest) for item in data)
    head, _, rest = path.partition(".")
    if head.endswith("[]"):
        key = head[:-2]
        return (
            isinstance(data, Mapping)
            and key in data
            and _found(data[key], "[]" + ("." + rest if rest else ""))
        )
    if not isinstance(data, Mapping) or head not in data:
        return False
    return _found(data[head], rest)


def output_field_descriptions(schema: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """Each described output field with its path as the model reads it, such as ``answers[].score``."""

    if schema is None:
        return []
    return _described(schema, "")


def _described(schema: Mapping[str, Any], prefix: str) -> list[tuple[str, str]]:
    if "items" in schema:
        return _described(schema["items"], f"{prefix}[]")
    found: list[tuple[str, str]] = []
    for field in schema.get("fields", []):
        path = f"{prefix}.{field['name']}" if prefix else field["name"]
        if isinstance(field.get("description"), str):
            found.append((path, field["description"]))
        if "fields" in field:
            found.extend(_described({"fields": field["fields"]}, path))
        if "group" in field:
            found.extend(_described({"fields": field["group"]}, path))
        if "items" in field:
            found.extend(_described(field["items"], f"{path}[]"))
    return found


__all__ = [
    "DEFAULT_TOOL_SPECS",
    "ToolSpec",
    "ToolSpecError",
    "ToolSpecs",
    "base_parameters",
    "call_arguments",
    "check_input_schema",
    "check_output_schema",
    "deployed_tool_specs",
    "load_tool_specs",
    "output_field_descriptions",
    "parse_tool_specs",
    "project",
]
