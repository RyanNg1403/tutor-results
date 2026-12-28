"""CLI entry point for inspecting, validating, exporting, and diffing Tutor configurations.

Kept separate from ``tutor_config`` so ``python -m infrastructure.tutor.config_cli`` runs without
``runpy`` pre-import warnings.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from infrastructure.tutor.tutor_config import (
    DEFAULT_TUTOR_CONFIG_VERSION,
    TUTOR_CONFIGS_DIR,
    TutorConfig,
    TutorConfigError,
    check_config_against_traces,
    diff_tutor_configs,
    export_tutor_config,
    list_tutor_config_versions,
    load_named_tutor_config,
    load_tutor_config,
)


def _load_target(target: str, *, configs_dir: Path) -> TutorConfig:
    candidate_path = Path(target)
    if candidate_path.is_file() or target.endswith(".json") or "/" in target or "\\" in target:
        return load_tutor_config(candidate_path)
    return load_named_tutor_config(target, configs_dir=configs_dir)


def main(argv: Sequence[str] | None = None, *, configs_dir: Path = TUTOR_CONFIGS_DIR) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infrastructure.tutor.config_cli",
        description="Manage versioned Tutor configuration files (prompt template + tool specs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List reviewed configuration versions and their hashes.")

    val = sub.add_parser("validate", help="Validate a candidate configuration file or version.")
    val.add_argument("target", help="Path to a candidate JSON file or a version name in configs/.")
    val.add_argument(
        "--traces",
        help="Optional exported turn_traces.jsonl to validate tool output schemas against fetch samples.",
    )
    val.add_argument(
        "--max-tool-rounds",
        type=int,
        default=6,
        help="Tool-round cap used to compute the rendered prompt_sha256 (default: 6).",
    )

    exp = sub.add_parser("export", help="Export a validated configuration to a JSON file.")
    exp.add_argument("--output", required=True, help="Destination JSON file path.")
    exp.add_argument(
        "--from",
        dest="source",
        default=DEFAULT_TUTOR_CONFIG_VERSION,
        help=f"Source version name or JSON path (default: {DEFAULT_TUTOR_CONFIG_VERSION}).",
    )
    exp.add_argument("--as-version", dest="as_version", help="Version label for the exported file.")

    diff_p = sub.add_parser("diff", help="Summarize differences between two configurations.")
    diff_p.add_argument("base", help="Base version name or JSON path.")
    diff_p.add_argument("candidate", help="Candidate version name or JSON path.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "list":
            rows = [
                load_named_tutor_config(name, configs_dir=configs_dir).trace_identity()
                for name in list_tutor_config_versions(configs_dir)
            ]
            print(json.dumps({"versions": rows}, indent=2))
            return 0
        if args.command == "validate":
            cfg = _load_target(args.target, configs_dir=configs_dir)
            if args.traces:
                trace_problems = check_config_against_traces(cfg, args.traces)
                if trace_problems:
                    raise TutorConfigError("; ".join(trace_problems))
            print(
                json.dumps(
                    {
                        "valid": True,
                        **cfg.trace_identity(),
                        "prompt_sha256": cfg.prompt_sha256(args.max_tool_rounds),
                        "tools": len(cfg.tool_specs.tools),
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "export":
            cfg = _load_target(args.source, configs_dir=configs_dir)
            out = export_tutor_config(cfg, args.output, version=args.as_version)
            exported = load_tutor_config(out)
            print(json.dumps({"exported": str(out), **exported.trace_identity()}, indent=2))
            return 0
        if args.command == "diff":
            base = _load_target(args.base, configs_dir=configs_dir)
            cand = _load_target(args.candidate, configs_dir=configs_dir)
            print(json.dumps(diff_tutor_configs(base, cand), indent=2))
            return 0
    except TutorConfigError as exc:
        print(f"Invalid Tutor config: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
