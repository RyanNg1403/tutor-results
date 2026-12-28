"""Rescore the five benchmark-only configurations from saved traces, offline."""

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import mean
from zipfile import ZipFile

from tests.tutor.rqa.grounding_run import PROMPT, SUFFIX, system_text
from tests.tutor.rqa.grounding_score import ROOT, Scorer, rows

SYSTEMS = {
    "traditional": ("nemotron", "traditional", "Traditional RAG · Nemotron"),
    "agentic": ("nemotron", "agentic", "Agentic RAG · Nemotron"),
    "qwen_traditional": ("qwen", "traditional", "Traditional RAG · Qwen"),
    "qwen_agentic": ("qwen", "agentic", "Agentic RAG · Qwen"),
    "tutor": ("tutor", "tutor", "Tutor"),
}
TYPES = {
    "overall": "Overall",
    "1": "Weaknesses",
    "2": "What to review",
    "3": "Why points were lost",
    "6": "Concept tied to a mistake",
    "7": "Unnamed concept",
    "8": "In-depth explanation",
}
METRICS = ("precision", "recall", "f1")


def validate(trace, system):
    steps = trace["steps"]
    if not steps or not trace["reply"] or trace["system"] != system:
        raise ValueError("Incomplete saved turn")
    if system == "tutor":
        calls = [c for step in steps if step["type"] == "model" for c in step["tool_calls"]]
        results = [step for step in steps if step["type"] == "tool"]
        if any("args" not in c for c in calls) or any("content" not in r for r in results):
            raise ValueError("Missing Tutor tool arguments or results")
        if Counter(c["id"] for c in calls) != Counter(t["call_id"] for t in results):
            raise ValueError("Unmatched Tutor tool calls")
    else:
        if trace["top_k"] != 20 or any(len(s["indices"]) > 20 for s in trace["searches"]):
            raise ValueError("Unexpected retrieval size")
        if system == "traditional" and system_text(steps[0]["data"]["content"]) != PROMPT + SUFFIX:
            raise ValueError("Unexpected traditional RAG prompt")


def aggregate(records):
    total = sum(Decimal(r["usd"]) for r in records)
    keys = (*METRICS, "input_tokens", "cached_tokens", "output_tokens", "cache_write_tokens")
    return dict(
        instances=len(records),
        **{k: mean(r[k] for r in records) for k in keys},
        usd_total=str(total),
        usd_per_instance=str(total / len(records)),
    )


def report(summary):
    lines = [
        "# Source Grounding with shared reply rules",
        "",
        "Each score is the mean of the corresponding per-instance metric. Input includes cache reads. Cost covers the language model for completed turns and excludes retrieval infrastructure and failed attempts.",
    ]
    keys = (*METRICS, "usd_per_instance")
    for tag, title in TYPES.items():
        group = summary[tag]
        lines.extend(
            [
                "",
                f"## {title} ({group['tutor']['instances']})",
                "",
                "| System | Precision (%) | Recall (%) | F1 (%) | Input | Cached | Output | USD per instance |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        best = {
            k: (min if k == "usd_per_instance" else max)(float(v[k]) for v in group.values())
            for k in keys
        }
        for system, (_, _, name) in SYSTEMS.items():
            row = group[system]
            formatted = {}
            for k in keys:
                value = float(row[k])
                text = f"{value * 100:.2f}" if k in METRICS else f"{value:.6f}"
                formatted[k] = f"**{text}**" if value == best[k] else text
            tokens = [f"{row[k]:,.1f}" for k in ("input_tokens", "cached_tokens", "output_tokens")]
            lines.append(
                "| "
                + " | ".join(
                    [name, *(formatted[k] for k in METRICS), *tokens, formatted["usd_per_instance"]]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def main():
    with ZipFile(ROOT / "corpus.zip") as archive:
        scorer = Scorer(json.loads(archive.read("docs.json")))
    dataset = list(rows("dataset.jsonl"))
    if len({row["id"] for row in dataset}) != len(dataset):
        raise ValueError("Duplicate instance ids")
    summary = {tag: {} for tag in TYPES}
    records = []
    for name, (stack, system, _) in SYSTEMS.items():
        path = ROOT / f"results-rules-{stack}"
        saved = json.loads((path / f"summary-{len(dataset)}.json").read_text())
        groups = defaultdict(list)
        for row in dataset:
            trace = json.loads((path / f"{row['id']}-{system}.json").read_text())
            validate(trace, system)
            scores = scorer.reply(row, trace["reply"])
            if trace["id"] != row["id"] or scores != trace["metrics"]:
                raise ValueError((name, row["id"]))
            record = {
                "id": row["id"],
                "type": str(row["type"]),
                "system": name,
                **{k: scores[k] for k in METRICS},
                **trace["usage"],
            }
            records.append(record)
            for tag in ("overall", record["type"]):
                groups[tag].append(record)
        for tag in TYPES:
            value = aggregate(groups[tag])
            if saved[tag][system] != value:
                raise ValueError((tag, system))
            summary[tag][name] = value
        print(name, "verified", len(groups["overall"]))
    target = ROOT / "comparison-rules"
    target.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    target.with_suffix(".md").write_text(report(summary))
    with target.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
