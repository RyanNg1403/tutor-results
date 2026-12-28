"""LLM checks on one lecturer-style extraction, after the code checks. Standard library only.

Run from the extraction folder after Codex finishes:

    python3 verify.py

Every call is `codex exec` on gpt-6.2-sol at low reasoning effort. The command prefix comes from
STYLE_CODEX (default `codex-proxy pool exec`, the five pooled accounts). Results are cached under
checks/, so a rerun resumes.

1. Entry check, one call per entry that passed the code checks: does the excerpt show the habit; is it
   a teaching habit rather than course content; is the aspect right. Any "no" drops the entry.
2. Summary check, one call per aspect: the summary sentences no surviving entry backs. If any, the
   summary is rewritten from the surviving entries and checked again, at most twice; still failing
   refuses the run.

Writes output/verified.jsonl, output/summaries.verified.json and output/report.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from codecheck import ASPECTS, SUMMARY_WORDS, check, load_input
except ImportError:
    from tests.tutor.style.codecheck import ASPECTS, SUMMARY_WORDS, check, load_input

MODEL_FLAGS = ["-m", "gpt-6.2-sol", "-c", "model_reasoning_effort=low"]
WORKERS = int(os.environ.get("STYLE_WORKERS", "8"))
REWRITES = 2

ASPECT_LINES = {
    "communication": "how the lecturer talks to the class: forms of address, register, questions put to "
    "the class, encouragement",
    "terminology": "which words they use for concepts: Vietnamese or English terms, how they introduce "
    "and gloss a term",
    "way_of_explaining": "how an explanation is built: its order, the steps, the checks along the way",
    "examples_and_analogies": "the specific examples and analogies they use for specific concepts",
    "emphasis": "what they stress: points they call important, mistakes they warn about, what they "
    "tell students to remember",
}

YES_NO = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["yes", "no"]},
        "reason": {"type": "string"},
    },
    "required": ["answer", "reason"],
    "additionalProperties": False,
}
ENTRY_SCHEMA = {
    "type": "object",
    "properties": {"shows_habit": YES_NO, "teaching_habit": YES_NO, "right_aspect": YES_NO},
    "required": ["shows_habit", "teaching_habit", "right_aspect"],
    "additionalProperties": False,
}
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"unbacked_sentences": {"type": "array", "items": {"type": "string"}}},
    "required": ["unbacked_sentences"],
    "additionalProperties": False,
}
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}

ENTRY_PROMPT = """You check one entry of a lecturer's teaching-style profile, taken from a Vietnamese \
lecture transcript (speech-to-text; ignore its noise). The profile records how the lecturer teaches, \
never what the course teaches.

Aspect "{aspect}": {aspect_line}.

Statement (an instruction to a tutor): {statement}
Excerpt (verbatim from the transcript): {excerpt}

The transcript's whole 5-minute block holding the excerpt:
{block}

Answer each with yes or no and a one-sentence reason:
- shows_habit: does the excerpt show what the statement describes?
- teaching_habit: is it a habit of how the lecturer teaches, rather than course content?
- right_aspect: does it belong under the aspect "{aspect}"?"""

SUMMARY_PROMPT = """Below is the "{aspect}" summary of a lecturer's teaching-style profile ({aspect_line}), \
and the entries it must rest on. List every sentence of the summary that no entry backs, copied exactly. \
A sentence is backed when one or more entries show what it says. Return an empty list if all are backed.

Summary:
{summary}

Entries:
{entries}"""

REWRITE_PROMPT = """Rewrite the "{aspect}" summary of a lecturer's teaching-style profile ({aspect_line}). \
Write it as instructions to a tutor, in English, saying only what the entries below show. Aim for \
about {target} words; it must never exceed {words} words (the current summary has {current} words). Keep the lecturer's Vietnamese wording where an entry quotes it.

The current summary has sentences no entry backs:
{unbacked}

Current summary:
{summary}

Entries:
{entries}"""


def codex_command() -> list[str]:
    return shlex.split(os.environ.get("STYLE_CODEX", "codex-proxy pool exec"))


def ask(cache: Path, prompt: str, schema: dict) -> dict:
    """One structured call, cached by its input."""
    key = hashlib.sha256((prompt + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:24]
    path = cache / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        schema_file = Path(work) / "schema.json"
        schema_file.write_text(json.dumps(schema))
        answer_file = Path(work) / "answer.json"
        command = [
            *codex_command(),
            *MODEL_FLAGS,
            "--skip-git-repo-check",
            "--ephemeral",
            "--color",
            "never",
            "--output-schema",
            str(schema_file),
            "-o",
            str(answer_file),
            "-C",
            work,
            "-",
        ]
        error = ""
        for attempt in range(6):
            done = subprocess.run(
                command, input=prompt.encode(), capture_output=True, timeout=300, check=False
            )
            if done.returncode == 0 and answer_file.exists():
                try:
                    result = json.loads(answer_file.read_text())
                    path.write_text(json.dumps(result, ensure_ascii=False))
                    return result
                except ValueError:
                    error = "answer is not JSON"
            else:
                error = done.stderr.decode(errors="replace")[-400:]
            time.sleep(min(30 * 2**attempt, 300))
    raise RuntimeError(f"call failed after retries: {error}")


def entry_lines(entries: list[dict]) -> str:
    lines = (f"- {e['statement']} (excerpt: {e['excerpt']})" for e in entries)
    return "\n".join(lines) or "(no entries)"


def verify(folder: Path) -> dict:
    report = check(folder)
    if report["refused"]:
        report.pop("kept")
        return report
    texts, _ = load_input(folder)
    kept = report.pop("kept")
    cache = folder / "checks"

    def check_entry(entry: dict) -> tuple[dict, dict]:
        first = entry["sources"][0]
        prompt = ENTRY_PROMPT.format(
            aspect=entry["aspect"],
            aspect_line=ASPECT_LINES[entry["aspect"]],
            statement=entry["statement"],
            excerpt=entry["excerpt"],
            block=texts[first["video_id"]][first["block_start"]],
        )
        return entry, ask(cache / "entries", prompt, ENTRY_SCHEMA)

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(check_entry, kept))
    verified, dropped = [], Counter()
    for entry, answer in results:
        failed = [
            q
            for q in ("shows_habit", "teaching_habit", "right_aspect")
            if answer[q]["answer"] != "yes"
        ]
        if failed:
            dropped[failed[0]] += 1
        else:
            verified.append({k: v for k, v in entry.items() if k != "line"})

    summaries = json.loads((folder / "output" / "summaries.json").read_text())
    rewrites: dict[str, int] = {}
    unbacked_left: dict[str, list[str]] = {}

    def settle(aspect: str) -> tuple[str, str, int, list[str]]:
        entries = entry_lines([e for e in verified if e["aspect"] == aspect])
        summary = summaries[aspect]
        for round_ in range(REWRITES + 1):
            unbacked = ask(
                cache / "summaries",
                SUMMARY_PROMPT.format(
                    aspect=aspect,
                    aspect_line=ASPECT_LINES[aspect],
                    summary=summary,
                    entries=entries,
                ),
                SUMMARY_SCHEMA,
            )["unbacked_sentences"]
            if entries != "(no entries)" and not summary.strip():
                unbacked = [*unbacked, "(the summary is empty though entries exist)"]
            if len(summary.split()) > SUMMARY_WORDS:
                unbacked = [*unbacked, f"(the summary is over {SUMMARY_WORDS} words)"]
            if not unbacked:
                return aspect, summary, round_, []
            if round_ == REWRITES:
                return aspect, summary, round_, unbacked
            summary = ask(
                cache / "rewrites",
                REWRITE_PROMPT.format(
                    aspect=aspect,
                    aspect_line=ASPECT_LINES[aspect],
                    words=SUMMARY_WORDS,
                    target=SUMMARY_WORDS * 3 // 4,
                    current=len(summary.split()),
                    unbacked="\n".join(f"- {s}" for s in unbacked),
                    summary=summary,
                    entries=entries,
                ),
                REWRITE_SCHEMA,
            )["summary"]
        raise AssertionError

    with ThreadPoolExecutor(len(ASPECTS)) as pool:
        for aspect, summary, count, unbacked in pool.map(settle, ASPECTS):
            summaries[aspect] = summary
            rewrites[aspect] = count
            if unbacked:
                unbacked_left[aspect] = unbacked

    out = folder / "output"
    (out / "verified.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in verified)
    )
    (out / "summaries.verified.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=1)
    )
    sources = [len(e["sources"]) for e in verified]
    report.update(
        {
            "entries_verified": len(verified),
            "entries_dropped_by_llm": dict(dropped),
            "verified_per_aspect": dict(Counter(e["aspect"] for e in verified)),
            "sources_per_entry": {
                "mean": round(sum(sources) / len(sources), 2) if sources else 0,
                "max": max(sources, default=0),
                "single_source": sum(1 for n in sources if n == 1),
            },
            "summary_rewrites": rewrites,
            "summaries_unbacked": unbacked_left,
            "refused": bool(unbacked_left),
        }
    )
    return report


def main() -> None:
    folder = Path.cwd()
    report = verify(folder)
    (folder / "output" / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(1 if report["refused"] else 0)


if __name__ == "__main__":
    main()
