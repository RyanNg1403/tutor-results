"""Code checks on one lecturer-style extraction. Standard library only: Codex runs it as check.py.

Run from the extraction folder (the one holding input/ and output/):

    python3 check.py

Entries failing a check are dropped and counted by reason.
Coverage is reported, never refused.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ASPECTS = (
    "communication",
    "terminology",
    "way_of_explaining",
    "examples_and_analogies",
    "emphasis",
)
SUMMARY_WORDS = 200
EXCERPT_CHARS = 400
STAMP = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\][ \t]*$", re.MULTILINE)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def blocks(transcript: str) -> dict[int, str]:
    """Each block's start in seconds and its text, up to the next stamp."""
    marks = list(STAMP.finditer(transcript))
    out = {}
    for i, mark in enumerate(marks):
        h, m, s = (int(x) for x in mark.groups())
        end = marks[i + 1].start() if i + 1 < len(marks) else len(transcript)
        out[h * 3600 + m * 60 + s] = normalize(transcript[mark.end() : end])
    return out


def load_input(folder: Path) -> tuple[dict[str, dict[int, str]], dict[str, int]]:
    videos = json.loads((folder / "input" / "videos.json").read_text())
    texts = {
        v["video_id"]: blocks(
            (folder / "input" / "transcripts" / f"{v['video_id']}.txt").read_text()
        )
        for v in videos
    }
    durations = {v["video_id"]: v["duration_seconds"] or 0 for v in videos}
    return texts, durations


def words(text: str) -> str:
    """Lower-case words only, so punctuation and capitals never matter."""
    return " ".join(re.findall(r"\w+", normalize(text).lower()))


_spoken: dict[int, dict[str, str]] = {}


def SPOKEN(texts: dict[str, dict[int, str]]) -> dict[str, str]:
    if id(texts) not in _spoken:
        _spoken[id(texts)] = {
            v: f" {words(' '.join(b[k] for k in sorted(b)))} " for v, b in texts.items()
        }
    return _spoken[id(texts)]


def frequency(entry: dict, texts: dict[str, dict[int, str]]) -> dict:
    """How often the entry's phrases are said, or how many videos it cites when it has none."""
    spoken = SPOKEN(texts)
    if not entry["phrases"]:
        return {"videos": len({s["video_id"] for s in entry["sources"]}), "of": len(spoken)}
    total = sum(len(t.split()) for t in spoken.values())
    each, seen = {}, set()
    for phrase in dict.fromkeys(entry["phrases"]):
        said = {v: len(re.findall(rf"(?= {re.escape(words(phrase))} )", t)) for v, t in spoken.items()}
        each[phrase] = {
            "per_10000_words": round(1e4 * sum(said.values()) / total, 1),
            "videos": sum(n > 0 for n in said.values()),
        }
        seen |= {v for v, n in said.items() if n}
    # "của mình" is already counted under "mình" when an entry lists both
    whole = {p: f" {words(p)} " for p in each}
    counted = [p for p in each if not any(whole[q] != whole[p] and whole[q] in whole[p] for q in each)]
    return {
        "per_10000_words": round(sum(each[p]["per_10000_words"] for p in counted), 1),
        "videos": len(seen),
        "of": len(spoken),
        "phrases": each,
    }


def entry_problem(entry: object, texts: dict[str, dict[int, str]]) -> str | None:
    """The first reason the entry fails, or None."""
    if not isinstance(entry, dict):
        return "not an object"
    if entry.get("aspect") not in ASPECTS:
        return "aspect"
    if not isinstance(entry.get("statement"), str) or not entry["statement"].strip():
        return "statement"
    excerpt = entry.get("excerpt")
    if not isinstance(excerpt, str) or not normalize(excerpt):
        return "excerpt missing"
    if len(excerpt) > EXCERPT_CHARS:
        return "excerpt too long"
    sources = entry.get("sources")
    if not isinstance(sources, list) or not sources:
        return "sources"
    for source in sources:
        if not isinstance(source, dict) or source.get("video_id") not in texts:
            return "source video"
        if source.get("block_start") not in texts[source["video_id"]]:
            return "source block"
    first = sources[0]
    if normalize(excerpt) not in texts[first["video_id"]][first["block_start"]]:
        return "excerpt not in block"
    phrases = entry.get("phrases")
    if not isinstance(phrases, list) or not all(isinstance(p, str) and words(p) for p in phrases):
        return "phrases"
    if any(not any(f" {words(p)} " in spoken for spoken in SPOKEN(texts).values()) for p in phrases):
        return "phrase never said"
    return None


def summary_problems(summaries: object) -> list[str]:
    if not isinstance(summaries, dict):
        return ["summaries.json is not an object"]
    problems = []
    for aspect in ASPECTS:
        text = summaries.get(aspect)
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{aspect}: missing")
        elif len(text.split()) > SUMMARY_WORDS:
            problems.append(f"{aspect}: {len(text.split())} words, over {SUMMARY_WORDS}")
    return problems


def coverage(read: object, texts: dict[str, dict[int, str]], durations: dict[str, int]) -> dict:
    total = sum(durations.values())
    seconds = 0
    videos = 0
    if isinstance(read, dict):
        for video_id, starts in read.items():
            if video_id not in texts or not isinstance(starts, list):
                continue
            ordered = sorted(texts[video_id])
            ends = dict(zip(ordered, ordered[1:] + [max(durations[video_id], ordered[-1])]))
            counted = {s for s in starts if s in ends}
            if counted:
                videos += 1
                seconds += sum(ends[s] - s for s in counted)
    return {
        "videos_read": videos,
        "videos_total": len(texts),
        "hours_read": round(seconds / 3600, 2),
        "hours_total": round(total / 3600, 2),
    }


def check(folder: Path) -> dict:
    texts, durations = load_input(folder)
    out = folder / "output"
    kept, dropped = [], Counter()
    lines = (
        (out / "entries.jsonl").read_text().splitlines() if (out / "entries.jsonl").exists() else []
    )
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        problem = entry_problem(entry, texts)
        if problem:
            dropped[problem] += 1
        else:
            kept.append({**entry, "line": number})
    try:
        read = json.loads((out / "coverage.json").read_text())
    except (OSError, ValueError):
        read = None
    problems = []
    return {
        "entries_kept": len(kept),
        "entries_dropped": dict(dropped),
        "entries_per_aspect": dict(Counter(e["aspect"] for e in kept)),
        "summary_problems": problems,
        "refused": bool(problems),
        "coverage": coverage(read, texts, durations),
        "kept": kept,
    }


def main() -> None:
    report = check(Path.cwd())
    kept = report.pop("kept")
    texts, _ = load_input(Path.cwd())
    path = Path.cwd() / "output" / "entries.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    kept_lines = {e["line"] for e in kept}
    for number, line in enumerate(lines, 1):
        if line.strip() and number not in kept_lines:
            try:
                problem = entry_problem(json.loads(line), texts)
            except ValueError:
                problem = "not JSON"
            print(f"entries.jsonl line {number}: {problem}")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(1 if report["refused"] else 0)


if __name__ == "__main__":
    main()
