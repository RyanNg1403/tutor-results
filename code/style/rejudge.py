"""Judge the existing answers again, showing three more full transcripts of the same course.

python rejudge.py run      (OpenAI key on stdin)
python rejudge.py report
The three are drawn from the course's test videos (never profile videos), leaving out any that
share a topic with the question's video. Both orders and all comparisons of a video see the same three.
"""
import asyncio
import json
import random
import re
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

from check import JUDGE, MODEL, STYLE, Verdict, save
from main_report import ci
from report import cost

HERE = Path(__file__).resolve().parent
OUT = HERE / "context3"
OLD = "The user message holds the transcript of one lecture video, with some passages taken out and marked [...], then a student's question and two spoken explanations of it, A and B."
NEW = "The user message holds transcripts of four lecture videos by the same lecturer, the last one with some passages taken out and marked [...], then a student's question and two spoken explanations of it, A and B."
assert JUDGE.count(OLD) == 1 and JUDGE.count("the lecturer of the transcript.") == 1
PROMPT = JUDGE.replace(OLD, NEW).replace("the lecturer of the transcript.", "the lecturer of the transcripts.")
SPLIT = json.loads((HERE / "split.json").read_text())
ROWS = {r["video"]: r for r in (json.loads(f.read_text()) for f in sorted((HERE / "full").glob("*-questions.json")))}
# comparison: (first text, second text); the score is the first one's
PAIRS = {
    "lecturer-vs-none": ("lecturer", "none"),
    "lecturer-vs-own": ("lecturer", "main"),
    "own-vs-none": ("main", "none"),
    "swap-vs-none": ("swap", "none"),
    "it001-vs-none": ("it001", "none"),
    "own-vs-it001": ("main", "it001"),
}


def others():
    chosen = {}
    for course in SPLIT:
        pairing = json.loads((STYLE / course / "input/pairing.json").read_text())
        topics = {v: {p["topic"] for p in pairing[v]} for v in SPLIT[course]["test"]}
        for video in SPLIT[course]["test"]:
            pool = [v for v in SPLIT[course]["test"] if v != video and not topics[v] & topics[video]]
            chosen[video] = random.Random(f"2026-{video}").sample(pool, 3)
            assert not set(chosen[video]) & set(SPLIT[course]["profile"])
    return chosen


def spoken(course, video):
    text = (STYLE / course / "input/transcripts" / f"{video}.txt").read_text()
    return re.sub(r"\n{2,}", "\n", re.sub(r"(?m)^\[\d+:\d+:\d+\]\s*$", "", text)).strip()


def text(kind, video, i):
    if kind == "lecturer":
        return ROWS[video]["items"][i]["passage"]
    path = HERE / "full" / f"{video}-{i}-tutor2.json" if kind == "none" else HERE / kind / f"{video}-{i}-tutor1.json"
    return json.loads(path.read_text())["text"]


def jobs():
    for name, pair in PAIRS.items():
        for video, row in ROWS.items():
            if row["course"] == "IT001" and {"swap", "it001"} & set(pair):
                continue
            for i in range(len(row["items"])):
                for order in (0, 1):
                    yield name, video, i, order


async def run():
    from openai import AsyncOpenAI

    chosen = others()
    save(OUT / "others.json", chosen)
    seen = {}
    for video, row in ROWS.items():
        parts = [spoken(row["course"], v) for v in chosen[video]] + [row["reference"]]
        seen[video] = "\n\n".join(f"Transcript {n}:\n{p}" for n, p in enumerate(parts, 1))
    limit = asyncio.Semaphore(64)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=8) as client:

        async def judge(name, video, i, order):
            path = OUT / name / f"{video}-{i}-judge-{order}.json"
            if path.exists():
                return
            pair = [text(k, video, i) for k in PAIRS[name]]
            assert all(pair)
            data = dict(question=ROWS[video]["items"][i]["question"], A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=MODEL, reasoning={"effort": "high"}, instructions=PROMPT, store=False, text_format=Verdict,
                    input=f"{seen[video]}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            save(path, dict(res.output_parsed.model_dump(), first="AB"[order], usage=res.usage.model_dump()))

        done = await asyncio.gather(*(judge(*j) for j in jobs()), return_exceptions=True)
    bad = [f"{type(e).__name__} {str(e)[:150]}" for e in done if e]
    print("failed", len(bad), "of", len(done), Counter(bad).most_common(3))


def old(name, video, i, order):
    folder, key = {
        "lecturer-vs-none": ("full", "lecturer"), "lecturer-vs-own": ("full-tutor1", "lecturer"), "own-vs-none": ("main", "tutor1"),
        "swap-vs-none": ("swap", "tutor1"), "it001-vs-none": ("it001", "tutor1"), "own-vs-it001": ("direct", "own"),
    }[name]
    j = json.loads((HERE / folder / f"{video}-{i}-judge-{order}.json").read_text())
    return j["winner"], j[key]


def report():
    total = 0
    for name in PAIRS:
        for label in ("1 video", "4 videos"):
            points, firsts = defaultdict(list), []
            for n, video, i, order in jobs():
                if n != name:
                    continue
                if label == "1 video":
                    winner, mine = old(name, video, i, order)
                else:
                    j = json.loads((OUT / name / f"{video}-{i}-judge-{order}.json").read_text())
                    winner, mine = j["winner"], j["first"]
                    total += cost(j["usage"])
                points[video, i].append(0.5 if winner == "tie" else float(winner == mine))
                firsts.append(winner == "A")
            for course in ("CS116", "CS431", "IT001", "all"):
                videos = defaultdict(list)
                for (video, _), p in points.items():
                    if course in ("all", ROWS[video]["course"]):
                        videos[video].append(S.mean(p))
                if not videos:
                    continue
                x = [s for v in videos.values() for s in v]
                lo, hi = ci(videos.values())
                print(f"{name:17} {label:9} {course:6} n={len(x):3} score {S.mean(x):.3f} ({lo:.3f}-{hi:.3f}) both {x.count(1)} split {sum(0 < s < 1 for s in x)} lost {x.count(0)}" + (f" | picked A {S.mean(firsts):.2f}" if course == "all" else ""))
        print()
    print(f"cost ${total:.2f}")


if __name__ == "__main__":
    for d in PAIRS:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    asyncio.run(run()) if sys.argv[1] == "run" else report()
