"""Judge check on two real lecturers: can the judge tell whose passage it is?

python lecturers.py run      (OpenAI key on stdin)
python lecturers.py report
The judge sees four CS431 test transcripts, then a CS116 passage (same lecturer) and an IT001 passage
(another lecturer), both copied from the lectures, in both orders.
  all:    every CS116 passage with the unused IT001 passage closest in length. CS116 is closer to CS431 in topic.
  python: the four CS116 passages about Python, each with 12 IT001 passages closest in length, so both sides teach programming.
"""
import asyncio
import json
import random
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

from check import JUDGE, MODEL, Verdict, save
from rejudge import OLD, ROWS, SPLIT, spoken
from report import cost

HERE = Path(__file__).resolve().parent
OUT = HERE / "lecturers"
PYTHON = ("73c904d6", "d115824d")
NEW = "The user message holds transcripts of four lecture videos by the same lecturer, then two spoken explanations, A and B, each answering a different question."
PROMPT = JUDGE.replace(OLD, NEW).replace("the lecturer of the transcript.", "the lecturer of the transcripts.").replace("whether a text would fit one of the gaps, ", "")
assert "[...]" not in PROMPT and "gaps" not in PROMPT and NEW in PROMPT


def items(course):
    return [dict(id=f"{v}-{i}", video=v, **q) for v, r in ROWS.items() if r["course"] == course for i, q in enumerate(r["items"])]


def pairs():
    same, other = items("CS116"), items("IT001")
    left = list(other)
    for q in random.Random(2026).sample(same, len(same)):
        p = min(left, key=lambda p: (abs(p["words"] - q["words"]), p["id"]))
        left.remove(p)
        yield "all", q, p
    for q in same:
        if q["video"].startswith(PYTHON):
            for p in sorted(other, key=lambda p: (abs(p["words"] - q["words"]), p["id"]))[:12]:
                yield "python", q, p


async def run():
    from openai import AsyncOpenAI

    limit = asyncio.Semaphore(64)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=8) as client:

        async def judge(group, q, p, order):
            path = OUT / group / f"{q['id']}--{p['id']}-judge-{order}.json"
            if path.exists():
                return
            context = random.Random(f"2026-{q['id']}-{p['id']}").sample(SPLIT["CS431"]["test"], 4)
            seen = "\n\n".join(f"Transcript {n}:\n{spoken('CS431', v)}" for n, v in enumerate(context, 1))
            pair = [q["passage"], p["passage"]]
            data = dict(A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=MODEL, reasoning={"effort": "high"}, instructions=PROMPT, store=False, text_format=Verdict,
                    input=f"{seen}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            save(path, dict(res.output_parsed.model_dump(), right="AB"[order], usage=res.usage.model_dump()))

        done = await asyncio.gather(*(judge(*x, o) for x in pairs() for o in (0, 1)), return_exceptions=True)
    bad = [f"{type(e).__name__} {str(e)[:150]}" for e in done if e]
    print("failed", len(bad), "of", len(done), Counter(bad).most_common(3))


def report():
    total, rows = 0, defaultdict(list)
    for group, q, p in pairs():
        js = [json.loads((OUT / group / f"{q['id']}--{p['id']}-judge-{o}.json").read_text()) for o in (0, 1)]
        total += sum(cost(j["usage"]) for j in js)
        rows[group].append((q, p, js))
    for group, x in rows.items():
        right = [[j["winner"] == j["right"] for j in js] for *_, js in x]
        print(group, len(x), "pairs, judgments right", sum(map(sum, right)), "of", 2 * len(x), "both", sum(map(all, right)), "split", sum(any(r) and not all(r) for r in right), "both wrong", sum(not any(r) for r in right),
              "ties", sum(j["winner"] == "tie" for *_, js in x for j in js), "picked A", round(S.mean(j["winner"] == "A" for *_, js in x for j in js), 2),
              "word gap median", S.median(abs(q["words"] - p["words"]) for q, p, _ in x))
        if group == "python":
            for i in sorted({q["id"] for q, *_ in x}):
                r = [y for (q, *_), y in zip(x, right) if q["id"] == i]
                print("  ", i[:8], i[-1], sum(map(sum, r)), "of", 2 * len(r))
    for group, x in rows.items():
        wrong = [j["reason"] for *_, js in x for j in js if j["winner"] != j["right"]]
        ok = [j["reason"] for *_, js in x for j in js if j["winner"] == j["right"]]
        for label, r in (("WRONG", wrong), ("RIGHT", ok)):
            for reason in random.Random(1).sample(r, min(5, len(r))):
                print(group, label, reason)
    print(f"cost ${total:.2f}")


if __name__ == "__main__":
    for d in ("all", "python"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    asyncio.run(run()) if sys.argv[1] == "run" else report()
