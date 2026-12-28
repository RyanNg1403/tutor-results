"""Judge the own-profile answers (main/) against the IT001-profile answers (it001/) directly.

python direct.py run   (OpenAI key on stdin)
python direct.py report
"""
import asyncio
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

from check import JUDGE, MODEL, Verdict, save
from main_report import ci
from report import cost

HERE = Path(__file__).resolve().parent
OUT = HERE / "direct"
NAMES = [f.name[: -len("-tutor1.json")] for f in sorted((HERE / "it001").glob("*-tutor1.json"))]


async def run():
    from openai import AsyncOpenAI

    OUT.mkdir(exist_ok=True)
    limit = asyncio.Semaphore(48)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=5) as client:

        async def judge(name, order):
            path = OUT / f"{name}-judge-{order}.json"
            if path.exists():
                return
            row = json.loads((HERE / "full" / f"{name[:-2]}-questions.json").read_text())
            pair = [json.loads((HERE / d / f"{name}-tutor1.json").read_text())["text"] for d in ("main", "it001")]
            assert all(pair) and row["course"] in ("CS116", "CS431")
            data = dict(question=row["items"][int(name[-1])]["question"], A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=MODEL, reasoning={"effort": "high"}, instructions=JUDGE, store=False, text_format=Verdict,
                    input=f"Transcript:\n{row['reference']}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            save(path, dict(res.output_parsed.model_dump(), course=row["course"], own="AB"[order], usage=res.usage.model_dump()))

        done = await asyncio.gather(*(judge(n, o) for n in NAMES for o in (0, 1)), return_exceptions=True)
        print("failed", [f"{type(e).__name__} {str(e)[:150]}" for e in done if e], "of", len(done))


def report():
    score, win, first, total = defaultdict(dict), Counter(), [], 0
    for n in NAMES:
        p = []
        for o in (0, 1):
            j = json.loads((OUT / f"{n}-judge-{o}.json").read_text())
            total += cost(j["usage"])
            p.append(0.5 if j["winner"] == "tie" else float(j["winner"] == j["own"]))
            win[p[-1]] += 1
            first.append(j["winner"] == "A")
        score[j["course"]].setdefault(n[:-2], []).append(S.mean(p))
    for c, d in [*score.items(), ("all", {v: s for d in score.values() for v, s in d.items()})]:
        x = [s for v in d.values() for s in v]
        lo, hi = ci(d.values())
        print(c, len(x), "questions, own-profile score", round(S.mean(x), 3), f"95% CI {lo:.3f}-{hi:.3f}", "both-win", x.count(1), "split", sum(0 < s < 1 for s in x), "both-lose", x.count(0))
    print("judgments", dict(win), "picked first", round(S.mean(first), 3), f"cost ${total:.3f}")


if __name__ == "__main__":
    asyncio.run(run()) if sys.argv[1] == "run" else report()
