"""The four comparisons, current (profiles2/) and rebuilt (profiles3/) profiles: gpt-6-luna high, v2's judge.

python v4/run.py run      (OpenAI key on stdin; run from backend/)
python v4/run.py report
The request is the one v2/run.py sends. v2 already judged the real lecturer against no profile and the current
profiles with it, so only the rebuilt profiles' answers (v3/rebuilt-*) are judged here.
"""
import asyncio
import importlib.util
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V2, V3 = module("v2run", ROOT / "v2/run.py"), module("v3run", ROOT / "v3/run.py")


def where(name, g, i, order):
    folder = HERE / name if "rebuilt" in name else ROOT / "v2" / name.replace("current", "new")
    return folder / f"{g}-{i}-judge-{order}.json"


async def run():
    from openai import AsyncOpenAI

    seen = {g: "\n\n".join(f"Transcript {n}:\n{t}" for n, t in enumerate(r["transcripts"], 1)) for g, r in V2.GROUPS.items()}
    limit = asyncio.Semaphore(96)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=10) as client:

        async def judge(name, g, i, order):
            path = where(name, g, i, order)
            if path.exists():
                return
            pair = [V3.text(k, g, i) for k in V3.PAIRS[name]]
            data = dict(question=V2.GROUPS[g]["items"][i]["question"], A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=V2.MODEL, reasoning={"effort": "high"}, instructions=V2.PROMPT, store=False, text_format=V2.Verdict,
                    input=f"{seen[g]}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            V2.save(path, dict(res.output_parsed.model_dump(), first="AB"[order], usage=res.usage.model_dump()))

        todo = [j for j in V3.jobs() if "rebuilt" in j[0]]
        bad = [f"{type(e).__name__} {str(e)[:150]}" for e in await asyncio.gather(*(judge(*j) for j in todo), return_exceptions=True) if e]
        print(V2.MODEL, "judgments", len(todo), "failed", len(bad), Counter(bad).most_common(3))


def report():
    total = 0
    for name in V3.PAIRS:
        points, winners, second = defaultdict(list), Counter(), []
        for n, g, i, order in V3.jobs():
            if n == name:
                j = json.loads(where(n, g, i, order).read_text())
                assert j["first"] == "AB"[order]
                total += V2.cost(j["usage"]) if "rebuilt" in name else 0
                winners[j["winner"]] += 1
                second.append(j["winner"] == "B")
                points[g, i].append(0.5 if j["winner"] == "tie" else float(j["winner"] == j["first"]))
        for part in ("all", "CS116", "CS431", "IT001", *V2.M.ASPECTS):
            clusters = defaultdict(list)
            for (g, i), p in points.items():
                if part in ("all", V2.GROUPS[g]["course"], V2.GROUPS[g]["items"][i]["type"]):
                    clusters[g].append(S.mean(p))
            if clusters:
                x = [s for v in clusters.values() for s in v]
                lo, hi = V2.ci(clusters.values())
                print(f"{name:24} {part:22} n={len(x):3} {S.mean(x):.3f} ({lo:.3f}-{hi:.3f}) won both {x.count(1)} changed with order {sum(0 < s < 1 for s in x)} lost both {x.count(0)}" + (f" | {dict(winners)} picked second {S.mean(second):.2f}" if part == "all" else ""))
        print()
    print(f"cost of the new judgments ${total:.2f}")


if __name__ == "__main__":
    for d in V3.PAIRS:
        if "rebuilt" in d:
            (HERE / d).mkdir(exist_ok=True)
    asyncio.run(run()) if sys.argv[1] == "run" else report()
