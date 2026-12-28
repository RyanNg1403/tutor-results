"""Current (profiles2/) and rebuilt (profiles3/) profiles on the 136 questions of v2/questions/, with the new judge.

python v3/run.py run      (OpenAI key on stdin; run from backend/)
python v3/run.py answers  (only the rebuilt profiles' answers, no judging)
python v3/run.py report
The new judge lists what matches the lecturer and what does not, for both texts, before it picks. Its transcripts, the
Tutor's prompt, tool and questions are those of v2/run.py. Answers without a profile and with the current profiles
are the saved ones in v2/; only the rebuilt profiles' answers are new.
"""
import asyncio
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "v2")]
import main_run as M  # noqa: E402
import run2  # noqa: E402
from check import MODEL, REQUEST, TUTOR, save  # noqa: E402
from main_report import ci  # noqa: E402
from report import cost  # noqa: E402

V2 = ROOT / "v2"
LAST = "First give a brief concrete reason in English grounded in the texts, then pick A, B, or tie if neither is clearly closer."
STEPS = """Work in this order, in English, grounded in the texts:
1. a_matches: the teaching habits in A that the lecturer shows in the transcripts.
2. a_differs: the teaching habits in A that the lecturer does not show, and the lecturer's habits A lacks.
3. b_matches and b_differs: the same for B, with the same care.
4. reason: weigh the four lists against each other in one or two sentences.
5. winner: A, B, or tie if neither is clearly closer. The order of the two texts means nothing."""


class Verdict(BaseModel):
    a_matches: list[str]
    a_differs: list[str]
    b_matches: list[str]
    b_differs: list[str]
    reason: str
    winner: Literal["A", "B", "tie"]


def prompt():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2run", V2 / "run.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    assert old.PROMPT.count(LAST) == 1
    return old.PROMPT.replace(LAST, STEPS)


PROMPT = prompt()
GROUPS = {f.stem: json.loads(f.read_text()) for f in sorted((V2 / "questions").glob("*.json"))}
FOLDER = {"none": V2 / "none", "current-main": V2 / "new-main", "current-swap": V2 / "new-swap", "rebuilt-main": HERE / "rebuilt-main", "rebuilt-swap": HERE / "rebuilt-swap"}
PAIRS = {"lecturer-vs-none": ("lecturer", "none")}
for age in ("current", "rebuilt"):
    PAIRS |= {
        f"lecturer-vs-{age}-own": ("lecturer", f"{age}-main"),
        f"{age}-own-vs-none": (f"{age}-main", "none"),
        f"{age}-swap-vs-none": (f"{age}-swap", "none"),
    }


def jobs():
    for name, pair in PAIRS.items():
        for g, r in GROUPS.items():
            if r["course"] != "IT001" or not any(k.endswith("swap") for k in pair):
                for i in range(len(r["items"])):
                    for order in (0, 1):
                        yield name, g, i, order


def load(course, source):
    folder = ROOT / "profiles3" / source / "output"
    summaries = json.loads((folder / "summaries.verified.json").read_text())
    text = "\n".join(f"{a}: {summaries[a]}" for a in M.ASPECTS)
    entries = [json.loads(x) for x in (folder / "verified.jsonl").read_text().splitlines() if x.strip()]
    return TUTOR + M.STYLE.format(course=course, summaries=text), entries


def text(kind, g, i):
    if kind == "lecturer":
        return GROUPS[g]["items"][i]["passage"]
    return json.loads((FOLDER[kind] / f"{g}-{i}.json").read_text())["text"]


async def run():
    from openai import AsyncOpenAI

    seen = {g: "\n\n".join(f"Transcript {n}:\n{t}" for n, t in enumerate(r["transcripts"], 1)) for g, r in GROUPS.items()}
    limit = asyncio.Semaphore(96)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=10) as client:

        async def answer(kind, g, i):
            path = FOLDER[kind] / f"{g}-{i}.json"
            if path.exists():
                return
            course, item = GROUPS[g]["course"], GROUPS[g]["items"][i]
            chat, usage, reads = [dict(role="user", content=REQUEST.format(question=item["question"], words=item["words"]))], [], []
            system, entries = load(course, M.PROFILE_OF[kind.split("-")[1]][course])
            for turn in range(M.CALLS):
                last = turn == M.CALLS - 1 or len(reads) >= M.CALLS
                async with limit:
                    res = await client.responses.create(
                        model=MODEL, reasoning={"effort": "medium"}, instructions=system, input=chat, store=False, tools=[M.TOOL],
                        include=["reasoning.encrypted_content"], tool_choice="none" if last else "auto",
                    )
                usage.append(res.usage.model_dump())
                calls = [o for o in res.output if o.type == "function_call"]
                if not calls:
                    assert res.output_text
                    save(path, dict(text=res.output_text, words=len(res.output_text.split()), reads=reads, usage=usage))
                    return
                chat += [o.model_dump(exclude_none=True) for o in res.output]
                for c in calls:
                    if len(reads) >= M.CALLS:
                        result = dict(error="No more lookups in this turn; answer now.")
                    else:
                        args = json.loads(c.arguments)
                        result = run2.style(entries, course, args)
                        reads.append(dict(args=args, returned=len(result.get("entries", []))))
                    chat.append(dict(type="function_call_output", call_id=c.call_id, output=json.dumps(result, ensure_ascii=False)))
            raise RuntimeError("no answer")

        async def judge(name, g, i, order):
            path = HERE / name / f"{g}-{i}-judge-{order}.json"
            if path.exists():
                return
            pair = [text(k, g, i) for k in PAIRS[name]]
            data = dict(question=GROUPS[g]["items"][i]["question"], A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=MODEL, reasoning={"effort": "high"}, instructions=PROMPT, store=False, text_format=Verdict,
                    input=f"{seen[g]}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            save(path, dict(res.output_parsed.model_dump(), first="AB"[order], usage=res.usage.model_dump()))

        def failures(label, done):
            bad = [f"{type(e).__name__} {str(e)[:150]}" for e in done if e]
            print(label, "failed", len(bad), "of", len(done), Counter(bad).most_common(3), flush=True)
            return bad

        todo = sorted({(k, g, i) for n, g, i, _ in jobs() for k in PAIRS[n] if k.startswith("rebuilt")})
        if failures("answers", await asyncio.gather(*(answer(*t) for t in todo), return_exceptions=True)) or sys.argv[1] == "answers":
            return
        failures("judgments", await asyncio.gather(*(judge(*j) for j in jobs()), return_exceptions=True))


def report():
    total, reads, picks = 0, defaultdict(Counter), Counter()
    for kind in ("current-main", "current-swap", "rebuilt-main", "rebuilt-swap"):
        for f in FOLDER[kind].glob("*.json"):
            t = json.loads(f.read_text())
            total += sum(map(cost, t["usage"])) if kind.startswith("rebuilt") else 0
            reads[kind].update([str(r["args"].get("aspect")) for r in t["reads"]] or ["no lookup"])
    for name in PAIRS:
        points, firsts = defaultdict(list), []
        for n, g, i, order in jobs():
            if n == name:
                j = json.loads((HERE / name / f"{g}-{i}-judge-{order}.json").read_text())
                total += cost(j["usage"])
                picks[j["winner"]] += 1
                points[g, i].append(0.5 if j["winner"] == "tie" else float(j["winner"] == j["first"]))
                firsts.append(j["winner"] == "A")
        for part in ("all", "CS116", "CS431", "IT001", *M.ASPECTS):
            clusters = defaultdict(list)
            for (g, i), p in points.items():
                if part in ("all", GROUPS[g]["course"], GROUPS[g]["items"][i]["type"]):
                    clusters[g].append(S.mean(p))
            if clusters:
                x = [s for v in clusters.values() for s in v]
                lo, hi = ci(clusters.values())
                print(f"{name:24} {part:22} n={len(x):3} {S.mean(x):.3f} ({lo:.3f}-{hi:.3f}) both {x.count(1)} between {sum(0 < s < 1 for s in x)} lost {x.count(0)}" + (f" | picked A {S.mean(firsts):.2f}" if part == "all" else ""))
        print()
    for k, c in reads.items():
        print(k, dict(c))
    print("picks", dict(picks), f"cost ${total:.2f}")


if __name__ == "__main__":
    for d in [*PAIRS, "rebuilt-main", "rebuilt-swap"]:
        (HERE / d).mkdir(exist_ok=True)
    asyncio.run(run()) if sys.argv[1] in ("answers", "run") else report()
