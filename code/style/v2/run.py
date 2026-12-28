"""Old and new profiles on the 136 new questions (v2/questions/).

python v2/run.py run      (OpenAI key on stdin; run from backend/)
python v2/run.py report
The Tutor's prompt and tool are the same for both; only the profiles differ. The judge sees every transcript of the
question's group, with all eight lecturer passages taken out.
"""
import asyncio
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import main_run as M  # noqa: E402
import run2  # noqa: E402
from check import JUDGE, MODEL, REQUEST, TUTOR, Verdict, save  # noqa: E402
from main_report import ci  # noqa: E402
from rejudge import OLD  # noqa: E402
from report import cost  # noqa: E402

NEW = "The user message holds transcripts of several lecture videos by the same lecturer, with some passages taken out and marked [...], then a student's question and two spoken explanations of it, A and B."
PROMPT = JUDGE.replace(OLD, NEW).replace("the lecturer of the transcript.", "the lecturer of the transcripts.")
assert NEW in PROMPT and "lecturer of the transcripts." in PROMPT
GROUPS = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "questions").glob("*.json"))}
PAIRS = {"lecturer-vs-none": ("lecturer", "none")}
for age in ("old", "new"):
    PAIRS |= {
        f"lecturer-vs-{age}-own": ("lecturer", f"{age}-main"),
        f"{age}-own-vs-none": (f"{age}-main", "none"),
        f"{age}-swap-vs-none": (f"{age}-swap", "none"),
        f"{age}-it001-vs-none": (f"{age}-it001", "none"),
        f"{age}-own-vs-it001": (f"{age}-main", f"{age}-it001"),
    }


def used(kinds, course):
    return course != "IT001" or not any(k.endswith(("swap", "it001")) for k in kinds)


def jobs():
    for name, pair in PAIRS.items():
        for g, r in GROUPS.items():
            if used(pair, r["course"]):
                for i in range(len(r["items"])):
                    for order in (0, 1):
                        yield name, g, i, order


def load(age, course, source):
    folder = ROOT / ("profiles" if age == "old" else "profiles2") / source / "output"
    summaries = json.loads((folder / "summaries.verified.json").read_text())
    text = "\n".join(f"{a}: {summaries[a]}" for a in M.ASPECTS)
    entries = [json.loads(x) for x in (folder / "verified.jsonl").read_text().splitlines() if x.strip()]
    return TUTOR + M.STYLE.format(course=course, summaries=text), entries, M.read_style if age == "old" else run2.style


def text(kind, g, i):
    if kind == "lecturer":
        return GROUPS[g]["items"][i]["passage"]
    return json.loads((HERE / kind / f"{g}-{i}.json").read_text())["text"]


async def run():
    from openai import AsyncOpenAI

    seen = {g: "\n\n".join(f"Transcript {n}:\n{t}" for n, t in enumerate(r["transcripts"], 1)) for g, r in GROUPS.items()}
    limit = asyncio.Semaphore(96)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=10) as client:

        async def answer(kind, g, i):
            path = HERE / kind / f"{g}-{i}.json"
            if path.exists():
                return
            course, item = GROUPS[g]["course"], GROUPS[g]["items"][i]
            chat, usage, reads = [dict(role="user", content=REQUEST.format(question=item["question"], words=item["words"]))], [], []
            if kind == "none":
                system, tools = TUTOR, {}
            else:
                age, mode = kind.split("-")
                system, entries, read = load(age, course, M.PROFILE_OF[mode][course])
                tools = dict(tools=[M.TOOL], include=["reasoning.encrypted_content"])
            for turn in range(M.CALLS):
                if tools:
                    tools["tool_choice"] = "none" if turn == M.CALLS - 1 or len(reads) >= M.CALLS else "auto"
                async with limit:
                    res = await client.responses.create(model=MODEL, reasoning={"effort": "medium"}, instructions=system, input=chat, store=False, **tools)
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
                        result = read(entries, course, args)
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

        todo = {(k, g, i) for n, g, i, _ in jobs() for k in PAIRS[n] if k != "lecturer"}
        if failures("answers", await asyncio.gather(*(answer(*t) for t in sorted(todo)), return_exceptions=True)):
            return
        failures("judgments", await asyncio.gather(*(judge(*j) for j in jobs()), return_exceptions=True))


def report():
    total, reads = 0, defaultdict(Counter)
    for kind in sorted({k for p in PAIRS.values() for k in p} - {"lecturer"}):
        for f in (HERE / kind).glob("*.json"):
            t = json.loads(f.read_text())
            total += sum(map(cost, t["usage"]))
            reads[kind].update([str(r["args"].get("aspect")) for r in t["reads"]] or ["no lookup"])
    for name in PAIRS:
        points, firsts = defaultdict(list), []
        for n, g, i, order in jobs():
            if n == name:
                j = json.loads((HERE / name / f"{g}-{i}-judge-{order}.json").read_text())
                total += cost(j["usage"])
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
                print(f"{name:22} {part:22} n={len(x):3} {S.mean(x):.3f} ({lo:.3f}-{hi:.3f}) both {x.count(1)} split {sum(0 < s < 1 for s in x)} lost {x.count(0)}" + (f" | picked A {S.mean(firsts):.2f}" if part == "all" else ""))
        print()
    for k, c in reads.items():
        print(k, dict(c))
    print(f"cost ${total:.2f}")


if __name__ == "__main__":
    for d in [*PAIRS, *(k for p in PAIRS.values() for k in p)]:
        if d != "lecturer":
            (HERE / d).mkdir(exist_ok=True)
    asyncio.run(run()) if sys.argv[1] == "run" else report()
