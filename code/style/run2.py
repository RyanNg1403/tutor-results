"""Rerun the 136 test questions with the new profiles (profiles2/), judged with four transcripts.

python run2.py run      (OpenAI key on stdin)
python run2.py report
Same questions, no-profile answers, Tutor prompt, tool and judge as before. Only the profiles differ.
"""
import asyncio
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

import main_run as M
import rejudge as R
from check import MODEL, REQUEST, Verdict, save
from main_report import ci
from report import cost

HERE = Path(__file__).resolve().parent
OUT = HERE / "new"
KINDS = ("main", "swap", "it001")


def style(entries, course, args):
    """The old tool, except that entries come most frequent first (the order of verified.jsonl)."""
    if args.get("class_code") != course:
        return dict(error=f"class_code must be {course}")
    aspect, size, offset = args.get("aspect"), min(max(int(args.get("limit") or 5), 1), 30), max(int(args.get("offset") or 0), 0)
    found = [e for e in entries if aspect in (None, e["aspect"])]
    page = [{k: e[k] for k in ("aspect", "statement", "excerpt")} for e in found[offset : offset + size]]
    return dict(matches=len(found), entries=page, more=max(0, len(found) - offset - size))


def profile(course, source):
    folder = HERE / "profiles2" / source / "output"
    summaries = json.loads((folder / "summaries.verified.json").read_text())
    text = "\n".join(f"{a}: {summaries[a]}" for a in M.ASPECTS)
    return M.TUTOR + M.STYLE.format(course=course, summaries=text), [json.loads(x) for x in (folder / "verified.jsonl").read_text().splitlines() if x.strip()]


def path_of(kind, video, i):
    return OUT / kind / f"{video}-{i}-tutor1.json"


def text(kind, video, i):
    return json.loads(path_of(kind, video, i).read_text())["text"] if kind in KINDS else R.text(kind, video, i)


async def run():
    from openai import AsyncOpenAI

    chosen = json.loads((HERE / "context3/others.json").read_text())
    assert chosen == R.others()
    seen = {}
    for v, row in R.ROWS.items():
        parts = [R.spoken(row["course"], x) for x in chosen[v]] + [row["reference"]]
        seen[v] = "\n\n".join(f"Transcript {n}:\n{p}" for n, p in enumerate(parts, 1))
    limit = asyncio.Semaphore(64)
    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=8) as client:

        async def answer(kind, video, i):
            path = path_of(kind, video, i)
            if path.exists():
                return
            row = R.ROWS[video]
            system, entries = profile(row["course"], M.PROFILE_OF[kind][row["course"]])
            item = row["items"][i]
            chat, usage, reads = [dict(role="user", content=REQUEST.format(question=item["question"], words=item["words"]))], [], []
            for turn in range(M.CALLS):
                last = turn == M.CALLS - 1 or len(reads) >= M.CALLS
                async with limit:
                    res = await client.responses.create(
                        model=MODEL, reasoning={"effort": "medium"}, instructions=system, input=chat, tools=[M.TOOL],
                        tool_choice="none" if last else "auto", include=["reasoning.encrypted_content"], store=False,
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
                        result = style(entries, row["course"], args)
                        reads.append(dict(args=args, returned=len(result.get("entries", []))))
                    chat.append(dict(type="function_call_output", call_id=c.call_id, output=json.dumps(result, ensure_ascii=False)))
            raise RuntimeError("no answer")

        async def judge(name, video, i, order):
            path = OUT / name / f"{video}-{i}-judge-{order}.json"
            if path.exists():
                return
            pair = [text(k, video, i) for k in R.PAIRS[name]]
            data = dict(question=R.ROWS[video]["items"][i]["question"], A=pair[order], B=pair[1 - order])
            async with limit:
                res = await client.responses.parse(
                    model=MODEL, reasoning={"effort": "high"}, instructions=R.PROMPT, store=False, text_format=Verdict,
                    input=f"{seen[video]}\n\n{json.dumps(data, ensure_ascii=False)}",
                )
            save(path, dict(res.output_parsed.model_dump(), first="AB"[order], usage=res.usage.model_dump()))

        def failures(label, done):
            bad = [f"{type(e).__name__} {str(e)[:150]}" for e in done if e]
            print(label, "failed", len(bad), "of", len(done), Counter(bad).most_common(3), flush=True)
            return bad

        todo = [(k, v, i) for k in KINDS for v, r in R.ROWS.items() if r["course"] in M.PROFILE_OF[k] for i in range(len(r["items"]))]
        if failures("answers", await asyncio.gather(*(answer(*t) for t in todo), return_exceptions=True)):
            return
        failures("judgments", await asyncio.gather(*(judge(*j) for j in R.jobs() if j[0] != "lecturer-vs-none"), return_exceptions=True))


def report():
    total, calls = 0, Counter()
    for f in OUT.glob("*/*-tutor1.json"):
        t = json.loads(f.read_text())
        total += sum(map(cost, t["usage"]))
        calls[f.parent.name, len(t["reads"])] += 1
    for name in R.PAIRS:
        if name == "lecturer-vs-none":
            continue
        for label, root in (("old", HERE / "context3"), ("new", OUT)):
            points, firsts = defaultdict(list), []
            for n, video, i, order in R.jobs():
                if n == name:
                    j = json.loads((root / name / f"{video}-{i}-judge-{order}.json").read_text())
                    total += cost(j["usage"]) if label == "new" else 0
                    points[video, i].append(0.5 if j["winner"] == "tie" else float(j["winner"] == j["first"]))
                    firsts.append(j["winner"] == "A")
            for course in ("CS116", "CS431", "IT001", "all"):
                videos = defaultdict(list)
                for (video, _), p in points.items():
                    if course in ("all", R.ROWS[video]["course"]):
                        videos[video].append(S.mean(p))
                if videos:
                    x = [s for v in videos.values() for s in v]
                    lo, hi = ci(videos.values())
                    print(f"{name:16} {label} {course:6} n={len(x):3} score {S.mean(x):.3f} ({lo:.3f}-{hi:.3f}) both {x.count(1)} split {sum(0 < s < 1 for s in x)} lost {x.count(0)}" + (f" | picked A {S.mean(firsts):.2f}" if course == "all" else ""))
        print()
    print("tool calls per answer", dict(sorted(calls.items())), f"cost ${total:.2f}")


if __name__ == "__main__":
    for d in [*KINDS, *R.PAIRS]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    asyncio.run(run()) if sys.argv[1] == "run" else report()
