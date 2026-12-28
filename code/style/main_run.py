"""Main run: Tutor 1 (lecturer profile) against Tutor 2 (no profile) on the judge check's questions.

python main_run.py [main|swap|it001] [number of questions]   (OpenAI key on stdin)
swap gives CS116 and CS431 each other's profile; it001 gives both the IT001 profile.
Tutor 2's answers, the questions and the judge's transcripts come from full/.
"""
import asyncio
import json
import random
import sys
from pathlib import Path

from openai import AsyncOpenAI

from check import JUDGE, MODEL, REQUEST, Verdict, save

HERE = Path(__file__).resolve().parent
ASPECTS = ("communication", "terminology", "way_of_explaining", "examples_and_analogies", "emphasis")
TUTOR = """You are a focused tutor for UIT students. Explain in a supportive, direct teaching style. Reply in the language of the student's own words in their latest message."""
STYLE = """

## Lecturer style
These describe how the lecturer of each class teaches. Follow them when explaining that class's material.

### {course}
{summaries}

When explaining a topic, call read_lecturer_style if examples of how the lecturer teaches it would help."""
TOOL = dict(
    type="function",
    name="read_lecturer_style",
    description="Read how this class's lecturer teaches: habits seen in the lecture videos, each an instruction with the lecturer's own words. Most seen first. `more` counts the entries after this page.",
    strict=False,
    parameters=dict(
        type="object",
        properties=dict(
            class_code=dict(type="string", description="A class code of this conversation"),
            aspect=dict(anyOf=[dict(type="string", enum=list(ASPECTS)), dict(type="null")], default=None, description="Only this aspect"),
            limit=dict(type="integer", default=5, minimum=1, maximum=30, description="Habits per page"),
            offset=dict(type="integer", default=0, minimum=0, description="Habits to skip; page on while `more` > 0"),
        ),
        required=["class_code"],
    ),
)
CALLS = 3
PROFILE_OF = dict(
    main=dict(CS116="CS116", CS431="CS431", IT001="IT001"),
    swap=dict(CS116="CS431", CS431="CS116"),
    it001=dict(CS116="IT001", CS431="IT001"),
)


def read_style(entries, course, args):
    if args.get("class_code") != course:
        return dict(error=f"class_code must be {course}")
    aspect, size, offset = args.get("aspect"), min(max(int(args.get("limit") or 5), 1), 30), max(int(args.get("offset") or 0), 0)
    found = sorted((e for e in entries if aspect in (None, e["aspect"])), key=lambda e: -len(e["sources"]))
    page = [{k: e[k] for k in ("aspect", "statement", "excerpt")} for e in found[offset : offset + size]]
    return dict(matches=len(found), entries=page, more=max(0, len(found) - offset - size))


async def main():
    mode = sys.argv[1]
    out = HERE / mode
    out.mkdir(exist_ok=True)
    profiles = {}
    for course, source in PROFILE_OF[mode].items():
        folder = HERE / "profiles" / source / "output"
        summaries = json.loads((folder / "summaries.verified.json").read_text())
        entries = [json.loads(x) for x in (folder / "verified.jsonl").read_text().splitlines() if x.strip()]
        text = "\n".join(f"{a}: {summaries[a]}" for a in ASPECTS)
        profiles[course] = (TUTOR + STYLE.format(course=course, summaries=text), entries)
    rows = [json.loads(f.read_text()) for f in sorted((HERE / "full").glob("*-questions.json"))]
    samples = [(r, i) for r in rows if r["course"] in profiles for i in range(len(r["items"]))]
    if len(sys.argv) > 2:
        samples = random.Random(2026).sample(samples, int(sys.argv[2]))
    limit = asyncio.Semaphore(48)

    async with AsyncOpenAI(api_key=sys.stdin.readline().strip(), max_retries=5) as client:

        async def tutor1(row, item):
            system, entries = profiles[row["course"]]
            chat = [dict(role="user", content=REQUEST.format(question=item["question"], words=item["words"]))]
            usage, reads = [], []
            for turn in range(CALLS):
                last = turn == CALLS - 1 or len(reads) >= CALLS
                async with limit:
                    res = await client.responses.create(
                        model=MODEL, reasoning={"effort": "medium"}, instructions=system, input=chat, tools=[TOOL],
                        tool_choice="none" if last else "auto", include=["reasoning.encrypted_content"], store=False,
                    )
                usage.append(res.usage.model_dump())
                calls = [o for o in res.output if o.type == "function_call"]
                if not calls:
                    return dict(text=res.output_text, words=len(res.output_text.split()), reads=reads, usage=usage)
                chat += [o.model_dump(exclude_none=True) for o in res.output]
                for c in calls:
                    if len(reads) >= CALLS:
                        result = dict(error="No more lookups in this turn; answer now.")
                    else:
                        args = json.loads(c.arguments)
                        result = read_style(entries, row["course"], args)
                        reads.append(dict(args=args, returned=len(result.get("entries", []))))
                    chat.append(dict(type="function_call_output", call_id=c.call_id, output=json.dumps(result, ensure_ascii=False)))
            raise RuntimeError("no answer")

        async def one(row, i):
            item, name = row["items"][i], f"{row['video']}-{i}"
            path = out / f"{name}-tutor1.json"
            if not path.exists():
                save(path, await tutor1(row, item))
            pair = [json.loads(path.read_text())["text"], json.loads((HERE / "full" / f"{name}-tutor2.json").read_text())["text"]]
            assert all(pair)

            async def judge(order):
                path = out / f"{name}-judge-{order}.json"
                if path.exists():
                    return
                data = dict(question=item["question"], A=pair[order], B=pair[1 - order])
                async with limit:
                    res = await client.responses.parse(
                        model=MODEL, reasoning={"effort": "high"}, instructions=JUDGE, store=False, text_format=Verdict,
                        input=f"Transcript:\n{row['reference']}\n\n{json.dumps(data, ensure_ascii=False)}",
                    )
                save(path, dict(res.output_parsed.model_dump(), course=row["course"], tutor1="AB"[order], usage=res.usage.model_dump()))

            await asyncio.gather(judge(0), judge(1))

        done = await asyncio.gather(*(one(*s) for s in samples), return_exceptions=True)
        for (r, i), e in zip(samples, done):
            if isinstance(e, Exception):
                print("failed", r["video"], i, type(e).__name__, str(e)[:200])
        print("done", sum(e is None for e in done), "of", len(done))


if __name__ == "__main__":
    asyncio.run(main())
