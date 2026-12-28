# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=2", "pydantic>=2"]
# ///
"""Ask the models again. Needs an OpenAI API key and is billed to it.

    export OPENAI_API_KEY=...
    uv run rerun.py rag --limit 10      traditional RAG: send the saved prompts again and score the new answers
    uv run rerun.py style --limit 10    lecturer style: new answers and new judgments

Without --limit, `rag` runs 500 samples and `style` 136 questions. Results go to rerun/; a stopped run continues
where it left off. The model is not deterministic, so new scores will be close to the saved ones, not equal.
"""
import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Literal

from openai import AsyncOpenAI
from pydantic import BaseModel

import reproduce

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code/style"))
import main_run as M  # noqa: E402
from check import JUDGE, MODEL, REQUEST, TUTOR  # noqa: E402

ONE = "The user message holds the transcript of one lecture video, with some passages taken out and marked [...], then a student's question and two spoken explanations of it, A and B."
SEVERAL = "The user message holds transcripts of several lecture videos by the same lecturer, with some passages taken out and marked [...], then a student's question and two spoken explanations of it, A and B."
PROMPT = JUDGE.replace(ONE, SEVERAL).replace("the lecturer of the transcript.", "the lecturer of the transcripts.")
assert SEVERAL in PROMPT and "lecturer of the transcripts." in PROMPT


class Verdict(BaseModel):
    reason: str
    winner: Literal["A", "B", "tie"]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


async def gather(work, label):
    done = await asyncio.gather(*work, return_exceptions=True)
    bad = [e for e in done if isinstance(e, Exception)]
    print(f"{label}: {len(done) - len(bad)} done, {len(bad)} failed", *{f"{type(e).__name__}: {e}"[:200] for e in bad}, sep="\n  ")
    if bad:
        sys.exit("Run the same command again to retry the failed ones.")


def finished(res):
    """A cut-off response must not be saved, so that the next run asks again."""
    if res.status != "completed":
        raise RuntimeError(f"response {res.status}")
    return res


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def block(part):
    if part["type"] == "text":
        return {"type": "input_text", "text": part["text"]}
    image = base64.b64encode((HERE / part["image_url"]["url"]).read_bytes()).decode()
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + image, "detail": "auto"}


async def rag(client, limit, workers, search):
    reproduce.start()
    scorer, score = reproduce.STATE["scorer"], reproduce.STATE["score"]
    rows = [json.loads(x) for x in (HERE / "data/dataset/dataset.jsonl").read_text(encoding="utf-8").splitlines()][:limit]
    gate, out = asyncio.Semaphore(workers), HERE / "rerun" / f"rag-{search}"

    async def one(row):
        path = out / f"{row['id']}.json"
        if path.exists():
            return
        async with gate:
            log = reproduce.load(f"runs/rag-{search}/{row['id']}.json.gz")
            sent = []
            for step in log["steps"][:-1]:
                content = step["data"]["content"]
                parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
                sent.append({"role": {"human": "user"}.get(step["type"], step["type"]), "content": [block(p) for p in parts]})
            res = await client.responses.create(model=MODEL, reasoning={"effort": "medium"}, input=sent, store=False)
        if not finished(res).output_text.strip():
            raise RuntimeError("empty answer")
        reply = score.link_guard.expand_handles(res.output_text, log["link_handles"])
        save(path, {"id": row["id"], "reply": reply, "metrics": scorer.reply(row, reply), "saved": log["metrics"], "usage": res.usage.model_dump()})

    await gather([one(r) for r in rows], "answers")
    new = [json.loads((out / f"{r['id']}.json").read_text(encoding="utf-8")) for r in rows]
    for k in ("precision", "recall", "f1"):
        print(f"{k:10} new {100 * mean(r['metrics'][k] for r in new):5.1f}   saved {100 * mean(r['saved'][k] for r in new):5.1f}")


async def style(client, limit, workers):
    groups = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "style/questions").glob("*.json"))}
    items = [(g, i) for g, r in groups.items() for i in range(len(r["items"]))][:limit]
    gate, out = asyncio.Semaphore(workers), HERE / "rerun/style"

    def profile(kind, course):
        """The course's own profile, or that of the same lecturer's other course."""
        source = M.PROFILE_OF["main" if kind == "own" else "swap"][course]
        folder = HERE / "style/profiles/heldout" / source / "output"
        summaries = json.loads((folder / "summaries.verified.json").read_text(encoding="utf-8"))
        entries = [json.loads(x) for x in (folder / "verified.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        return TUTOR + M.STYLE.format(course=course, summaries="\n".join(f"{a}: {summaries[a]}" for a in M.ASPECTS)), entries

    def read(entries, course, args):
        if args.get("class_code") != course:
            return {"error": f"class_code must be {course}"}
        aspect, size, skip = args.get("aspect"), min(max(int(args.get("limit") or 5), 1), 30), max(int(args.get("offset") or 0), 0)
        found = [e for e in entries if aspect in (None, e["aspect"])]
        page = [{k: e[k] for k in ("aspect", "statement", "excerpt")} for e in found[skip : skip + size]]
        return {"matches": len(found), "entries": page, "more": max(0, len(found) - skip - size)}

    async def answer(kind, g, i):
        path = out / "answers" / kind / f"{g}-{i}.json"
        if path.exists():
            return
        course, item = groups[g]["course"], groups[g]["items"][i]
        chat = [{"role": "user", "content": REQUEST.format(question=item["question"], words=item["words"])}]
        system, entries, tools, reads, usage = TUTOR, [], {}, [], []
        if kind != "none":
            system, entries = profile(kind, course)
            tools = {"tools": [M.TOOL], "include": ["reasoning.encrypted_content"]}
        for turn in range(M.CALLS):
            if tools:
                tools["tool_choice"] = "none" if turn == M.CALLS - 1 or len(reads) >= M.CALLS else "auto"
            async with gate:
                res = await client.responses.create(model=MODEL, reasoning={"effort": "medium"}, instructions=system, input=chat, store=False, **tools)
            usage.append(finished(res).usage.model_dump())
            calls = [o for o in res.output if o.type == "function_call"]
            if not calls:
                if not res.output_text.strip():
                    raise RuntimeError("empty answer")
                save(path, {"text": res.output_text, "reads": reads, "usage": usage})
                return
            chat += [o.model_dump(exclude_none=True) for o in res.output]
            for c in calls:
                result = {"error": "No more lookups in this turn; answer now."}
                if len(reads) < M.CALLS:
                    args = json.loads(c.arguments)
                    result = read(entries, course, args)
                    reads.append({"args": args, "returned": len(result.get("entries", []))})
                chat.append({"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(result, ensure_ascii=False)})
        raise RuntimeError("no answer")

    def text(kind, g, i):
        if kind == "lecturer":
            return groups[g]["items"][i]["passage"]
        return json.loads((out / "answers" / kind / f"{g}-{i}.json").read_text(encoding="utf-8"))["text"]

    async def judge(kind, g, i, order):
        path = out / "judgments" / kind / f"{g}-{i}-judge-{order}.json"
        if path.exists():
            return
        pair = [text(kind, g, i), text("none", g, i)]
        seen = "\n\n".join(f"Transcript {n}:\n{t}" for n, t in enumerate(groups[g]["transcripts"], 1))
        data = {"question": groups[g]["items"][i]["question"], "A": pair[order], "B": pair[1 - order]}
        async with gate:
            res = await client.responses.parse(
                model=MODEL, reasoning={"effort": "high"}, instructions=PROMPT, store=False, text_format=Verdict,
                input=f"{seen}\n\n{json.dumps(data, ensure_ascii=False)}",
            )
        if finished(res).output_parsed is None:
            raise RuntimeError("no judgment")
        save(path, {**res.output_parsed.model_dump(), "first": "AB"[order], "usage": res.usage.model_dump()})

    # IT001 has another lecturer, so it has no "other course" comparison.
    use = {k: [(g, i) for g, i in items if k != "other-course" or groups[g]["course"] != "IT001"] for k in ("own", "other-course", "lecturer")}
    await gather([answer(k, g, i) for k in ("none", "own", "other-course") for g, i in use.get(k, items)], "answers")
    await gather([judge(k, g, i, o) for k in use for g, i in use[k] for o in (0, 1)], "judgments")
    for kind, chosen in use.items():
        if chosen:
            now, old = (
                mean(reproduce.point(j) for g, i in chosen for o in (0, 1) for j in [json.loads((base / kind / f"{g}-{i}-judge-{o}.json").read_text(encoding="utf-8"))])
                for base in (out / "judgments", HERE / "style/judgments")
            )
            print(f"{kind:13} new {100 * now:5.1f}   saved {100 * old:5.1f}")


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("rag", "style"))
    p.add_argument("--limit", type=positive, help="only the first N samples or questions")
    p.add_argument("--workers", type=positive, default=8, help="requests at the same time")
    p.add_argument("--search", choices=("nemotron", "qwen"), default="nemotron", help="whose saved search results `rag` sends")
    a = p.parse_args()
    async with AsyncOpenAI(max_retries=8) as client:
        await (rag(client, a.limit, a.workers, a.search) if a.what == "rag" else style(client, a.limit, a.workers))


if __name__ == "__main__":
    asyncio.run(main())
