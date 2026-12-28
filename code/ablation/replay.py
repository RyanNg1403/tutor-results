"""No model calls: sizes of the baseline's searches in the "full" version, and index coverage for "embedding"."""
import asyncio, json, sys
from collections import Counter, defaultdict
from statistics import mean, median
from types import SimpleNamespace
from uuid import UUID
from zipfile import ZipFile
from infrastructure.tutor.tool_factory import create_tutor_tools
from tests.tutor.rqa import grounding_ablation as ab, grounding_run as run
from tests.tutor.rqa.grounding_data import ROOT, rows

async def main():
    async with run.CopyReader(fetch_objects=False) as copy:
        await body(copy)

async def body(copy):
    calls = json.load(open("up/calls.json"))
    data = {r["id"]: r for r in rows("dataset.jsonl")}
    roster = run.actors()
    specs = ab.ablation_config("full").tool_specs
    async def knowledge(cls, row, **extra):
        actor = roster[row["student"], row["course_code"]]
        enrolled = {c.course_code: c.course_id for c in await copy.classes.get_student_classes(actor)}
        code = row["course_code"]
        return cls(actor=actor, course_ids_by_code={code: enrolled[code]}, progress=copy.progress,
                   object_storage=copy.objects, passages=copy.passages, language="vi", **extra)
    async def rank(*_): return []
    docs = json.loads(ZipFile(ROOT / "corpus.zip").read("docs.json"))
    for code in []:
        row = next(r for r in data.values() if r["course_code"] == code)
        k = await knowledge(ab.EmbeddingKnowledge, row, rank=rank)
        places, problems = Counter(), Counter()
        for ev in await k.revisions(code, all_versions=True):
            for s in ev.graph.sources:
                try:
                    seen = {(str(s.id), c.start) for c, _ in await k._material_rows(ev, s)}
                except Exception as e:
                    problems[type(e).__name__ + ": " + str(e)[:60]] += 1; continue
                for p in seen: places[p] = 1
        field = {"slides": "page", "notebooks": "number", "videos": "start"}
        want = [(d["source_id"], d[field[d["kind"]]]) for d in docs if d["course"] == code and d["kind"] in field]
        print("coverage", code, "indexed", len(want), "distinct", len(set(want)), "without a place", len(set(want) - set(places)), "places not indexed", len(set(places) - set(want)), dict(problems), flush=True)
    sizes, turns, errors, biggest = defaultdict(list), [], Counter(), Counter()
    for n, (id_, items) in enumerate(calls.items()):
        row = data[id_]
        k = await knowledge(ab.FullKnowledge, row)
        tools = {t.name: t for t in ab.ablation_tools("full", create_tutor_tools, SimpleNamespace(turn=SimpleNamespace(attachment_reader=None)), k, None, specs=specs)}
        total = 0
        for name, args in items:
            try:
                out = await tools[name].coroutine(**args)
            except (LookupError, ValueError) as e:
                errors[name, type(e).__name__, str(e)[:70]] += 1; continue
            size = len(out); sizes[name].append(size); total += size
        turns.append(total)
        if n % 50 == 49: print("replayed", n + 1, flush=True)
    for name, s in sizes.items():
        s.sort(); print(name, len(s), "median", median(s), "mean", round(mean(s)), "p90", s[int(.9*len(s))], "max", s[-1])
    turns.sort(); print("per sample", "median", median(turns), "p90", turns[450], "max", turns[-1])
    for limit in (750_000, 500_000): print("samples over", limit, "chars", sum(t > limit for t in turns))
    print(dict(errors))
asyncio.run(main())
