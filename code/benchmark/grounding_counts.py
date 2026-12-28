#!/usr/bin/env python3
"""Aggregate saved citation and retrieval traces for section 5.1.5, without model calls."""

import json
from collections import Counter, defaultdict
from zipfile import ZipFile

from tests.tutor.rqa.grounding_score import ROOT, Scorer, citations, rows

SYSTEMS = ("traditional", "agentic", "qwen_traditional", "qwen_agentic", "tutor")
MATERIALS = ("slides", "notebooks", "videos")


def collect_links(row, scorer, data, answers, linked):
    """Only collect material IDs attached to the expected graded answer."""
    for answer in data:
        key = row["course_code"], row["student"], answer["question_id"]
        answer_id = scorer.answers.get(key)
        if answer_id in row["key"].get("graded_answers", []):
            answers.add(answer_id)
            for group in answer["material_references"]:
                linked.update(ref["reference_id"] for ref in group["references"])


def tutor_counts(row, result, scorer):
    """Count successful calls and follow the graded question's own references."""
    opened = set()
    read_links = set()
    linked = set()
    answers = set()
    calls = set()
    searched = set()
    previews = set()
    from_search = set()
    from_graph = set()
    answer_links = set()
    for step in result["steps"]:
        if step["type"] != "tool" or step["status"] != "success":
            continue
        calls.add(step["name"])
        data = step["fetch"]
        if step["name"] == "search_materials":
            searched.update(hit["reference_id"] for hit in data["hits"])
            previews.update(result["link_handles"][hit["link"]] for hit in data["hits"])
        if step["name"] == "read_reference" and (
            data.get("passages") or data.get("images")
        ):
            opened.add(data["reference_id"])
            address = result["link_handles"][data["link"]]
            read_links.add(address)
            if data["reference_id"] in searched:
                from_search.add(address)
            else:
                from_graph.add(address)
            if data["reference_id"] in linked:
                answer_links.add(address)
        if step["name"] == "read_graded_answers":
            collect_links(row, scorer, data, answers, linked)
    cited = [
        link
        for link in citations(result["reply"])
        if (location := scorer.location(row, link)) and location[0] in MATERIALS
    ]

    def matched(links):
        return sum(scorer.score(row, list(links))["hits"].values())

    confirmed = set(cited) & read_links
    return {
        "searched": int("search_materials" in calls),
        "unique_hits": len(searched),
        "hits_opened": len(searched & opened),
        "found_material": matched(read_links | previews),
        "opened_material": matched(read_links),
        "search_only_cited": matched(from_graph | (confirmed & from_search))
        - matched(from_graph),
        "read_and_cited": matched(confirmed),
        "cited_from_answer": matched(confirmed & answer_links),
        "cited_from_search": matched(confirmed & from_search),
        "extra_search": matched(confirmed) - matched(confirmed & from_graph),
        "material_citations": len(cited),
        "read_before_citing": sum(link in read_links for link in cited),
        "opened_answer": len(answers),
        "opened_link": int(bool(linked & opened)),
        "overview": int("class_overview" in calls),
        "details": int("topic_details" in calls),
        "opened_source": int(bool(opened)),
    }


def counts(row, system, docs, scorer):
    """Use the same ground-truth overlap rule for retrieved and cited items."""
    if system == "tutor":
        folder = "results-rules-search-bm25"
    elif system.startswith("qwen_"):
        folder = "results-rules-qwen"
        system = system.removeprefix("qwen_")
    else:
        folder = "results-rules-nemotron"
    path = ROOT / folder / f"{row['id']}-{system}.json"
    result = json.loads(path.read_text())
    links = list(citations(result["reply"]))
    scores = scorer.score(row, links)
    if scores != result["metrics"]:
        raise ValueError(path)
    values = Counter(instances=1, citations=len(links), f1_sum=scores["f1"])
    for field in ("hits", "total"):
        for kind, value in scores[field].items():
            values[f"{field}_{kind}"] += value
            if kind in MATERIALS:
                values[f"{field}_material"] += value
    for link in links:
        if not scorer.score(row, [link])["hits"]:
            values["unmatched"] += 1
            location = scorer.location(row, link)
            values["unmatched_" + (location[0] if location else "unknown")] += 1
    if system == "tutor":
        values.update(tutor_counts(row, result, scorer))
    else:
        searches = result["searches"]
        values["searches"] += len(searches)
        values["searched_answers"] += int(any(s["kind"] == "answers" for s in searches))
        indices = {i for search in searches for i in search["indices"]}
        found = scorer.score(row, [docs[i]["link"] for i in indices])["hits"]
        values["found_answers"] += found["answers"]
        values["found_material"] += sum(found[k] for k in MATERIALS)
        values["found_topics"] += found["topics"]
    return values


def main():
    """Summarise each type separately and group by the required evidence."""
    with ZipFile(ROOT / "corpus.zip") as archive:
        docs = json.loads(archive.read("docs.json"))
    scorer = Scorer(docs)
    summary = defaultdict(lambda: defaultdict(Counter))
    for row in rows("dataset.jsonl"):
        category = row["type"]
        for system in SYSTEMS:
            values = counts(row, system, docs, scorer)
            summary["overall"][system].update(values)
            summary[str(category)][system].update(values)
            if category != 1:
                summary["except_weakness"][system].update(values)
            if category in (2, 3, 6):
                summary["mistake"][system].update(values)
            if category in (7, 8):
                summary["material"][system].update(values)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
