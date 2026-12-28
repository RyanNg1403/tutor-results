"""Score final-answer citations, or coverage of the raw top twenty without generation."""

import json
import re
from collections import Counter
from html import unescape
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from application.tutor import link_guard

if __package__:
    from .grounding_data import ROOT, rows
else:
    from grounding_data import ROOT, rows


def allowed(doc, row):
    return doc["course"] == row["course_code"] and (
        doc["kind"] != "answers" or doc["student"] == row["student"]
    )


# link_guard validates reference definitions, but only actual uses count as citations.
_REFERENCE = re.compile(r"(!?)\[([^\[\]\n]+)\](?:\[([^\[\]\n]*)\])?")


def _label(text):
    return " ".join(text.split()).casefold()


def citations(text):
    prose, _ = link_guard._masked(text)
    definitions = {}
    for m in link_guard._DEFINITION.finditer(prose):
        label = m[0].split("]", 1)[0].lstrip()[1:]
        definitions.setdefault(_label(label), link_guard.link_target(m[1]))
    prose = link_guard._DEFINITION.sub("", prose)
    for m in link_guard._LINK.finditer(prose):
        if not m[1]:
            yield unescape(link_guard.link_target(m[3]))
    prose = link_guard._LINK.sub(" ", prose)
    for m in _REFERENCE.finditer(prose):
        target = definitions.get(_label(m[3] or m[2]))
        if target and not m[1]:
            yield unescape(target)
    # Only the remaining autolinks are eligible. Avoid counting an inline URL twice.
    for pattern in (link_guard._ANGLE, link_guard._BARE):
        for m in pattern.finditer(prose):
            yield unescape(link_guard._bare(m[1])[0])
        prose = pattern.sub(" ", prose)


def _seconds(value):
    if value.isdecimal():
        return int(value)
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", value)
    if not match or not value:
        raise ValueError("Invalid video time")
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


class Scorer:
    def __init__(self, docs, classes=None):
        if classes is None:
            classes = json.loads((ROOT / "classes.json").read_text())
        self.refs = {
            (course, ref["id"]): ref
            for course, graph in classes.items()
            for ref in graph["references"]
        }
        self.cells = {}
        self.sources = {}
        self.videos = {}
        self.topics = set()
        self.answers = {}
        for d in docs:
            course = d["course"]
            if d["kind"] == "answers":
                # The indexed answer id identifies the latest attempt/question pair.
                key = course, d["student"], d["question"]
                if key in self.answers:
                    raise ValueError("Ambiguous latest graded answer")
                self.answers[key] = d["answer"]
            elif d["kind"] == "videos":
                self.videos[course, link_guard.youtube_video(d["link"])] = d["source_id"]
            else:
                cid, kind, item, query = link_guard.app_link(d["link"])
                if kind == "topics":
                    self.topics.add((course, cid, item))
                else:
                    self.sources[course, cid, item] = d["kind"], query["graph"], query["unit"]
                    if "cell" in d:
                        self.cells[item, d["cell"]] = d["number"]

    def _range(self, unit):
        sid = unit["source_id"]
        if unit.get("page_start") is not None:
            return (
                "slides",
                sid,
                unit["page_start"],
                (unit.get("page_end") or unit["page_start"]) + 1,
            )
        if unit.get("start_seconds") is not None:
            return "videos", sid, unit["start_seconds"], unit["end_seconds"]
        loc = unit["document_locator"]
        return (
            "notebooks",
            sid,
            self.cells[sid, loc["start_cell_id"]],
            self.cells[sid, loc["end_cell_id"]] + 1,
        )

    def targets(self, row):
        key = row["key"]
        for topic in key.get("topics", []):
            yield "topics", topic, 0, 1
        for answer in key.get("graded_answers", []):
            yield "answers", answer, 0, 1
        for p in key.get("passages", []):
            yield self._range(p["unit"])

    def location(self, row, link):
        """Return half-open intervals. An exam or file alone locates no specific evidence."""
        course = row["course_code"]
        try:
            if exam := link_guard.exam_link(link):
                code, kind, item = exam
                if code != course or kind != "question":
                    return None
                return "answers", self.answers[course, row["student"], item], 0, 1
            if app := link_guard.app_link(link):
                cid, kind, item, query = app
                index = course, cid, item
                if kind == "topics":
                    return ("topics", item, 0, 1) if index in self.topics else None
                collection, graph, unit = self.sources[index]
                if "ref" in query:
                    (ref_id,) = query["ref"]
                    ref = self.refs[course, ref_id]
                    if ref["source_id"] != item or query.get("topic", [ref["topic_id"]]) != [
                        ref["topic_id"]
                    ]:
                        return None
                    if not (ref.get("page_start") or ref.get("document_locator")):
                        return None
                    return self._range(ref)
                if query.get("graph") != graph or query.get("unit") != unit:
                    return None
                (first,) = query["start"]
                (last,) = query["end"]
                start, end = int(first), int(last)
                if 1 <= start <= end:
                    return collection, item, start, end + 1
            elif video := link_guard.youtube_video(link):
                sid = self.videos[course, video]
                parts = urlsplit(link)
                query = parse_qs(parts.query)
                times = (
                    query.get("t") or query.get("start") or parse_qs(parts.fragment).get("t", [])
                )
                (first,) = times
                start = _seconds(first)
                # An instant matches only ranges containing it, never the rest of the lecture.
                (last,) = query.get("end", [str(start + 1)])
                stop = _seconds(last)
                if start < stop:
                    return "videos", sid, start, stop
        except (KeyError, ValueError):
            # Malformed or out-of-scope citations still count in the precision denominator.
            return None
        return None

    def score(self, row, links):
        targets = list(self.targets(row))
        found = set()
        valid = 0
        for link in links:
            loc = self.location(row, link)
            if loc:
                hits = {
                    i
                    for i, t in enumerate(targets)
                    if t[:2] == loc[:2] and t[2] < loc[3] and loc[2] < t[3]
                }
                valid += bool(hits)
                found.update(hits)
        precision = valid / len(links) if links else 0
        recall = len(found) / len(targets)
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if valid else 0,
            "hits": Counter(targets[i][0] for i in found),
            "total": Counter(t[0] for t in targets),
        }

    def reply(self, row, text):
        return self.score(row, list(citations(text)))


def coverage():
    rankings = json.loads((ROOT / "top20.json").read_text())
    with ZipFile(ROOT / "corpus.zip") as z:
        docs = json.loads(z.read("docs.json"))
    scorer = Scorer(docs)
    totals = Counter()
    hits = Counter()
    for row in rows("dataset.jsonl"):
        selected = [docs[i] for i in rankings[row["id"]]]
        if len(selected) != 20 or not all(allowed(d, row) for d in selected):
            raise ValueError("Scope or count")
        result = scorer.score(row, [d["link"] for d in selected])
        totals.update(result["total"])
        hits.update(result["hits"])
    print(hits, totals)
    (ROOT / "coverage.json").write_text(json.dumps({"hits": hits, "total": totals}, indent=2))


if __name__ == "__main__":
    coverage()
