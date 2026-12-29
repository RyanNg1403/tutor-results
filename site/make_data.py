"""Write site/data/: the lists and the per-sample details the pages read. Usage: python3 site/make_data.py

Everything here is derived from data/, runs/ and style/. Citations are marked right or wrong by the scorer itself.
"""
import json
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reproduce as R  # noqa: E402

OUT = HERE / "data"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def clock(s):
    return f"{s // 3600}:{s % 3600 // 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def start():
    R.start()
    by = R.STATE["by"] = {}
    for d in R.STATE["docs"]:
        if d["kind"] == "answers":
            by["answers", d["answer"]] = d
        elif d["kind"] == "topics":
            by["topics", d["topic"]] = d
        else:
            by.setdefault((d["kind"], d["source_id"]), []).append(d)


def source(kind, sid, first, stop):
    """What a location points to, ready to show."""
    by = R.STATE["by"]
    if kind in ("answers", "topics"):
        d = by[kind, sid]
        return {"kind": kind, "title": d["title"], "text": d["text"]}
    docs = by[kind, sid]
    out = {"kind": kind, "title": docs[0]["title"]}
    if kind == "videos":
        video = R.STATE["score"].link_guard.youtube_video(docs[0]["link"])
        return {**out, "at": f"{clock(first)}–{clock(stop)}", "href": f"https://www.youtube.com/watch?v={video}&t={first}s"}
    part = "page" if kind == "slides" else "number"
    inside = [d for d in docs if first <= d.get(part, -1) < stop]
    out["at"] = f"{first}" if stop - first == 1 else f"{first}–{stop - 1}"
    if kind == "slides":
        return {**out, "images": [f"data/corpus/images/{d['image']}" for d in inside if d.get("image")], "text": "" if all(d.get("image") for d in inside) else "\n\n".join(d["text"] for d in inside)}
    return {**out, "href": f"https://github.com/RyanNg1403/tutor-results/blob/main/data/corpus/labs/{sid}.ipynb", "text": "\n\n".join(d["text"] for d in inside)}


def sample(row):
    scorer, score = R.STATE["scorer"], R.STATE["score"]
    sources, runs = {}, {}

    def add(loc):
        key = "|".join(map(str, loc))
        if key not in sources:
            sources[key] = source(*loc)
        return key

    truth = list(scorer.targets(row))
    keys = [add(t) for t in truth]
    for slug in R.RUNS:
        log = R.load(f"runs/{slug}/{row['id']}.json.gz")
        links, found = {}, set()
        cited = list(score.citations(log["reply"]))
        for link in cited:
            loc = scorer.location(row, link)
            hit = [i for i, t in enumerate(truth) if loc and t[:2] == loc[:2] and t[2] < loc[3] and loc[2] < t[3]]
            found.update(hit)
            links[link] = {"ok": bool(hit), **({"source": add(loc)} if loc else {})}
        m = log["metrics"]
        assert len(found) == sum(m["hits"].values())
        runs[slug] = {
            "f1": round(100 * m["f1"], 1), "precision": round(100 * m["precision"], 1), "recall": round(100 * m["recall"], 1),
            "cited": len(cited), "right": sum(links[x]["ok"] for x in cited), "found": sorted(found), "links": links,
            "input": log["usage"]["input_tokens"], "output": log["usage"]["output_tokens"], "calls": log["usage"]["calls"], "usd": float(log["usage"]["usd"]),
        }
    write(OUT / "samples" / f"{row['id']}.json", {"id": row["id"], "type": row["type"], "course": row["course_code"], "student": row["student"], "question": row["question"], "truth": keys, "sources": sources, "runs": runs})
    return [row["id"], row["type"], row["course_code"], row["question"], [runs[s]["f1"] for s in R.RUNS]]


def questions():
    rows = []
    for path in sorted((R.HERE / "style/questions").glob("*.json"), key=lambda p: (p.stem.split("-")[0], int(p.stem.split("-")[1]))):
        group = json.loads(path.read_text(encoding="utf-8"))
        for i, item in enumerate(group["items"]):
            qid, result = f"{path.stem}-{i}", []
            for kind in ("own", "other-course", "lecturer"):
                files = [R.HERE / "style/judgments" / kind / f"{qid}-judge-{o}.json" for o in (0, 1)]
                result.append(sum(j["winner"] == j["first"] for f in files for j in [json.loads(f.read_text(encoding="utf-8"))]) if files[0].exists() else None)
            rows.append([qid, item["type"], group["course"], item["question"], result])
    assert len(rows) == 136
    write(OUT / "questions.json", rows)
    videos = {v["video_id"]: v["title"] for c in ("CS116", "CS431", "IT001") for v in json.loads((R.HERE / f"style/inputs/{c}/videos.json").read_text(encoding="utf-8"))}
    write(OUT / "videos.json", videos)


def exam_questions():
    questions = R.load("data/kiem-tra/de-thi.json")
    essays = {q["ma"] for q in questions if q["loai"] == "tu_luan"}
    taken, parts = defaultdict(list), defaultdict(dict)
    for r in R.table("data/kiem-tra/diem-tieu-chi.csv"):
        parts[r["sinh_vien"], r["cau_hoi"]][int(r["tieu_chi"])] = float(r["diem"])
    for r in R.table("data/kiem-tra/diem-cau-hoi.csv"):
        marks = parts.get((r["sinh_vien"], r["cau_hoi"]), {})
        taken[r["cau_hoi"]].append([r["sinh_vien"], float(r["diem"]), [marks.get(i + 1) for i in range(max(marks, default=0))] if r["cau_hoi"] in essays else r["lua_chon"]])
    rows = []
    for q in questions:
        scores = taken[q["ma"]]
        text = re.sub(r"\s+", " ", re.sub(r"```.*?```", " ", q["noi_dung"], flags=re.S)).replace("`", "").strip()
        average = sum(s for _, s, _ in scores) / len(scores)
        rows.append([q["ma"], q["loai"], q["mon"], text, [q["bai"], round(average, 4), q["diem_toi_da"]]])
        write(OUT / "exam" / f"{q['ma']}.json", {**q, "ket_qua": scores})
    write(OUT / "exam-questions.json", rows)
    return len(rows)


def students():
    """One file per student: topic scores in each test (null when the test did not cover the topic) and question scores."""
    exams = {q["ma"]: q for q in R.load("data/kiem-tra/de-thi.json")}
    marks, answers, rows = defaultdict(lambda: defaultdict(lambda: ([], []))), defaultdict(list), []
    for r in R.table("data/kiem-tra/diem-chu-de.csv"):
        marks[r["sinh_vien"]][r["chu_de"]][exams[r["cau_hoi"]]["bai"] - 1].append(float(r["diem_thang_10"]))
    for r in R.table("data/kiem-tra/diem-cau-hoi.csv"):
        q = exams[r["cau_hoi"]]
        answers[r["sinh_vien"]].append([q["ma"], q["bai"], q["de"], q["cau"], q["chu_de"], float(r["diem"]), q["diem_toi_da"]])
    asked = defaultdict(list)
    for r in R.table("data/kiem-tra/chu-de-da-hoi.csv"):
        asked[r["sinh_vien"]].append(r["chu_de"])
    for r in R.table("data/diem-tung-sinh-vien.csv"):
        s = r["sinh_vien"]
        topics = [[name, *[round(R.mean(x), 4) if x else None for x in both]] for name, both in marks[s].items()]
        write(OUT / "student" / f"{s}.json", {"mon": r["mon"], "diem": [float(r["diem_bai_1"]), float(r["diem_bai_2"])], "chu_de": topics, **({"da_hoi": asked[s]} if r["mon"] == "IT001" else {}), "cau_hoi": sorted(answers[s], key=lambda x: (x[1], x[3]))})
        rows.append([s, "", r["mon"], s])
    write(OUT / "students.json", rows)
    return len(rows)


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    rows = [json.loads(x) for x in (R.HERE / "data/dataset/dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    with ProcessPoolExecutor(initializer=start) as pool:
        write(OUT / "samples.json", sorted(pool.map(sample, rows, chunksize=20)))
    questions()
    print(len(rows), "samples, 136 style questions,", exam_questions(), "exam questions,", students(), "students")
