#!/usr/bin/env python3
"""Tính lại mọi số liệu của mục 5.1, 5.2 và 5.3 từ log và điểm bài kiểm tra, rồi đối chiếu với data/*.csv.
Recompute every figure of sections 5.1, 5.2 and 5.3 from the saved logs and test scores and compare with data/*.csv.

    python3 reproduce.py            compare
    python3 reproduce.py --write    write the recomputed CSV files into data/

Python 3.10 or newer. No packages, no API key, no network.
"""
import csv
import gzip
import importlib.util
import io
import json
import random
import sys
import types
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RUNS = {
    "rag-nemotron": "RAG truyền thống (Nemotron)",
    "rag-qwen": "RAG truyền thống (Qwen3-VL)",
    "agentic-nemotron": "Agentic RAG (Nemotron)",
    "agentic-qwen": "Agentic RAG (Qwen3-VL)",
    "tutor": "Tutor",
    "tutor-no-graph": "Không có đồ thị tri thức",
    "tutor-no-disclosure": "Không có progressive disclosure",
    "tutor-embedding": "Dùng embedding và rerank",
}
MAIN = list(RUNS)[:5]
TYPES = {
    1: "Xác định điểm yếu",
    2: "Tìm phần cần ôn",
    3: "Giải thích lý do mất điểm",
    6: "Giải thích lỗi theo khái niệm",
    7: "Nhận diện khái niệm",
    8: "Giải thích chuyên sâu",
}
KINDS = {"topics": "Chủ đề chưa đạt", "answers": "Câu trả lời đã chấm", "slides": "Slide", "videos": "Video", "notebooks": "Notebook"}
MATERIALS = ("slides", "notebooks", "videos")


def load(path):
    path = HERE / path
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text(encoding="utf-8"))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def scoring():
    """The scorer of the runs, unchanged. Only its import paths are filled in here."""
    guard = module("link_guard", "code/tutor/application/link_guard.py")
    sys.modules["application"] = types.ModuleType("application")
    tutor = sys.modules["application.tutor"] = types.ModuleType("application.tutor")
    tutor.link_guard = guard
    data = sys.modules["grounding_data"] = types.ModuleType("grounding_data")
    data.ROOT, data.rows = HERE, None
    scorer = module("grounding_score", "code/benchmark/grounding_score.py")
    for name in ("tests", "tests.tutor", "tests.tutor.rqa"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["tests.tutor.rqa.grounding_score"] = scorer
    return scorer, module("grounding_counts", "code/benchmark/grounding_counts.py")


STATE = {}


def start():
    score, counts = scoring()
    docs = load("data/corpus/docs.json.gz")
    STATE.update(score=score, counts=counts, docs=docs, scorer=score.Scorer(docs, load("data/dataset/classes.json.gz")))


def rescore(job):
    slug, row = job
    log = load(f"runs/{slug}/{row['id']}.json.gz")
    scorer, docs = STATE["scorer"], STATE["docs"]
    links = list(STATE["score"].citations(log["reply"]))
    got = scorer.score(row, links)
    out = {
        "slug": slug, "id": row["id"], "type": row["type"], "same": got == log["metrics"],
        **{k: got[k] for k in ("precision", "recall", "f1")}, "hits": dict(got["hits"]), "total": dict(got["total"]),
        "citations": len(links), "wrong": sum(not scorer.score(row, [link])["hits"] for link in links), "usage": log["usage"],
    }
    if slug in MAIN:
        if slug == "tutor":
            out["found"] = STATE["counts"].tutor_counts(row, log, scorer)["found_material"]
        else:
            seen = {i for search in log["searches"] for i in search["indices"]}
            hits = scorer.score(row, [docs[i]["link"] for i in seen])["hits"]
            out["found"] = sum(hits[k] for k in MATERIALS)
    return out


def grounding():
    """Section 5.1: score the 4,000 saved answers again."""
    rows = [json.loads(x) for x in (HERE / "data/dataset/dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = [(slug, row) for slug in RUNS for row in rows]
    with ProcessPoolExecutor(initializer=start) as pool:
        done = list(pool.map(rescore, jobs, chunksize=50))
    same = sum(r["same"] for r in done)
    print(f"5.1  {same:,}/{len(done):,} answers get exactly the score saved in their log")
    runs = defaultdict(list)
    for r in done:
        runs[r["slug"]].append(r)
    scores, usage, evidence, found, cited, gaps = [], [], [], [], [], []
    for slug, name in RUNS.items():
        for t, label in [*TYPES.items(), (0, "Tổng thể")]:
            g = [r for r in runs[slug] if not t or r["type"] == t]
            scores.append([name, label, len(g), *[f"{100 * mean(r[k] for r in g):.4f}" for k in ("precision", "recall", "f1")]])
            use = {k: [float(r["usage"][k]) for r in g] for k in ("input_tokens", "cached_tokens", "output_tokens", "calls", "usd")}
            usage.append([name, label, len(g), *[f"{mean(use[k]):.2f}" for k in list(use)[:4]], f"{mean(use['usd']):.8f}", f"{sum(use['usd']):.6f}"])
            if slug in MAIN and t:
                cited.append([name, label, sum(r["citations"] for r in g), sum(r["wrong"] for r in g)])
                if t != 1:
                    found.append([name, label, sum(r["total"].get(k, 0) for r in g for k in MATERIALS), sum(r["found"] for r in g), sum(r["hits"].get(k, 0) for r in g for k in MATERIALS)])
        for k, label in KINDS.items():
            evidence.append([name, label, sum(r["hits"].get(k, 0) for r in runs[slug]), sum(r["total"].get(k, 0) for r in runs[slug])])
    order = load("data/dataset/bootstrap-order.json")  # the resampling depends on the order of the samples
    for slug in list(RUNS)[5:]:
        full, changed = ({r["id"]: r["f1"] for r in runs[k]} for k in ("tutor", slug))
        d = [changed[i] - full[i] for i in order[slug]]
        random.seed(0)
        b = sorted(mean(random.choices(d, k=len(d))) for _ in range(5000))
        gaps.append([RUNS[slug], *[f"{100 * v:.4f}" for v in (mean(d), b[125], b[4874])]])
    return same == len(done), {
        "diem-trich-dan": (["cau_hinh", "loai_cau_hoi", "so_mau", "precision", "recall", "f1"], scores),
        "token-va-chi-phi": (["cau_hinh", "loai_cau_hoi", "so_mau", "input_token_tb", "doc_tu_cache_tb", "output_token_tb", "so_lan_goi_llm_tb", "usd_moi_mau", "usd_tong"], usage),
        "minh-chung-dan-dung": (["cau_hinh", "loai_minh_chung", "dan_dung", "tong_trong_ground_truth"], evidence),
        "log-truy-xuat": (["cau_hinh", "loai_cau_hoi", "vi_tri_hoc_lieu_can_dan", "tim_thay", "dan_dung"], found),
        "so-trich-dan": (["cau_hinh", "loai_cau_hoi", "so_trich_dan", "trich_dan_sai"], cited),
        "chenh-lech-f1": (["phien_ban", "chenh_lech_f1", "can_duoi_95", "can_tren_95"], gaps),
    }


def interval(groups, k=10000):
    """95% bootstrap interval over video groups, as in code/style/main_report.py."""
    r, v, m = random.Random(2026), list(groups), []
    for _ in range(k):
        x = [s for w in r.choices(v, k=len(v)) for s in w]
        m.append(sum(x) / len(x))
    m.sort()
    return m[int(0.025 * k)], m[int(0.975 * k)]


def table(path):
    with open(HERE / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def learning():
    """Section 5.2: add up the question scores of the 34 students who used Tutor, and average them by topic."""
    exams = {q["ma"]: q for q in load("data/kiem-tra/de-thi.json")}
    answers = table("data/kiem-tra/diem-cau-hoi.csv")
    parts, ok = defaultdict(float), True
    for r in table("data/kiem-tra/diem-tieu-chi.csv"):
        parts[r["sinh_vien"], r["cau_hoi"]] += float(r["diem"])
    totals, course = defaultdict(lambda: [0.0, 0.0]), {}
    for r in answers:
        q, score = exams[r["cau_hoi"]], float(r["diem"])
        if q["loai"] == "trac_nghiem":  # full marks only for exactly the right options
            right = ";".join(c["ky_hieu"] for c in q["lua_chon"] if c["dung"])
            ok &= (score == q["diem_toi_da"]) == (r["lua_chon"] == right)
        else:
            ok &= abs(parts[r["sinh_vien"], r["cau_hoi"]] - score) < 0.002  # the grading data itself is rounded
        totals[r["sinh_vien"]][q["bai"] - 1] += score
        course[r["sinh_vien"]] = q["mon"]
    print(f"5.2  {len(answers):,} question scores {'agree' if ok else 'DO NOT agree'} with the answer keys and rubrics")
    marks = defaultdict(lambda: ([], []))
    for r in table("data/kiem-tra/diem-chu-de.csv"):
        q = exams[r["cau_hoi"]]
        marks[q["mon"], r["chu_de"], r["sinh_vien"]][q["bai"] - 1].append(float(r["diem_thang_10"]))
    topics = defaultdict(list)
    for (c, topic, _), (first, second) in marks.items():
        if first and second:  # only students tested on the topic in both exams
            topics[c, topic].append((mean(first), mean(second)))
    change = {k: mean(b - a for a, b in v) for k, v in topics.items()}
    asked = {(r["sinh_vien"], r["chu_de"]) for r in table("data/kiem-tra/chu-de-da-hoi.csv")}
    groups = {"Đã hỏi Tutor": [], "Chưa hỏi Tutor": []}
    for (c, topic, s), (first, second) in marks.items():
        if c == "IT001" and first and second:
            groups["Đã hỏi Tutor" if (s, topic) in asked else "Chưa hỏi Tutor"].append((mean(first), mean(second)))
    whole = []
    for name, group in {"CS116": ["CS116"], "IT001": ["IT001"], "Cả ba lớp": ["CS116", "IT001"]}.items():
        pairs = [v for s, v in totals.items() if course[s] in group]
        gains = [v for k, v in change.items() if k[0] in group]
        whole.append([name, len(pairs), *[f"{v:.4f}" for v in (mean(a for a, _ in pairs), mean(b for _, b in pairs), mean(b - a for a, b in pairs))], sum(g > 0 for g in gains), len(gains), f"{mean(gains):.4f}"])
    return ok, {
        "diem-kiem-tra": (["mon", "so_sinh_vien", "diem_bai_1", "diem_bai_2", "chenh_lech", "so_chu_de_tang", "so_chu_de_chung", "chenh_lech_tb_moi_chu_de"], whole),
        "diem-chu-de-da-hoi": (["nhom_chu_de", "so_diem_chu_de", "diem_bai_1", "diem_bai_2", "chenh_lech"],
                               [[k, len(v), *[f"{x:.4f}" for x in (mean(a for a, _ in v), mean(b for _, b in v), mean(b - a for a, b in v))]] for k, v in groups.items()]),
        "diem-tung-chu-de": (["mon", "chu_de", "so_sinh_vien", "diem_bai_1", "diem_bai_2", "chenh_lech"],
                             [[*k, len(topics[k]), *[f"{v:.4f}" for v in (mean(a for a, _ in topics[k]), mean(b for _, b in topics[k]), change[k])]] for k in sorted(change, key=lambda k: (k[0], -round(change[k], 6), k[1]))]),
        "diem-tung-sinh-vien": (["sinh_vien", "mon", "diem_bai_1", "diem_bai_2", "chenh_lech"], [[s, course[s], *[f"{v:.4f}" for v in (a, b, b - a)]] for s, (a, b) in sorted(totals.items())]),
    }


def point(judgment):
    """1 if the judge picked the answer being scored, 0.5 for a tie, else 0."""
    return 0.5 if judgment["winner"] == "tie" else float(judgment["winner"] == judgment["first"])


def style():
    """Section 5.3: count the 720 saved judgments again, and the traits in the three profiles."""
    groups = {p.stem: load(p.relative_to(HERE)) for p in sorted((HERE / "style/questions").glob("*.json"))}
    sets = {"own": "Tutor dùng hồ sơ của chính môn học", "other-course": "Tutor dùng hồ sơ môn khác của cùng giảng viên", "lecturer": "Lời giảng thật của giảng viên"}
    kinds = {"way_of_explaining": "Giải thích", "terminology": "Thuật ngữ", "examples_and_analogies": "Ví dụ", "emphasis": "Điểm cần nhấn mạnh"}
    compared, judged = [], 0
    for folder, name in sets.items():
        points = defaultdict(dict)
        for g, group in groups.items():
            for i in range(len(group["items"])):
                if folder == "other-course" and group["course"] == "IT001":  # its lecturer teaches no other course here
                    continue
                picks = [load(f"style/judgments/{folder}/{g}-{i}-judge-{order}.json") for order in (0, 1)]
                assert [p["first"] for p in picks] == ["A", "B"], f"{folder}/{g}-{i}: the two judgments must swap the order"
                points[g][i] = mean(map(point, picks))
                judged += 2
        for part in ("Tất cả", "CS116", "CS431", "IT001", *kinds):
            clusters = [[s for i, s in p.items() if part in ("Tất cả", groups[g]["course"], groups[g]["items"][i]["type"])] for g, p in points.items()]
            clusters = [c for c in clusters if c]
            x = [s for c in clusters for s in c]
            if x:
                compared.append([name, kinds.get(part, part), len(x), x.count(1), x.count(0.5), x.count(0), *[f"{100 * v:.4f}" for v in (mean(x), *interval(clusters))]])
    print(f"5.3  {judged} judgments counted")
    aspects = {"communication": "Cách giao tiếp", "terminology": "Cách dùng thuật ngữ", "way_of_explaining": "Cách giải thích", "examples_and_analogies": "Ví dụ và phép so sánh", "emphasis": "Điểm cần nhấn mạnh"}
    # Estimated once from the token counts of the profile build; not recomputed here.
    dollars = {"CS116": 1.36, "CS431": 2.28, "IT001": 1.99}
    built, traits = [], []
    for course, usd in dollars.items():
        report = load(f"style/profiles/full/{course}/output/report.json")
        videos = load(f"style/inputs/{course}/videos.json")
        pages = len(list((HERE / f"style/inputs/{course}/slides").rglob("*.txt")))
        hours = report["coverage"]
        built.append([course, len(videos), f"{hours['hours_total']:.2f}", f"{hours['hours_read']:.2f}", pages, report["entries_kept"], report["entries_verified"], usd])
        traits += [[course, label, report["entries_per_aspect"][k], report["verified_per_aspect"][k]] for k, label in aspects.items()]
    return {
        "so-sanh-dien-dat": (["cau_tra_loi_duoc_tinh_diem", "nhom_cau_hoi", "so_cau", "thang", "hoa", "thua", "diem", "can_duoi_95", "can_tren_95"], compared),
        "ho-so-giang-vien": (["mon", "so_video", "gio_video", "gio_llm_da_doc", "so_trang_slide", "dac_diem_trich_xuat", "dac_diem_giu_lai", "chi_phi_usd_uoc_tinh"], built),
        "dac-diem-theo-khia-canh": (["mon", "khia_canh", "trich_xuat", "giu_lai"], traits),
    }


def main():
    ok, tables = grounding()
    agree, scores = learning()
    ok &= agree
    tables |= scores | style()
    for name, (head, rows) in tables.items():
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows([head, *rows])
        path = HERE / "data" / f"{name}.csv"
        if "--write" in sys.argv:
            path.write_text(text.getvalue(), encoding="utf-8")
            print("     wrote", path.name)
            continue
        same = path.read_text(encoding="utf-8") == text.getvalue()
        ok &= same
        print("    ", "same     " if same else "DIFFERENT", path.name)
        if not same:
            old = path.read_text(encoding="utf-8").splitlines()
            for a, b in list(zip(old, text.getvalue().splitlines())):
                if a != b:
                    print("         saved", a, "\n         now  ", b)
    shown = {(r[0], r[1]): r for r in tables["diem-trich-dan"][1]}
    print("\nF1 (%), 500 samples")
    for name in RUNS.values():
        print(f"  {float(shown[name, 'Tổng thể'][5]):5.1f}  {name}")
    print("\nMean test scores of the students who used Tutor (0 to 10)")
    for r in tables["diem-kiem-tra"][1]:
        print(f"  {float(r[2]):5.2f} -> {float(r[3]):5.2f}  {r[0]}, {r[1]} students")
    print("\nScore against Tutor without a profile (%)")
    for r in tables["so-sanh-dien-dat"][1]:
        if r[1] == "Tất cả":
            print(f"  {float(r[6]):5.1f}  {r[0]}")
    print("\nEverything matches the published figures." if ok else "\nSome figures differ.")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
