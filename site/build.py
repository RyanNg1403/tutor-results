"""Build the HTML pages at the repository root from data/*.csv. Usage: python3 site/build.py"""
import csv
import hashlib
import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = "https://github.com/RyanNg1403/tutor-results"
SYSTEMS = ["RAG truyền thống (Nemotron)", "RAG truyền thống (Qwen3-VL)", "Agentic RAG (Nemotron)", "Agentic RAG (Qwen3-VL)", "Tutor"]
VERSIONS = ["Tutor", "Không có đồ thị tri thức", "Không có progressive disclosure", "Dùng embedding và rerank"]
ALL = SYSTEMS + VERSIONS[1:]
EXAM = {"Tìm phần cần ôn", "Giải thích lý do mất điểm", "Giải thích lỗi theo khái niệm"}


TYPE = {"Xác định điểm yếu": 1, "Tìm phần cần ôn": 2, "Giải thích lý do mất điểm": 3, "Giải thích lỗi theo khái niệm": 6, "Nhận diện khái niệm": 7, "Giải thích chuyên sâu": 8}
LANG = "vi"
EN = {
    "RAG truyền thống": "Traditional RAG", "Không có đồ thị tri thức": "No knowledge graph",
    "Không có progressive disclosure": "No progressive disclosure", "Dùng embedding và rerank": "Embedding and reranking",
    "Xác định điểm yếu": "Identifying weak topics", "Tìm phần cần ôn": "Finding what to review",
    "Giải thích lý do mất điểm": "Explaining lost points", "Giải thích lỗi theo khái niệm": "Explaining a mistake by concept",
    "Nhận diện khái niệm": "Recognising a concept", "Giải thích chuyên sâu": "In-depth explanation", "Tổng thể": "Overall",
    "Chủ đề chưa đạt": "Weak topics", "Câu trả lời đã chấm": "Graded answers", "Slide": "Slides", "Video": "Videos", "Notebook": "Notebooks",
    "Hỏi về bài thi": "About an exam",
    "Tutor dùng hồ sơ của chính môn học": "Course’s own profile", "Tutor dùng hồ sơ môn khác của cùng giảng viên": "Same lecturer’s other course",
    "Lời giảng thật của giảng viên": "Lecturer’s real words",
    "Cả ba lớp": "All three classes", "Bài 1": "Test 1", "Bài 2": "Test 2",
    "Lập trình Python cho máy học": "Python Programming for Machine Learning", "Nhập môn lập trình": "Introduction to Programming",
    "Tất cả": "All questions", "Giải thích": "Explanation", "Thuật ngữ": "Terminology", "Ví dụ": "Example", "Điểm cần nhấn mạnh": "Emphasis",
    "Cách giao tiếp": "Communication", "Cách dùng thuật ngữ": "Use of terminology", "Cách giải thích": "Way of explaining",
    "Ví dụ và phép so sánh": "Examples and analogies",
}


def T(vi_text, en_text=None):
    """Vietnamese text, or its English version when building the English view."""
    if LANG == "vi":
        return vi_text
    return en_text if en_text is not None else EN.get(vi_text, vi_text)


def ID(name):
    return name + ("" if LANG == "vi" else "-en")


def read(name):
    with open(ROOT / "data" / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def vi(x, digits=0):
    s = f"{Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):,.{digits}f}"
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    if LANG == "en":
        return s.replace("-", "−")
    return s.replace(",", " ").replace(".", ",").replace(" ", ".").replace("-", "−")


def bar(v, cls=""):
    return f'<span class="bar {cls}"><i style="--v:{float(v):.2f}"></i></span>'


def marked(text, best):
    return f"<b>{text}</b>" if best else f"<span>{text}</span>"


def head(name):
    base, _, rest = name.partition(" (")
    base = T(base)
    return escape(base) + (f"<small>{escape(rest.rstrip(')'))}</small>" if rest else "")


def full_name(name):
    base, sep, rest = name.partition(" (")
    return T(base) + sep + rest


def scores(systems, key):
    rows = defaultdict(dict)
    for r in read("diem-trich-dan"):
        if r["cau_hinh"] in systems:
            rows[r["loai_cau_hoi"]][r["cau_hinh"]] = r
    out = [f'<fieldset class="switch" data-key="{key}" data-for="{ID(key)}" aria-label="{T("Chọn độ đo", "Choose a metric")}">']
    for i, (k, label) in enumerate([("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]):
        out.append(f'<label><input type="radio" name="{ID(key)}" value="{k}"{" checked" if not i else ""}><span>{label}</span></label>')
    out.append(f'</fieldset><div class="scroll" tabindex="0" role="region" aria-label="{T("Bảng điểm", "Scores")}"><table id="{ID(key)}" class="scores"><thead><tr><th scope="col">{T("Loại câu hỏi", "Question type")}</th>')
    out += [f'<th scope="col"{" class=own" if s == "Tutor" else ""}>{head(s)}</th>' for s in systems]
    out.append("</tr></thead><tbody>")
    for t, cells in rows.items():
        n = cells[systems[0]]["so_mau"]
        top = max(vi(c["f1"], 1).rjust(6) for c in cells.values()).strip()
        out.append(f'<tr{" class=sum" if t == "Tổng thể" else ""}><th scope="row">{T(t)}<small><a href="samples.html{f"?type={TYPE[t]}" if t in TYPE else ""}">{n} {T("mẫu", "samples")}</a></small></th>')
        for s in systems:
            c = cells[s]
            data = " ".join(f'data-{k}="{float(c[k]):.4f}"' for k in ("f1", "precision", "recall"))
            f = vi(c["f1"], 1)
            out.append(f'<td{" class=own" if s == "Tutor" else ""} data-name="{escape(full_name(s))}" {data}>{marked(f, f == top)}{bar(c["f1"])}</td>')
        out.append("</tr>")
    return "".join(out) + "</tbody></table></div>"


def row(name, cells):
    cls = {"Tutor": "own", ALL[5]: "gap"}.get(name)
    return f'<tr{f" class={cls}" if cls else ""}><th scope="row">{head(name)}</th>{"".join(cells)}</tr>'


def interval(r):
    lo, hi = vi(r["can_duoi_95"], 1), vi(r["can_tren_95"], 1)
    return T(f"từ {lo} đến {hi}", f"{lo} to {hi}")


def differences():
    body = "".join(
        f'<tr><th scope="row">{T(r["phien_ban"])}</th><td class="num">{vi(r["chenh_lech_f1"], 1)}</td><td class="num">{interval(r)}</td></tr>'
        for r in read("chenh-lech-f1"))
    return f'<div class="scroll"><table class="narrow"><thead><tr><th scope="col">{T("Phiên bản", "Version")}</th><th scope="col" class="num">{T("Chênh lệch", "Difference")}</th><th scope="col" class="num">{T("Khoảng tin cậy 95%", "95% confidence interval")}</th></tr></thead><tbody>{body}</tbody></table></div>'


def evidence():
    d, total = defaultdict(dict), {}
    for r in read("minh-chung-dan-dung"):
        d[r["cau_hinh"]][r["loai_minh_chung"]] = int(r["dan_dung"])
        total[r["loai_minh_chung"]] = int(r["tong_trong_ground_truth"])
    ths = "".join(f'<th scope="col">{T(k)}<small>{T("trên", "of")} {vi(n)}</small></th>' for k, n in total.items())
    best = {k: max(x[k] for x in d.values()) for k in total}
    body = "".join(row(s, [f"<td>{marked(vi(d[s][k]), d[s][k] == best[k])}{bar(100 * d[s][k] / n)}</td>" for k, n in total.items()]) for s in ALL)
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{T("Minh chứng dẫn đúng", "Evidence cited correctly")}"><table><thead><tr><th scope="col">{T("Cấu hình", "Configuration")}</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>'


def retrieval():
    groups = ["Hỏi về bài thi", "Nhận diện khái niệm", "Giải thích chuyên sâu"]
    d = defaultdict(lambda: [0, 0, 0])
    for r in read("log-truy-xuat"):
        g = groups[0] if r["loai_cau_hoi"] in EXAM else r["loai_cau_hoi"]
        for i, k in enumerate(("vi_tri_hoc_lieu_can_dan", "tim_thay", "dan_dung")):
            d[r["cau_hinh"], g][i] += int(r[k])
    c = defaultdict(lambda: [0, 0])
    for r in read("so-trich-dan"):
        c[r["cau_hinh"]][0] += int(r["so_trich_dan"])
        c[r["cau_hinh"]][1] += int(r["trich_dan_sai"])
    ths = "".join(f'<th scope="col">{T(g)}<small>{T("trên", "of")} {vi(d["Tutor", g][0])}</small></th>' for g in groups)
    body = ""
    for s in SYSTEMS:
        cells = []
        for g in groups:
            n, found, hit = d[s, g]
            cells.append(f'<td>{vi(found)} / {vi(hit)}<span class="bar two"><i style="--v:{100 * found / n:.2f}"></i><i style="--v:{100 * hit / n:.2f}"></i></span></td>')
        body += row(s, cells + [f'<td class="num">{vi(x)}</td>' for x in c[s]])
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{T("Log truy xuất", "Retrieval log")}"><table>'
            f'<thead><tr><th scope="col">{T("Cấu hình", "Configuration")}</th>{ths}<th scope="col" class="num">{T("Số trích dẫn", "Citations")}<small>{T("cả 500 mẫu", "all 500 samples")}</small></th><th scope="col" class="num">{T("Trích dẫn sai", "Wrong citations")}<small>{T("cả 500 mẫu", "all 500 samples")}</small></th></tr></thead><tbody>{body}</tbody></table></div>'
            f'<ul class="key"><li class="light">{T("Tìm thấy trong log truy xuất", "Found, according to the retrieval log")}</li><li>{T("Dẫn đúng trong câu trả lời", "Cited correctly in the answer")}</li></ul>')


def usage():
    d = {r["cau_hinh"]: r for r in read("token-va-chi-phi") if r["loai_cau_hoi"] == "Tổng thể"}
    top = max(float(r["input_token_tb"]) for r in d.values())
    body = ""
    for s in ALL:
        r = d[s]
        total, cached = float(r["input_token_tb"]), float(r["doc_tu_cache_tb"])
        parts = [cached, total - cached] if cached else [total]
        stack = "".join(f'<i style="--v:{100 * p / top:.2f}"></i>' for p in parts)
        cells = [f'<td><span class="bar stack">{stack}</span></td>']
        values = [vi(total), f"{vi(cached)}<small>{vi(100 * cached / total, 1)}%</small>", vi(total - cached), vi(r["output_token_tb"]), vi(r["so_lan_goi_llm_tb"], 2), vi(r["usd_moi_mau"], 5), vi(r["usd_tong"], 3)]
        body += row(s, cells + [f'<td class="num">{v}</td>' for v in values])
    heads = T(("Input token", "Đọc từ cache", "Không đọc từ&nbsp;cache", "Output token", "Số lần gọi&nbsp;LLM", "USD mỗi&nbsp;mẫu", "USD tổng"),
              ("Input tokens", "Read from cache", "Not from cache", "Output tokens", "LLM calls", "USD per&nbsp;sample", "Total USD"))
    ths = "".join(f'<th scope="col" class="num">{h}</th>' for h in heads)
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{T("Token và chi phí", "Tokens and cost")}"><table class="usage"><thead><tr><th scope="col">{T("Cấu hình", "Configuration")}</th><th scope="col">{T("Input token mỗi mẫu", "Input tokens per sample")}</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>'
            f'<ul class="key"><li class="light">{T("Input token đọc từ cache", "Input tokens read from cache")}</li><li>{T("Input token không đọc từ cache", "Input tokens not read from cache")}</li></ul>')


QUESTION_TYPE = {"Giải thích": "way_of_explaining", "Thuật ngữ": "terminology", "Ví dụ": "examples_and_analogies", "Điểm cần nhấn mạnh": "emphasis"}


def style():
    sets = defaultdict(list)
    for r in read("so-sanh-dien-dat"):
        sets[r["cau_tra_loi_duoc_tinh_diem"]].append(r)
    short = T(["Hồ sơ của chính môn học", "Hồ sơ môn khác, cùng giảng viên", "Lời giảng thật"], [EN[k] for k in sets])
    out = [f'<fieldset class="switch" data-kind="set" data-key="style" data-for="{ID("style")}" aria-label="{T("Chọn phép so sánh", "Choose a comparison")}">']
    out += [f'<label><input type="radio" name="{ID("style-set")}" value="{i}"{"" if i else " checked"}><span>{t}</span></label>' for i, t in enumerate(short)]
    win, tie, loss = T(["Thắng", "Hòa", "Thua"], ["Wins", "Ties", "Losses"])
    out.append(f'</fieldset><div id="{ID("style")}">')
    heads = [T("Số câu", "Questions"), win, tie, loss, T("Điểm (%)", "Score (%)"), T("Khoảng tin cậy 95%", "95% confidence interval")]
    ths = "".join(f'<th scope="col" class="num">{h}</th>' for h in heads)
    for i, (name, rows) in enumerate(sets.items()):
        caption = T(f"{name} so với Tutor không có hồ sơ", ["Tutor with the course’s own profile", "Tutor with the profile of the same lecturer’s other course", "The lecturer’s real words"][i] + " vs Tutor without a profile")
        body = ""
        order = [r for r in rows if r["nhom_cau_hoi"] != "Tất cả"] + [r for r in rows if r["nhom_cau_hoi"] == "Tất cả"]
        for r in order:
            g, n = r["nhom_cau_hoi"], int(r["so_cau"])
            counts = [int(r[k]) for k in ("thang", "hoa", "thua")]
            stack = "".join(f'<i style="--v:{100 * c / n:.2f}"></i>' for c in counts)
            cls = {"Tất cả": " class=sum", "Giải thích": " class=gap"}.get(g, "")
            part = f"course={g}" if g in ("CS116", "CS431", "IT001") else f"type={QUESTION_TYPE[g]}" if g in QUESTION_TYPE else ""
            query = "&amp;".join(x for x in (part, ["", "set=other-course", "set=lecturer"][i]) if x)
            link = f'<a href="questions.html{"?" if query else ""}{query}">{n}</a>'
            cells = "".join(f'<td class="num">{v}</td>' for v in [link, *counts, vi(r["diem"], 1), interval(r)])
            body += f'<tr{cls}><th scope="row">{T(g)}</th><td><span class="bar stack wtl">{stack}</span></td>{cells}</tr>'
        out.append(f'<div class="scroll" data-set="{i}" tabindex="0" role="region" aria-label="{caption}"><table class="wtl-table"><thead><tr><th scope="col">{T("Nhóm câu hỏi", "Question group")}</th><th scope="col">{T("Tỷ lệ thắng, hòa, thua", "Share of wins, ties, losses")}</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>')
    out.append(f'</div><ul class="key"><li class="win">{win}</li><li class="light">{tie}</li><li class="loss">{loss}</li></ul>')
    return "".join(out)


def table(caption, first, heads, rows, total=False):
    ths = "".join(f'<th scope="col" class="num">{h}</th>' for h in heads)
    body = "".join(f'<tr{" class=sum" if total and i == len(rows) - 1 else ""}><th scope="row">{n}</th>{"".join(f"<td class=num>{v}</td>" for v in vs)}</tr>' for i, (n, *vs) in enumerate(rows))
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{caption}"><table><thead><tr><th scope="col">{first}</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>'


def profiles():
    d = read("ho-so-giang-vien")
    labels = [("so_video", 0, "Số video", "Videos"), ("gio_video", 1, "Thời lượng video (giờ)", "Video length (hours)"),
              ("gio_llm_da_doc", 1, "Thời lượng LLM đã đọc (giờ)", "Length read by the LLM (hours)"), ("so_trang_slide", 0, "Số trang slide", "Slide pages"),
              ("dac_diem_trich_xuat", 0, "Đặc điểm được trích xuất", "Traits extracted"), ("dac_diem_giu_lai", 0, "Đặc điểm được giữ lại", "Traits kept"),
              ("chi_phi_usd_uoc_tinh", 2, "Chi phí ước tính (USD)", "Estimated cost (USD)")]
    rows = [[T(v, e), *[vi(r[k], p) for r in d], vi(sum(float(r[k]) for r in d), p)] for k, p, v, e in labels]
    return table(T("Dữ liệu và kết quả tạo hồ sơ", "Inputs and results of building the profiles"), T("Nội dung", "Item"), [*[r["mon"] for r in d], T("Tổng", "Total")], rows)


def aspects():
    d = defaultdict(dict)
    for r in read("dac-diem-theo-khia-canh"):
        d[r["khia_canh"]][r["mon"]] = int(r["giu_lai"]), int(r["trich_xuat"])
    courses = ["CS116", "CS431", "IT001"]
    pair = lambda xs: f"{sum(x[0] for x in xs)} / {sum(x[1] for x in xs)}"
    rows = [[T(a), *[pair([v[c]]) for c in courses], pair(v.values())] for a, v in d.items()]
    rows.append([T("Tổng", "Total"), *[pair([v[c] for v in d.values()]) for c in courses], pair([x for v in d.values() for x in v.values()])])
    return table(T("Đặc điểm giữ lại / trích xuất theo khía cạnh", "Traits kept / extracted, by aspect"), T("Khía cạnh", "Aspect"), [*courses, T("Tổng", "Total")], rows, total=True)


def signed(x):
    s = vi(x, 2)
    return s if s.startswith("−") or not float(x) else "+" + s


def two_tests(caption, first, rows):
    """Rows of (name, cells before the scores, score 1, score 2, change, cells after, class)."""
    heads = [first[0], *[f'<th scope="col"{c}>{x}</th>' for x, c in first[1]], f'<th scope="col">{T("Bài 1")}</th>', f'<th scope="col" class="own">{T("Bài 2")}</th>',
             f'<th scope="col" class="num">{T("Chênh lệch", "Change")}</th>', *[f'<th scope="col" class="num">{x}</th>' for x in first[2]]]
    body = "".join(
        f'<tr{f" class={cls}" if cls else ""}><th scope="row">{name}</th>{"".join(before)}<td>{vi(a, 2)}{bar(10 * float(a))}</td><td class="own">{vi(b, 2)}{bar(10 * float(b))}</td><td class="num">{signed(d)}</td>{"".join(f"<td class=num>{x}</td>" for x in after)}</tr>'
        for name, before, a, b, d, after, cls in rows)
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{caption}"><table class="tests"><thead><tr><th scope="col">{heads[0]}</th>{"".join(heads[1:])}</tr></thead><tbody>{body}</tbody></table></div>'


def classes():
    rows = [[f'{r["lop"]}<small>{T(r["mon"])}</small>', r["sinh_vien"], r["lam_bai_1"], r["lam_bai_2"]] for r in read("kiem-tra/lop-hoc")]
    heads = T(["Sinh viên", "Làm bài 1", "Làm bài 2"], ["Students", "Took test 1", "Took test 2"])
    return table(T("Ba lớp thử nghiệm", "The three classes"), T("Lớp", "Class"), heads, rows)


def learning():
    n = 'class="num"'
    rows = [[T(r["mon"]) + (f'<small>{T("hai lớp", "two classes")}</small>' if r["mon"] == "CS116" else ""), [f'<td {n}>{r["so_sinh_vien"]}</td>'], r["diem_bai_1"], r["diem_bai_2"], r["chenh_lech"],
             [f'{r["so_chu_de_tang"]} / {r["so_chu_de_chung"]}', signed(r["chenh_lech_tb_moi_chu_de"])], "sum" if r["mon"] == "Cả ba lớp" else ""] for r in read("diem-kiem-tra")]
    return two_tests(T("Điểm trung bình hai bài kiểm tra", "Average scores on the two tests"),
                     (T("Môn", "Course"), [(T("Số sinh viên", "Students"), " class=num")], T(["Số chủ đề tăng&nbsp;điểm", "Chênh lệch trung bình mỗi&nbsp;chủ&nbsp;đề"], ["Topics that improved", "Average change per&nbsp;topic"])), rows)


def topics():
    rows, last = [], None
    for r in read("diem-tung-chu-de"):
        rows.append([escape(r["chu_de"]), [f'<td>{r["mon"]}</td>', f'<td class="num">{r["so_sinh_vien"]}</td>'], r["diem_bai_1"], r["diem_bai_2"], r["chenh_lech"], [], "gap" if last and last != r["mon"] else ""])
        last = r["mon"]
    return two_tests(T("Điểm từng chủ đề", "Scores by topic"), (T("Chủ đề", "Topic"), [(T("Môn", "Course"), ""), (T("Số sinh viên", "Students"), " class=num")], []), rows)


def asked():
    names = {"Đã hỏi Tutor": T("Các chủ đề sinh viên đã hỏi Tutor", "Topics students asked Tutor about"), "Chưa hỏi Tutor": T("Các chủ đề sinh viên chưa hỏi Tutor", "Topics students did not ask about")}
    rows = [[names[r["nhom_chu_de"]], [], r["diem_bai_1"], r["diem_bai_2"], r["chenh_lech"], [], ""] for r in read("diem-chu-de-da-hoi")]
    return two_tests(T("Điểm trên chủ đề đã hỏi và chưa hỏi Tutor", "Scores on topics asked and not asked about"), (T("Chủ đề có trong cả hai bài", "Topics in both tests"), [], []), rows)


def asked_topics():
    d = defaultdict(list)
    for r in read("kiem-tra/chu-de-da-hoi"):
        d[r["sinh_vien"]].append(escape(r["chu_de"]))
    body = "".join(f'<tr><th scope="row"><a href="student.html?id={s}">{s}</a></th><td>{"; ".join(v)}</td></tr>' for s, v in d.items())
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{T("Chủ đề từng sinh viên đã hỏi", "Topics each student asked about")}"><table class="asked"><thead><tr><th scope="col">{T("Sinh viên", "Student")}</th><th scope="col">{T("Chủ đề đã hỏi", "Topics asked about")}</th></tr></thead><tbody>{body}</tbody></table></div>'


def students():
    rows = [[f'<a href="student.html?id={r["sinh_vien"]}">{r["sinh_vien"]}</a>', [f'<td>{r["mon"]}</td>'], r["diem_bai_1"], r["diem_bai_2"], r["chenh_lech"], [], ""] for r in read("diem-tung-sinh-vien")]
    return two_tests(T("Điểm từng sinh viên", "Scores by student"), (T("Sinh viên", "Student"), [(T("Môn", "Course"), "")], []), rows).replace('class="tests"', 'class="tests open"')


def chart(rows, own, top=100, digits=1):
    out = []
    for name, value in rows:
        base, _, rest = name.partition(" (")
        cls = ' class="own"' if name in own else ""
        small = f"<small>{T(rest[:-1])}</small>" if rest else ""
        out.append(f'<dt{cls}>{T(base)}{small}</dt><dd{cls}><i style="--v:{100 * float(value) / top:.2f}"></i>{vi(value, digits)}</dd>')
    return f'<dl>{"".join(out)}</dl>'


def front_scores():
    f1 = {r["cau_hinh"]: r["f1"] for r in read("diem-trich-dan") if r["loai_cau_hoi"] == "Tổng thể"}
    return chart(sorted(((s, f1[s]) for s in SYSTEMS), key=lambda x: -float(x[1])), {"Tutor"})


def front_learning():
    d = [r for r in read("diem-kiem-tra") if r["mon"] != "Cả ba lớp"]
    rows = [(f'{r["mon"]} (Bài {i})', r[f"diem_bai_{i}"]) for r in d for i in (1, 2)]
    return chart(rows, {name for name, _ in rows if name.endswith("2)")}, 10, 2)


def front_style():
    d = {r["cau_tra_loi_duoc_tinh_diem"]: r["diem"] for r in read("so-sanh-dien-dat") if r["nhom_cau_hoi"] == "Tất cả"}
    return chart(d.items(), set(list(d)[:2]))


PAGES = {
    "index": ("", "Kết quả thực nghiệm của Tutor", "Tutor experiment results"),
    "citations": ("citations", "Dẫn chứng học liệu của Tutor", "Tutor’s citations of course materials"),
    "style": ("style", "Đánh giá cách diễn đạt của Tutor", "Evaluation of Tutor’s wording"),
    "learning": ("learning", "Đánh giá triển khai", "Pilot evaluation"),
    "exam-questions": ("learning", "164 câu hỏi của hai bài kiểm tra", "The 164 test questions"),
    "exam-question": ("learning", "Câu hỏi, đáp án và điểm", "Question, answer key and scores"),
    "student": ("learning", "Điểm của một sinh viên", "Scores of one student"),
    "samples": ("citations", "500 mẫu của bộ dữ liệu gốc", "The 500 Source Grounding samples"),
    "sample": ("citations", "Log của từng mẫu", "Logs of one sample"),
    "questions": ("style", "136 câu hỏi so sánh cách diễn đạt", "The 136 style questions"),
    "question": ("style", "Câu trả lời và kết quả chấm", "Answers and judgments"),
}
TABLES = {"SCORES": lambda: scores(SYSTEMS, "cau-hinh"), "ABLATION": lambda: scores(VERSIONS, "phien-ban"), "DIFF": differences, "EVIDENCE": evidence,
          "RETRIEVAL": retrieval, "USAGE": usage, "STYLE": style, "PROFILES": profiles, "ASPECTS": aspects,
          "CLASSES": classes, "LEARNING": learning, "TOPICS": topics, "STUDENTS": students, "ASKED": asked, "ASKED_TOPICS": asked_topics, "FRONT_LEARNING": front_learning, "FRONT_SCORES": front_scores, "FRONT_STYLE": front_style}


def render(text):
    """Both languages of a template; the page shows one."""
    global LANG
    out = []
    for LANG in ("vi", "en"):
        page = re.sub(r"\[\[(.*?)\|\|(.*?)\]\]", lambda m: m[1 if LANG == "vi" else 2], text, flags=re.S)
        page = re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: TABLES[m[1]]() if m[1] in TABLES else REPO, page)
        assert "{{" not in page and "[[" not in page
        out.append(f'<div class="{LANG}" lang="{LANG}">\n{page}</div>')
    return "\n".join(out)


shell = (HERE / "shell.html").read_text(encoding="utf-8")
for name, (section, title_vi, title_en) in PAGES.items():
    template = HERE / "pages" / f"{name}.html"
    page = render(template.read_text(encoding="utf-8")) if template.exists() else '<div id="app" aria-live="polite"></div>'
    for key, value in {"PAGE": name, "TITLE_VI": title_vi, "TITLE_EN": title_en, "MAIN": page, "REPO": REPO,
                       **{f"ON_{s.upper()}": ' aria-current="page"' if section == s else "" for s in ("citations", "learning", "style")},
                       "SCRIPTS": "" if template.exists() else '<script src="site/browse.js" defer></script>'}.items():
        shell_page = (shell if key == "PAGE" else shell_page).replace("{{" + key + "}}", value)
    assert "{{" not in shell_page
    # The link changes with the file, so a browser never pairs a new page with an old cached style or script.
    shell_page = re.sub(r'"(site/[\w.]+\.(?:css|js))"', lambda m: f'"{m[1]}?v={hashlib.sha256((ROOT / m[1]).read_bytes()).hexdigest()[:8]}"', shell_page)
    (ROOT / f"{name}.html").write_text(shell_page, encoding="utf-8")
