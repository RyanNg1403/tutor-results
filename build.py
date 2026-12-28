"""Build index.html from the summary files in data/. Usage: python3 build.py"""
import csv
from collections import defaultdict
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
REPO = "https://github.com/RyanNg1403/tutor-citation-results"
SYSTEMS = ["RAG truyền thống (Nemotron)", "RAG truyền thống (Qwen3-VL)", "Agentic RAG (Nemotron)", "Agentic RAG (Qwen3-VL)", "Tutor"]
VERSIONS = ["Tutor", "Không có đồ thị tri thức", "Không có progressive disclosure", "Dùng embedding và rerank"]
ALL = SYSTEMS + VERSIONS[1:]
EXAM = {"Tìm phần cần ôn", "Giải thích lý do mất điểm", "Giải thích lỗi theo khái niệm"}


def read(name):
    with open(HERE / "data" / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def vi(x, digits=0):
    s = f"{float(x):,.{digits}f}"
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    return s.replace(",", " ").replace(".", ",").replace(" ", ".").replace("-", "−")


def bar(v, cls=""):
    return f'<span class="bar {cls}"><i style="--v:{float(v):.2f}"></i></span>'


def marked(text, best):
    return f"<mark>{text}</mark>" if best else f"<span>{text}</span>"


def head(name):
    base, _, rest = name.partition(" (")
    return escape(base) + (f"<small>{escape(rest.rstrip(')'))}</small>" if rest else "")


def scores(systems, key):
    rows = defaultdict(dict)
    for r in read("diem-trich-dan"):
        if r["cau_hinh"] in systems:
            rows[r["loai_cau_hoi"]][r["cau_hinh"]] = r
    out = [f'<fieldset class="switch" data-for="{key}" aria-label="Chọn độ đo">']
    for i, (k, label) in enumerate([("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]):
        out.append(f'<label><input type="radio" name="{key}" value="{k}"{" checked" if not i else ""}><span>{label}</span></label>')
    out.append(f'</fieldset><div class="scroll" tabindex="0" role="region" aria-label="Bảng điểm"><table id="{key}" class="scores"><thead><tr><th scope="col">Loại câu hỏi</th>')
    out += [f'<th scope="col"{" class=own" if s == "Tutor" else ""}>{head(s)}</th>' for s in systems]
    out.append("</tr></thead><tbody>")
    for t, cells in rows.items():
        n = cells[systems[0]]["so_mau"]
        top = max(vi(c["f1"], 1).rjust(6) for c in cells.values()).strip()
        out.append(f'<tr{" class=sum" if t == "Tổng thể" else ""}><th scope="row">{t}<small>{n} mẫu</small></th>')
        for s in systems:
            c = cells[s]
            data = " ".join(f'data-{k}="{float(c[k]):.4f}"' for k in ("f1", "precision", "recall"))
            f = vi(c["f1"], 1)
            out.append(f'<td{" class=own" if s == "Tutor" else ""} data-name="{escape(s)}" {data}>{marked(f, f == top)}{bar(c["f1"])}</td>')
        out.append("</tr>")
    return "".join(out) + "</tbody></table></div>"


def row(name, cells):
    cls = {"Tutor": "own", ALL[5]: "gap"}.get(name)
    return f'<tr{f" class={cls}" if cls else ""}><th scope="row">{head(name)}</th>{"".join(cells)}</tr>'


def differences():
    body = "".join(
        f'<tr><th scope="row">{r["phien_ban"]}</th><td class="num">{vi(r["chenh_lech_f1"], 1)}</td><td class="num">từ {vi(r["can_duoi_95"], 1)} đến {vi(r["can_tren_95"], 1)}</td></tr>'
        for r in read("chenh-lech-f1"))
    return f'<div class="scroll"><table class="small"><caption>Chênh lệch F1 so với Tutor (điểm phần trăm)</caption><thead><tr><th scope="col">Phiên bản</th><th scope="col" class="num">Chênh lệch</th><th scope="col" class="num">Khoảng tin cậy 95%</th></tr></thead><tbody>{body}</tbody></table></div>'


def evidence():
    d, total = defaultdict(dict), {}
    for r in read("minh-chung-dan-dung"):
        d[r["cau_hinh"]][r["loai_minh_chung"]] = int(r["dan_dung"])
        total[r["loai_minh_chung"]] = int(r["tong_trong_ground_truth"])
    ths = "".join(f'<th scope="col">{k}<small>trên {vi(n)}</small></th>' for k, n in total.items())
    best = {k: max(x[k] for x in d.values()) for k in total}
    body = "".join(row(s, [f"<td>{marked(vi(d[s][k]), d[s][k] == best[k])}{bar(100 * d[s][k] / n)}</td>" for k, n in total.items()]) for s in ALL)
    return f'<div class="scroll" tabindex="0" role="region" aria-label="Minh chứng dẫn đúng"><table><caption>Số minh chứng được dẫn đúng</caption><thead><tr><th scope="col">Cấu hình</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>'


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
    ths = "".join(f'<th scope="col">{g}<small>trên {vi(d["Tutor", g][0])}</small></th>' for g in groups)
    body = ""
    for s in SYSTEMS:
        cells = []
        for g in groups:
            n, found, hit = d[s, g]
            cells.append(f'<td>{vi(found)} / {vi(hit)}<span class="bar two"><i style="--v:{100 * found / n:.2f}"></i><i style="--v:{100 * hit / n:.2f}"></i></span></td>')
        body += row(s, cells + [f'<td class="num">{vi(x)}</td>' for x in c[s]])
    return ('<div class="scroll" tabindex="0" role="region" aria-label="Log truy xuất"><table><caption>Vị trí học liệu tìm thấy / dẫn đúng</caption>'
            f'<thead><tr><th scope="col">Cấu hình</th>{ths}<th scope="col" class="num">Số trích dẫn<small>cả 500 mẫu</small></th><th scope="col" class="num">Trích dẫn sai<small>cả 500 mẫu</small></th></tr></thead><tbody>{body}</tbody></table></div>'
            '<ul class="key" style="margin-top:16px"><li class="light">Tìm thấy trong log truy xuất</li><li>Dẫn đúng trong câu trả lời</li></ul>')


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
    ths = "".join(f'<th scope="col" class="num">{h}</th>' for h in ("Input token", "Đọc từ cache", "Không đọc từ&nbsp;cache", "Output token", "Số lần gọi&nbsp;LLM", "USD mỗi&nbsp;mẫu", "USD tổng"))
    return ('<ul class="key"><li class="light">Input token đọc từ cache</li><li>Input token không đọc từ cache</li></ul>'
            f'<div class="scroll" tabindex="0" role="region" aria-label="Token và chi phí"><table class="usage"><thead><tr><th scope="col">Cấu hình</th><th scope="col">Input token mỗi mẫu</th>{ths}</tr></thead><tbody>{body}</tbody></table></div>')


page = (HERE / "template.html").read_text(encoding="utf-8")
for key, value in {"SCORES": scores(SYSTEMS, "cau-hinh"), "ABLATION": scores(VERSIONS, "phien-ban"), "DIFF": differences(),
                   "EVIDENCE": evidence(), "RETRIEVAL": retrieval(), "USAGE": usage(), "REPO": REPO}.items():
    page = page.replace("{{" + key + "}}", value)
assert "{{" not in page
(HERE / "index.html").write_text(page, encoding="utf-8")
