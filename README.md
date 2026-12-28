# Kết quả thực nghiệm của Tutor

[English](README.en.md)

Trang kết quả: https://ryanng1403.github.io/tutor-results/

Repository này chứa số liệu, dữ liệu, log và mã nguồn của hai thực nghiệm trong khóa luận:

- **Dẫn chứng học liệu (mục 5.1):** tám cấu hình trả lời 500 mẫu của bộ dữ liệu gốc.
- **Cách diễn đạt theo giảng viên (mục 5.3):** Tutor có và không có hồ sơ giảng viên trả lời 136 câu hỏi.

## Hai thực nghiệm

**Dẫn chứng học liệu.** Ba hệ thống nhận cùng một tin nhắn nhưng tìm học liệu theo ba cách khác nhau. Trích dẫn trong câu trả lời được đối chiếu với ground truth để tính precision, recall và F1.

![RAG truyền thống tìm một lần, agentic RAG tìm vector qua nhiều vòng, Tutor dùng đồ thị tri thức, bài thi đã chấm và tìm kiếm BM25](site/figures/ba-he-thong.png)

**Cách diễn đạt theo giảng viên.** LLM đọc hai câu trả lời cho cùng một câu hỏi rồi chọn câu gần cách giảng của giảng viên hơn. Mỗi cặp được chấm hai lần, lần sau đảo thứ tự hai câu.

![Hai câu trả lời đặt cạnh nhau và lý do LLM chọn câu của Tutor có hồ sơ](site/figures/so-sanh-dien-dat.png)

## Tính lại mọi số liệu

Chỉ cần Python 3.10 trở lên, không cần API key.

```bash
git clone --depth 1 https://github.com/RyanNg1403/tutor-results
cd tutor-results
python3 reproduce.py
```

```mermaid
flowchart LR
  A["500 mẫu<br><code>data/dataset/</code>"] -->|tám cấu hình trả lời| B["4.000 câu trả lời và log<br><code>runs/</code>"]
  C["136 câu hỏi<br><code>style/questions/</code>"] -->|LLM so từng cặp câu trả lời| D["720 lượt so sánh<br><code>style/judgments/</code>"]
  B -->|chấm trích dẫn| E["Chín bảng kết quả<br><code>data/*.csv</code>"]
  D -->|đếm thắng, hòa, thua| E
```

Lệnh cuối chấm lại 4.000 câu trả lời đã lưu, đếm lại 720 lượt so sánh rồi đối chiếu với chín tệp CSV trong `data/`. Riêng chi phí tạo ba hồ sơ giảng viên là số ước tính ghi sẵn trong `reproduce.py`.

## Gọi lại mô hình

Cần [uv](https://docs.astral.sh/uv/) và OpenAI API key. Chi phí tính vào tài khoản của bạn.

```bash
export OPENAI_API_KEY=...
uv run rerun.py rag --limit 10
uv run rerun.py style --limit 10
```

- `rag`: RAG truyền thống trả lời lại từ prompt và kết quả tìm kiếm đã lưu. Thêm `--search qwen` để dùng kết quả tìm kiếm của Qwen3-VL.
- `style`: viết lại câu trả lời theo hồ sơ giảng viên và so sánh lại.

Bỏ `--limit` để chạy toàn bộ 500 mẫu hoặc 136 câu hỏi. Kết quả nằm trong `rerun/`. Mỗi lần gọi, mô hình có thể trả lời khác nhau nên điểm mới sẽ lệch một chút.

Tutor và agentic RAG gọi công cụ trong lúc trả lời, nên chạy lại hai hệ thống này cần thêm cơ sở dữ liệu của ExamForge và GPU để tìm kiếm. Mã nguồn nằm trong `code/`, log đầy đủ nằm trong `runs/`.

## Các thư mục

| Đường dẫn | Nội dung |
| :--- | :--- |
| `data/*.csv` | Các bảng kết quả |
| `data/dataset/` | 500 mẫu và ground truth |
| `data/corpus/` | Học liệu và bài thi mà các hệ thống tra cứu |
| `runs/<cấu hình>/<mã mẫu>.json.gz` | Log của từng lần chạy: từng lần gọi công cụ và kết quả, câu trả lời, token |
| `style/` | Câu hỏi, câu trả lời, kết quả so sánh và hồ sơ giảng viên |
| `code/` | Mã nguồn của Tutor, các hệ thống RAG, cách chấm và thực nghiệm diễn đạt |
| `site/` | Mã nguồn của trang kết quả |

System prompt của Tutor nằm trong `code/tutor/infrastructure/configs/v1.json`, của agentic RAG nằm trong `code/benchmark/grounding_run.py`. Log của RAG truyền thống có sẵn toàn bộ prompt.

Xem một log bằng lệnh `gunzip -c runs/tutor/rqa-0003.json.gz | python3 -m json.tool`. Tệp slide gốc nằm trong mục [Releases](https://github.com/RyanNg1403/tutor-results/releases/tag/slides).

## Dựng lại trang

```bash
python3 site/make_data.py
python3 site/build.py
python3 -m http.server
```

Lệnh đầu tạo dữ liệu cho trang từ `runs/` và `style/`, lệnh thứ hai tạo các tệp HTML. Trang mở tại http://localhost:8000.

## Giấy phép của thư viện

Phông chữ Be Vietnam Pro dùng SIL Open Font License. KaTeX và marked dùng MIT. DOMPurify dùng Apache 2.0 hoặc MPL 2.0. Giấy phép nằm cạnh từng thư viện trong `site/fonts/` và `site/vendor/`.
