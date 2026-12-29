# Kết quả thực nghiệm của Tutor

[English](README.en.md)

Trang kết quả: https://ryanng1403.github.io/tutor-results/

Repository này chứa số liệu, dữ liệu, log và mã nguồn của ba thực nghiệm trong khóa luận:

- **Dẫn chứng học liệu của Tutor (mục 5.1):** tám cấu hình trả lời 500 mẫu của bộ dữ liệu gốc.
- **Đánh giá triển khai (mục 5.2):** điểm của 34 sinh viên trước và sau khi dùng Tutor.
- **Đánh giá cách diễn đạt của Tutor (mục 5.3):** Tutor có và không có hồ sơ giảng viên trả lời 136 câu hỏi.

## Ba thực nghiệm

**Dẫn chứng học liệu của Tutor.** Ba hệ thống nhận cùng một tin nhắn nhưng tìm học liệu theo ba cách khác nhau. Trích dẫn trong câu trả lời được đối chiếu với ground truth để tính precision, recall và F1.

![RAG truyền thống tìm một lần, agentic RAG tìm vector qua nhiều vòng, Tutor dùng đồ thị tri thức, bài thi đã chấm và tìm kiếm BM25](site/figures/ba-he-thong.png)

**Đánh giá triển khai.** Ba lớp do cùng một giảng viên phụ trách, tổng cộng 235 sinh viên vì có sinh viên học hai lớp. Mỗi lớp có hai bài kiểm tra quá trình.

| Lớp | Môn | Sinh viên | Làm bài 1 | Làm bài 2 |
| :--- | :--- | ---: | ---: | ---: |
| CS116.R11 | Lập trình Python cho máy học | 79 | 71 | 60 |
| CS116.R12 | Lập trình Python cho máy học | 79 | 67 | 54 |
| IT001.R19 | Nhập môn lập trình | 80 | 68 | 68 |

Dữ liệu điểm chỉ gồm 34 sinh viên làm cả hai bài và có nhắn tin cho Tutor trong khoảng thời gian giữa hai bài. Các sinh viên khác không có trong dữ liệu này. Chưa có nhóm đối chứng nên chưa thể kết luận điểm tăng là nhờ Tutor.

**Đánh giá cách diễn đạt của Tutor.** LLM đọc hai câu trả lời cho cùng một câu hỏi rồi chọn câu gần cách giảng của giảng viên hơn. Mỗi cặp được chấm hai lần, lần sau đảo thứ tự hai câu.

![Hai câu trả lời đặt cạnh nhau và lý do LLM chọn câu của Tutor có hồ sơ](site/figures/so-sanh-dien-dat.png)

## Tính lại mọi số liệu

Chỉ cần Python 3.10 trở lên, không cần API key.

```bash
git clone --depth 1 https://github.com/RyanNg1403/tutor-results
cd tutor-results
python3 reproduce.py
```

Lệnh cuối chấm lại 4.000 câu trả lời đã lưu, tính lại điểm hai bài kiểm tra, đếm lại 720 lượt so sánh rồi đối chiếu với 13 tệp CSV trong `data/`. Riêng chi phí tạo ba hồ sơ giảng viên là số ước tính ghi sẵn trong `reproduce.py`.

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
| `data/kiem-tra/` | Đề, đáp án, barem và điểm của 34 sinh viên ở hai bài kiểm tra |
| `runs/<cấu hình>/<mã mẫu>.json.gz` | Log của từng lần chạy: từng lần gọi công cụ và kết quả, câu trả lời, token |
| `style/` | Câu hỏi, câu trả lời, kết quả so sánh và hồ sơ giảng viên |
| `code/` | Mã nguồn của Tutor, các hệ thống RAG, cách chấm và thực nghiệm diễn đạt |
| `site/` | Mã nguồn của trang kết quả |

Trong `data/kiem-tra/`, `de-thi.json` chứa câu hỏi, đáp án và barem. Các tệp CSV chứa điểm từng câu kèm phương án đã chọn, điểm từng chủ đề, điểm từng tiêu chí và các chủ đề sinh viên IT001 đã hỏi Tutor. Mã câu hỏi `CS116-1A-11` là câu 11, đề A, bài 1 của môn CS116. Sinh viên được thay bằng mã số ngẫu nhiên. Ảnh chụp bài thi, câu trả lời tự luận và nhận xét khi chấm không được công bố.

System prompt của Tutor nằm trong `code/tutor/infrastructure/configs/v1.json`, của agentic RAG nằm trong `code/benchmark/grounding_run.py`. Log của RAG truyền thống có sẵn toàn bộ prompt.

Xem một log bằng lệnh `gunzip -c runs/tutor/rqa-0003.json.gz | python3 -m json.tool`. Tệp slide gốc nằm trong mục [Releases](https://github.com/RyanNg1403/tutor-results/releases/tag/slides).
