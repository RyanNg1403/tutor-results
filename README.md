# Kết quả thực nghiệm của Tutor

[English](README.en.md)

Trang kết quả: https://ryanng1403.github.io/tutor-results/

Repository này chứa kết quả chi tiết của hai thực nghiệm trong khóa luận:

- **Dẫn chứng học liệu (mục 5.1):** điểm trích dẫn, số minh chứng tìm thấy và dẫn đúng, số token và chi phí LLM trên bộ dữ liệu gốc gồm 500 mẫu.
- **Cách diễn đạt theo giảng viên (mục 5.3):** kết quả so sánh Tutor có hồ sơ giảng viên với Tutor không có hồ sơ trên 136 câu hỏi.

Dữ liệu chỉ gồm số tổng và số trung bình, không có tin nhắn hay kết quả của từng sinh viên.

## Các tệp

- `data/`: số liệu dạng CSV.
- `template.html`, `shell.html`, `style.css`, `page.js`: nội dung và giao diện của trang.
- `build.py`: tạo `index.html` từ `data/` bằng lệnh `python3 build.py`.

Phông chữ Encode Sans dùng giấy phép SIL Open Font License (`fonts/OFL.txt`).
