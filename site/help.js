// The small "?" beside a section title: highlights that section on the page and explains how to read it.
// Each entry: the part to highlight, then the Vietnamese and English text.
const HELP = {
  "home-citations": ["section", "Thanh xanh là Tutor, thanh xám là các hệ thống RAG. F1 càng cao thì trích dẫn càng đúng và đủ. Nút trắng mở câu trả lời và log của từng lần chạy.",
    "Blue is Tutor and grey is the RAG systems. A higher F1 means the citations are more accurate and complete. The white button opens the answers and the log of each run."],
  "home-style": ["section", "Trên 50% nghĩa là LLM chọn câu trả lời này nhiều hơn câu của Tutor không có hồ sơ. Nút trắng mở từng câu hỏi, các câu trả lời và lý do LLM chọn.",
    "Above 50%, the LLM picked this answer more often than the one from Tutor without a profile. The white button opens each question, its answers and why the LLM chose one."],
  "redo": ["section", "Chép ba lệnh này vào terminal. Lệnh cuối báo từng bảng có khớp với số liệu trên trang hay không.",
    "Paste these three commands into a terminal. The last one reports whether each table matches the figures on this page."],

  "scores": [".block", "Mỗi hàng là một loại câu hỏi, mỗi cột là một hệ thống. Nút F1, Precision, Recall đổi độ đo của cả bảng. Bấm vào số mẫu để xem từng mẫu và log.",
    "Each row is a question type and each column a system. The F1, Precision and Recall buttons change the metric of the whole table. Select a sample count to see the samples and their logs."],
  "ablation": [".block", "So điểm của Tutor với từng phiên bản để biết mỗi thành phần đóng góp bao nhiêu.",
    "Compare Tutor with each version to see how much each component contributes."],
  "difference": [".block", "Số âm nghĩa là phiên bản đó có F1 thấp hơn Tutor. Nếu khoảng tin cậy chứa số 0 thì chưa thể kết luận hai bên khác nhau.",
    "A negative number means that version has a lower F1 than Tutor. If the confidence interval contains 0, the two cannot be said to differ."],
  "evidence": [".block", "Mỗi cột là một loại minh chứng, dòng “trên …” là tổng số minh chứng cần dẫn. Thanh càng dài thì dẫn đúng càng nhiều.",
    "Each column is a kind of evidence, and “of …” is how many pieces should be cited. A longer bar means more were cited correctly."],
  "retrieval": [".block", "Phần nhạt là học liệu đã tìm thấy khi tra cứu, phần đậm là học liệu được dẫn đúng trong câu trả lời.",
    "The light part is the material found during search. The dark part is the material cited correctly in the answer."],
  "usage": [".block", "Thanh cho biết số input token mỗi mẫu. Phần nhạt được đọc từ cache.",
    "The bar shows the input tokens per sample. The light part was read from cache."],

  "comparison": [".block", "Chọn phép so sánh bằng các nút phía trên bảng. Bấm vào số câu để xem từng câu hỏi của nhóm đó.",
    "Choose a comparison with the buttons above the table. Select a question count to see the questions of that group."],
  "profiles": [".block", "Mỗi cột là một môn. Bảng cho biết hồ sơ được tạo từ bao nhiêu video, slide và giữ lại bao nhiêu đặc điểm.",
    "Each column is a course. The table shows how many videos and slides each profile was built from and how many traits were kept."],
  "aspects": [".block", "Trong mỗi ô, số đầu là đặc điểm được giữ lại sau khi kiểm tra, số sau là đặc điểm được trích xuất.",
    "In each cell, the first number is the traits kept after checking and the second is the traits extracted."],

  "samples": [".filters", "Tìm theo từ trong câu hỏi, loại câu hỏi hoặc lớp. Ô cuối chọn cấu hình để hiện điểm F1. Sau đó bấm vào một mẫu để xem câu trả lời và log.",
    "Search the question text, or choose a question type or class. The last box sets whose F1 is shown. Then select a sample to see its answers and logs."],
  "questions": [".filters", "Tìm theo từ trong câu hỏi, loại câu hỏi hoặc môn. Ô cuối chọn phép so sánh. Sau đó bấm vào một câu hỏi để xem các câu trả lời.",
    "Search the question text, or choose a question type or course. The last box sets the comparison. Then select a question to see its answers."],

  "truth": ["section", "Các minh chứng câu trả lời cần dẫn. Màu xanh là minh chứng đã được dẫn đúng. Bấm vào để xem nội dung.",
    "The evidence the answer should cite. Green items were cited correctly. Select one to see it."],
  "configurations": [".pick", "Tám cấu hình cùng trả lời câu hỏi này. Bấm vào một cấu hình để xem câu trả lời và log của nó.",
    "Eight configurations answered this question. Select one to see its answer and log."],
  "answer": ["section", "Trích dẫn đúng có màu xanh, sai có màu đỏ. Bấm vào để mở slide, video hoặc bài thi được dẫn.",
    "Correct citations are green and wrong ones are red. Select one to open the slide, video or exam it points to."],
  "steps": ["section", "Mỗi dòng là một bước của lần chạy, chẳng hạn một lần gọi công cụ. Bấm vào để xem chi tiết. Tệp tải về chứa toàn bộ log.",
    "Each line is one step of the run, such as a tool call. Select it to see the details. The download holds the whole log."],

  "versions": [".pick", "Mỗi dòng là một loại câu trả lời được so với Tutor không có hồ sơ, kèm kết quả.",
    "Each line is one kind of answer compared with Tutor without a profile, with its result."],
  "pair": ["section", "LLM chấm đọc hai câu này mà không biết câu nào của phiên bản nào.",
    "The LLM judge reads both answers without knowing which version wrote which."],
  "judgments": ["section", "Mỗi cặp được chấm hai lần, lần sau đảo thứ tự A và B. Lý do được giữ nguyên bằng tiếng Anh như trong log.",
    "Each pair is judged twice, with A and B swapped the second time. The reasons appear exactly as logged."],
};

const explain = (button, key) => {
  const [area, vi, english] = HELP[key], target = area === ".filters" ? document.querySelector(area) : button.closest(area);
  const spot = h("div.spot"), panel = h("div.tip-panel", {}, h("p", {id: "tip-text"}, t(vi, english)), h("button.btn.main", {type: "button", onclick: () => dialog.close()}, t("Đã hiểu", "Got it")));
  const dialog = h("dialog.tip", {"aria-labelledby": "tip-text", onclick: e => panel.contains(e.target) || dialog.close(), onclose: () => { removeEventListener("scroll", follow); removeEventListener("resize", place); dialog.remove(); }}, spot, panel);
  const GAP = 20, EDGE = 12;
  const room = () => {
    const r = target.getBoundingClientRect(), W = root.clientWidth, H = innerHeight, w = panel.offsetWidth, tall = panel.offsetHeight;
    const fits = r.top >= EDGE && r.bottom <= H - EDGE;
    return {r, W, H, w, tall, right: fits && W - r.right >= w + GAP + EDGE, left: fits && r.left >= w + GAP + EDGE, below: r.top >= EDGE && H - r.bottom >= tall + GAP + EDGE, above: r.bottom <= H - EDGE && r.top >= tall + GAP + EDGE};
  };
  function place() {
    const {r, W, H, w, tall, right, left, below, above} = room();
    const pinned = !(right || left || below || above);  // too tall for the window: the panel sits at the bottom and the highlight ends above it
    const x0 = Math.max(r.left - 10, 6), x1 = Math.min(r.right + 10, W - 6), y0 = Math.max(r.top - 10, 6), y1 = pinned ? H - tall - GAP - EDGE : Math.min(r.bottom + 10, H - 6);
    Object.assign(spot.style, {left: x0 + "px", top: y0 + "px", width: x1 - x0 + "px", height: Math.max(y1 - y0, 0) + "px"});
    const x = right ? r.right + GAP : left ? r.left - GAP - w : Math.min(Math.max(r.left, EDGE), W - w - EDGE);
    const y = right || left ? Math.min(r.top, H - tall - EDGE) : below ? r.bottom + GAP : above ? r.top - GAP - tall : H - tall - EDGE;
    Object.assign(panel.style, {left: x + "px", top: y + "px"});
  }
  let opened;
  const follow = () => Math.abs(scrollY - opened) > 8 ? dialog.close() : place();  // scrolling away closes the explanation
  document.body.append(dialog);
  dialog.showModal();
  const now = room();
  if (!(now.right || now.left || now.below || now.above)) scrollBy({top: now.r.top - 28, behavior: "instant"});
  opened = scrollY;
  place();
  addEventListener("scroll", follow, {passive: true});
  addEventListener("resize", place);
};
const help = key => {
  const button = h("button.help", {type: "button", "aria-haspopup": "dialog", "aria-label": t("Giải thích phần này", "Explain this section"), onclick: () => explain(button, key)}, "?");
  return button;
};
$$("[data-help]").forEach(x => x.append(help(x.dataset.help)));
onLanguage.push(() => $$(".help").forEach(b => b.setAttribute("aria-label", t("Giải thích phần này", "Explain this section"))));
