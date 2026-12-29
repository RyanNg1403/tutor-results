// The small "?" beside a section title: highlights that section on the page and explains how to read it.
// Each entry: the part to highlight, then the Vietnamese and English text.
const HELP = {
  "home-citations": ["section", "Thanh xanh là Tutor, thanh xám là các hệ thống RAG. F1 càng cao thì trích dẫn càng đúng và đủ. Nút trắng mở câu trả lời và log của từng lần chạy.",
    "Blue is Tutor and grey is the RAG systems. A higher F1 means the citations are more accurate and complete. The white button opens the answers and the log of each run."],
  "home-style": ["section", "Trên 50% nghĩa là LLM chọn câu trả lời này nhiều hơn câu của Tutor không có hồ sơ. Nút trắng mở từng câu hỏi, các câu trả lời và lý do LLM chọn.",
    "Above 50%, the LLM picked this answer more often than the one from Tutor without a profile. The white button opens each question, its answers and why the LLM chose one."],
  "home-learning": ["section", "Thanh xám là điểm bài 1, thanh xanh là điểm bài 2 của cùng 34 sinh viên đã dùng Tutor. Chưa có nhóm đối chứng để so sánh. Nút trắng mở đề, đáp án, barem và điểm từng câu.",
    "Grey is test 1 and blue is test 2, for the same 34 students who used Tutor. There is no control group to compare with. The white button opens the questions, answer keys, rubrics and scores."],
  "redo": ["section", "Chép ba lệnh này vào terminal. Lệnh cuối báo từng bảng có khớp với số liệu trên trang hay không.",
    "Paste these three commands into a terminal. The last one reports whether each table matches the figures on this page."],

  "scores": [".block", "Mỗi hàng là một loại câu hỏi, mỗi cột là một hệ thống. Nút F1, Precision, Recall đổi độ đo của cả bảng. Số in xanh đậm là điểm cao nhất trong hàng. Bấm vào số mẫu để xem từng mẫu và log.",
    "Each row is a question type and each column a system. The F1, Precision and Recall buttons change the metric of the whole table. Bold blue marks the highest score in the row. Select a sample count to see the samples and their logs."],
  "ablation": [".block", "Mỗi phiên bản bỏ hoặc thay một thành phần của Tutor để biết thành phần đó đóng góp bao nhiêu. Phiên bản cuối dùng cặp mô hình Nemotron thay cho BM25 khi tìm học liệu.",
    "Each version removes or replaces one component of Tutor to see how much it contributes. The last one searches course materials with the Nemotron models instead of BM25."],
  "difference": [".block", "Số âm nghĩa là phiên bản đó có F1 thấp hơn Tutor. Nếu khoảng tin cậy chứa số 0 thì chưa thể kết luận hai bên khác nhau.",
    "A negative number means that version has a lower F1 than Tutor. If the confidence interval contains 0, the two cannot be said to differ."],
  "evidence": [".block", "Mỗi cột là một loại minh chứng, dòng “trên …” là tổng số minh chứng cần dẫn. Một minh chứng được tính khi có ít nhất một trích dẫn đúng.",
    "Each column is a kind of evidence, and “of …” is how many pieces should be cited. A piece counts when it has at least one correct citation."],
  "retrieval": [".block", "Phần nhạt là học liệu đã tìm thấy khi tra cứu, phần đậm là học liệu được dẫn đúng trong câu trả lời. Nhóm “Hỏi về bài thi” gồm ba loại: tìm phần cần ôn, giải thích lý do mất điểm và giải thích lỗi theo khái niệm. Với nhóm này, 444 trong 589 vị trí Tutor dẫn đúng đến từ liên kết học liệu có sẵn trong bài thi.",
    "The light part is the material found during search. The dark part is the material cited correctly in the answer. “About an exam” covers finding what to review, explaining lost points and explaining a mistake by concept. In that group, 444 of the 589 locations Tutor cited correctly came from material links already attached to the exam."],
  "usage": [".block", "Trung bình mỗi mẫu, riêng cột cuối là tổng của 500 mẫu. Thanh cho biết số input token, phần nhạt được đọc từ cache.",
    "Averages per sample, except the last column, which is the total for 500 samples. The bar shows input tokens, and the light part was read from cache."],

  "classes": [".block", "Mỗi hàng là một lớp: số sinh viên trong danh sách lớp và số sinh viên làm từng bài. Có sinh viên học hai lớp nên tổng cộng là 235 sinh viên.",
    "Each row is a class: students on the class list and students who took each test. Some students are in two classes, so there are 235 in total."],
  "learning-scores": [".block", "So điểm của cùng những sinh viên ở bài 1 và bài 2. Hai cột cuối chỉ tính các chủ đề có trong cả hai bài.",
    "Compares the same students on test 1 and test 2. The last two columns count only the topics in both tests."],
  "learning-topics": [".block", "Mỗi hàng là điểm trung bình của các sinh viên có điểm chủ đề đó ở cả hai bài, xếp theo chênh lệch giảm dần trong từng môn.",
    "Each row averages the students who have a score for that topic in both tests, sorted by change within each course."],
  "learning-asked": [".block", "Chỉ xét môn IT001, môn có sinh viên dùng Tutor nhiều nhất. Mỗi điểm là trung bình trên các chủ đề có trong cả hai bài của từng sinh viên.",
    "Covers only IT001, the course whose students used Tutor the most. Each score averages the topics in both tests over all its students."],
  "learning-asked-topics": [".block", "Các chủ đề có trong cả hai bài mà sinh viên đã hỏi Tutor giữa hai bài. Bấm vào mã số để xem điểm của sinh viên đó.",
    "The topics in both tests that each student asked Tutor about between them. Select a code to see that student’s scores."],
  "learning-students": [".block", "Mỗi hàng là một sinh viên với mã số ngẫu nhiên. Bấm vào một hàng để xem điểm từng chủ đề và từng câu của sinh viên đó.",
    "Each row is a student under a random code. Select a row to see that student’s scores by topic and by question."],

  "comparison": [".block", "Chọn phép so sánh bằng các nút phía trên bảng. Thắng nghĩa là được LLM chọn trong cả hai lần chấm. Bấm vào số câu để xem từng câu hỏi của nhóm đó.",
    "Choose a comparison with the buttons above the table. A win means the LLM chose it in both judgments. Select a question count to see the questions of that group."],
  "profiles": [".block", "Mỗi cột là một môn. Bảng cho biết hồ sơ được tạo từ bao nhiêu video, slide và giữ lại bao nhiêu đặc điểm.",
    "Each column is a course. The table shows how many videos and slides each profile was built from and how many traits were kept."],
  "aspects": [".block", "Trong mỗi ô, số đầu là đặc điểm được giữ lại sau khi kiểm tra, số sau là đặc điểm được trích xuất.",
    "In each cell, the first number is the traits kept after checking and the second is the traits extracted."],

  "samples": [".filters", "Tìm theo từ trong câu hỏi, loại câu hỏi hoặc lớp. Ô cuối chọn cấu hình để hiện điểm F1. Sau đó bấm vào một mẫu để xem câu trả lời và log.",
    "Search the question text, or choose a question type or class. The last box sets whose F1 is shown. Then select a sample to see its answers and logs."],
  "questions": [".filters", "Tìm theo từ trong câu hỏi, loại câu hỏi hoặc môn. Ô cuối chọn phép so sánh. Sau đó bấm vào một câu hỏi để xem các câu trả lời.",
    "Search the question text, or choose a question type or course. The last box sets the comparison. Then select a question to see its answers."],

  "exam-questions": [".filters", "Tìm theo từ trong câu hỏi, loại câu hỏi, môn hoặc bài. Số bên phải là điểm trung bình trên điểm tối đa của câu.",
    "Search the question text, or choose a question type, course or test. The number on the right is the average score out of the question’s maximum."],
  "exam-choices": ["section", "Phương án màu xanh là đáp án đúng. Số bên phải là số sinh viên đã chọn phương án đó.",
    "Green options are correct. The number on the right is how many students chose that option."],
  "exam-rubric": ["section", "Mỗi hàng là một tiêu chí chấm, kèm điểm trung bình sinh viên đạt được trên điểm tối đa.",
    "Each row is one grading criterion, with the average points students got out of the maximum."],
  "student-topics": ["section", "Chủ đề có trong cả hai bài, xếp theo chênh lệch giảm dần. Mỗi điểm là trung bình của các câu hỏi về chủ đề đó, theo thang 10.",
    "Topics in both tests, sorted by change. Each score is the average over the questions on that topic, out of 10."],
  "student-questions": ["section", "Điểm từng câu của hai bài, kèm chủ đề. Hai bài có câu hỏi khác nhau nên không so từng câu. Bấm vào một câu để xem đề và đáp án.",
    "The score on every question, with its topics. The two tests have different questions, so they are not compared one by one. Select a question to see it with its answer key."],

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
