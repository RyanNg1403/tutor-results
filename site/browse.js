// The seven pages that read the saved data: samples, sample, questions, question, exam-questions, exam-question, student.
const app = document.getElementById("app"), REPO = "https://github.com/RyanNg1403/tutor-results";
const param = (k, d = "") => new URLSearchParams(location.search).get(k) ?? d;
const setParams = (o, push) => {
  const url = new URL(location);
  for (const [k, v] of Object.entries(o)) v ? url.searchParams.set(k, v) : url.searchParams.delete(k);
  history[push ? "pushState" : "replaceState"](null, "", url);
};
const href = (name, o) => `${name}.html?${new URLSearchParams(Object.entries(o).filter(([, v]) => v))}`;
const cache = {};
const get = path => cache[path] ??= fetch(path).then(async r => {
  if (!r.ok) throw new Error(path);
  if (!path.endsWith(".gz")) return r.json();
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes));
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
}).catch(e => { delete cache[path]; throw e; });

const TYPES = {1: ["Xác định điểm yếu", "Identifying weak topics"], 2: ["Tìm phần cần ôn", "Finding what to review"], 3: ["Giải thích lý do mất điểm", "Explaining lost points"],
  6: ["Giải thích lỗi theo khái niệm", "Explaining a mistake by concept"], 7: ["Nhận diện khái niệm", "Recognising a concept"], 8: ["Giải thích chuyên sâu", "In-depth explanation"]};
const RUNS = {"tutor": ["Tutor", "Tutor"], "agentic-qwen": ["Agentic RAG (Qwen3-VL)"], "agentic-nemotron": ["Agentic RAG (Nemotron)"],
  "rag-qwen": ["RAG truyền thống (Qwen3-VL)", "Traditional RAG (Qwen3-VL)"], "rag-nemotron": ["RAG truyền thống (Nemotron)", "Traditional RAG (Nemotron)"],
  "tutor-no-graph": ["Không có đồ thị tri thức", "No knowledge graph"], "tutor-no-disclosure": ["Không có progressive disclosure", "No progressive disclosure"],
  "tutor-embedding": ["Dùng embedding và rerank", "Embedding and reranking"]};
const ORDER = ["rag-nemotron", "rag-qwen", "agentic-nemotron", "agentic-qwen", "tutor", "tutor-no-graph", "tutor-no-disclosure", "tutor-embedding"];
const KINDS = {topics: ["Chủ đề", "Topic"], answers: ["Câu trả lời đã chấm", "Graded answer"], slides: ["Slide", "Slides"], videos: ["Video", "Video"], notebooks: ["Notebook", "Notebook"]};
const ASPECTS = {way_of_explaining: ["Giải thích", "Explanation"], terminology: ["Thuật ngữ", "Terminology"], examples_and_analogies: ["Ví dụ", "Example"], emphasis: ["Điểm cần nhấn mạnh", "Emphasis"]};
const SETS = {"own": ["Tutor dùng hồ sơ của chính môn học", "Tutor with the course’s own profile"], "other-course": ["Tutor dùng hồ sơ môn khác của cùng giảng viên", "Tutor with the profile of the lecturer’s other course"], "lecturer": ["Lời giảng thật của giảng viên", "The lecturer’s real words"]};
const OUTCOME = [["Thua", "Loss"], ["Hòa", "Tie"], ["Thắng", "Win"]];
const FORMS = {trac_nghiem: ["Trắc nghiệm", "Multiple choice"], tu_luan: ["Tự luận", "Essay"]};
const TESTS = {"": ["Tất cả", "All"], 1: ["Bài 1", "Test 1"], 2: ["Bài 2", "Test 2"]};
const say = pair => t(pair[0], pair[1] ?? pair[0]);
const paper = id => { const [, course, test, version, n] = id.match(/^(\w+)-(\d)(\w)-(\d+)$/); return t(`${course}, bài ${test}, đề ${version}, câu ${+n}`, `${course}, test ${test}, version ${version}, question ${+n}`); };
const crumbs = (...links) => h("nav.crumbs", {}, links.map(([text, to]) => to ? h("a", {href: to}, text) : h("span", {}, text)));
const bar = v => h("span.bar", {}, h("i", {style: `--v:${v}`}));

// ---- lists
const LISTS = {
  samples: {
    file: "site/data/samples.json", item: "sample", unit: ["mẫu", "samples"], title: ["500 mẫu của bộ dữ liệu gốc", "The 500 Source Grounding samples"],
    parent: [["Dẫn chứng học liệu của Tutor", "Tutor’s citations of course materials"], "citations.html"],
    types: TYPES, third: {name: "run", label: ["Điểm F1 của", "F1 of"], options: RUNS, first: "tutor"},
    value: (row, run) => { const v = row[4][ORDER.indexOf(run)]; return ["F1 " + num(v, 1), bar(v)]; },
  },
  questions: {
    file: "site/data/questions.json", item: "question", unit: ["câu hỏi", "questions"], title: ["136 câu hỏi so sánh cách diễn đạt", "The 136 style questions"],
    parent: [["Đánh giá cách diễn đạt của Tutor", "Evaluation of Tutor’s wording"], "style.html"],
    types: ASPECTS, third: {name: "set", label: ["Kết quả của", "Result of"], options: SETS, first: "own"},
    value: (row, set) => { const v = row[4][Object.keys(SETS).indexOf(set)]; return [v == null ? t("Không so", "Not run") : say(OUTCOME[v])]; },
  },
  "exam-questions": {
    file: "site/data/exam-questions.json", item: "exam-question", unit: ["câu hỏi", "questions"], title: ["164 câu hỏi của hai bài kiểm tra", "The 164 test questions"],
    parent: [["Đánh giá triển khai", "Pilot evaluation"], "learning.html"],
    types: FORMS, third: {name: "test", label: ["Bài kiểm tra", "Test"], options: TESTS, first: ""},
    where: row => paper(row[0]),
    value: row => { const [, got, max] = row[4]; return [`${num(got, 2)} / ${num(max, 2)}`, bar(100 * got / max)]; },
  },
};
const plain = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/gi, "d").toLowerCase();
const wanted = (rows, courses) => {
  const type = param("type"), course = param("course"), words = plain(param("q")).split(/\s+/).filter(Boolean);
  const n = page.startsWith("question") ? Object.keys(SETS).indexOf(param("set", "own")) : -1;  // leave out questions without this comparison
  const test = page.startsWith("exam") && param("test");
  return rows.filter(r => (n < 0 || r[4][n] != null) && (!test || r[4][0] == test) && (!type || r[1] == type) && (!course || r[2] === course) && words.every(w => plain(r[3] + " " + r[0]).includes(w)));
};
let shown = 40;
async function list(L) {
  const rows = await get(L.file), T3 = L.third;
  const body = h("div");
  const draw = () => {
    const found = wanted(rows), third = param(T3.name, T3.first), keep = {type: param("type"), course: param("course"), q: param("q"), [T3.name]: param(T3.name)};
    body.replaceChildren(
      h("p.count", {role: "status"}, `${found.length} ${say(L.unit)}`),
      found.length ? h("ul.rows", {}, found.slice(0, shown).map(r => h("li", {}, h("a", {href: href(L.item, {id: r[0], ...keep})},
        h("span.q", {}, tex(r[3])), h("span.m", {}, say(L.types[r[1]])), h("span.m", {}, L.where ? L.where(r) : r[2]), h("span.v", {}, L.value(r, third))))))
        : h("p.empty", {}, t("Không có kết quả. Hãy bỏ bớt bộ lọc.", "Nothing matches. Remove a filter.")),
      found.length > shown ? h("p.more", {}, h("button.btn", {type: "button", onclick: () => { shown += 60; draw(); }}, t("Hiện thêm", "Show more"))) : "");
    carry(body);
  };
  const change = (name, first) => e => { setParams({[name]: e.target.value === first ? "" : e.target.value}); shown = 40; draw(); };
  const select = (name, label, options, now, first) => h("label", {}, label, h("select", {onchange: change(name, first)}, options.map(([v, text]) => h("option", {value: v, selected: String(v) === String(now)}, text))));
  const courses = [...new Set(rows.map(r => r[2]))].sort();
  await maths();
  app.replaceChildren(
    crumbs([say(L.parent[0]), L.parent[1]], [t("Danh sách", "List")]),
    h("header.lead", {}, h("div", {}, h("h1", {}, say(L.title), help(page)))),
    h("form.filters", {onsubmit: e => e.preventDefault()},
      h("label.grow", {}, t("Tìm trong câu hỏi", "Search the questions"), h("input", {type: "search", value: param("q"), oninput: change("q")})),
      select("type", t("Loại câu hỏi", "Question type"), [["", t("Tất cả", "All")], ...Object.entries(L.types).map(([k, v]) => [k, say(v)])], param("type")),
      select("course", page === "samples" ? t("Lớp", "Class") : t("Môn", "Course"), [["", t("Tất cả", "All")], ...courses.map(c => [c, c])], param("course")),
      select(T3.name, say(T3.label), Object.entries(T3.options).sort(([a], [b]) => (b === "") - (a === "")).map(([k, v]) => [k, say(v)]), param(T3.name, T3.first), T3.first)),
    body);
  draw();
}
const pager = (rows, id, item) => {
  const found = wanted(rows), at = found.findIndex(r => r[0] === id), go = i => found[i] && href(item, {...Object.fromEntries(new URLSearchParams(location.search)), id: found[i][0]});
  const link = (i, text) => go(i) && at >= 0 ? h("a.btn", {href: go(i)}, text) : h("button.btn", {disabled: true}, text);
  return h("div.step", {}, link(at - 1, t("Trước", "Previous")), link(at + 1, t("Sau", "Next")));
};
const backTo = name => { const o = Object.fromEntries(new URLSearchParams(location.search)); delete o.id; delete o.lang; return href(name, o); };
const follow = (rows, id, item) => {  // keep the links on the page at the current choice
  app.querySelector(".step").replaceWith(pager(rows, id, item));
  $$(".crumbs a", app)[1].href = backTo(item + "s");
  carry(app);
};

// ---- Markdown with formulas
const script = src => cache[src] ??= new Promise((ok, no) => document.head.append(h("script", {src, onload: ok, onerror: no})));
const maths = () => {
  if (!document.querySelector("link[href*=katex]")) document.head.append(h("link", {rel: "stylesheet", href: "site/vendor/katex/katex.min.css"}));
  return Promise.all(["katex/katex.min", "marked.min", "purify.min"].map(x => script(`site/vendor/${x}.js`)));
};
const PIECES = /(```[\s\S]*?(?:```|$)|`[^`\n]+`)|\$\$([\s\S]+?)\$\$|(?<![\[\\])\\\[((?=[^\]]*[\\=^+<>])[\s\S]+?)(?<!\\)\\\]|\\\(([\s\S]+?)\\\)|\$(?!\s)([^$\n]+?)(?<![\s\\])\$(?!\d)/g;
const formula = (s, display) => katex.renderToString(s, {displayMode: display, throwOnError: false});
const inline = (s, after = "") => `<span${s.length < 30 ? ' class="keep"' : ""}>${formula(s, false)}${after}</span>`;  // short formulas stay on one line with the punctuation after them
const tex = text => {  // plain text that may hold formulas
  const out = h("span");
  let at = 0;
  for (const m of text.matchAll(PIECES)) {
    const f = m[2] ?? m[3] ?? m[4] ?? m[5];
    if (f == null) continue;
    const end = m.index + m[0].length, after = text.slice(end).match(/^[.,;:!?)]*/)[0];
    out.append(text.slice(at, m.index), h("span", {html: inline(f, after)}));
    at = end + after.length;
  }
  out.append(text.slice(at));
  return out;
};
const markdown = (text, breaks = false) => {
  const kept = [];
  const safe = text.replace(PIECES, (all, code, a, b, c, d) => code ? all : `\uE000${kept.push([a ?? b ?? c ?? d, a != null || b != null]) - 1}\uE001`);
  const html = DOMPurify.sanitize(marked.parse(safe, {breaks}), {FORBID_TAGS: ["style", "form", "input"], FORBID_ATTR: ["style"]});
  return h("div.md", {html: html.replace(/\uE000(\d+)\uE001([.,;:!?)]*)/g, (_, i, after) => kept[i][1] ? formula(kept[i][0], true) + after : inline(kept[i][0], after))});
};

// ---- what a citation or a ground-truth item points to
const open = (...body) => {
  const d = h("dialog.source", {onclick: e => e.target === d && d.close(), onclose: () => d.remove()}, body);
  document.body.append(d);
  d.showModal();
};
const at = s => !s.at ? "" : s.kind === "slides" ? t(`trang ${s.at}`, `page ${s.at}`) : s.kind === "notebooks" ? t(`ô ${s.at}`, `cell ${s.at}`) : s.at;
const showSource = s => open(
  h("div.dh", {}, h("div", {}, h("h2", {}, s ? s.title : t("Không tìm thấy vị trí", "No such location")), s && h("p", {}, [say(KINDS[s.kind]), at(s)].filter(Boolean).join(", "))),
    h("button.x", {type: "button", "aria-label": t("Đóng", "Close"), onclick: e => e.target.closest("dialog").close()}, "×")),
  h("div.body", {}, !s ? h("p", {}, t("Liên kết này không trỏ đến vị trí nào trong học liệu hay bài thi của sinh viên.", "This link does not point to any location in the course materials or the student’s exams.")) : [
    s.text && h("div.pre", {}, tex(s.text)),
    s.href && h("a.btn", {href: s.href, target: "_blank", rel: "noopener"}, s.kind === "videos" ? t("Mở video trên YouTube", "Open the video on YouTube") : t("Mở notebook trên GitHub", "Open the notebook on GitHub")),
    (s.images ?? []).map(src => h("img", {src, alt: s.title, loading: "lazy"}))]));
const decode = s => { try { return decodeURIComponent(s); } catch { return s; } };
const cited = (box, links, sources, handles = {}) => {
  const known = new Map(Object.entries(links).flatMap(([k, v]) => [[k, v], [decode(k), v]]));
  $$("a[href]", box).forEach(a => {
    const raw = a.getAttribute("href"), url = handles[raw] ?? raw, link = [url, decode(url), raw, url.replace(/(\]|%5D).*$/i, "")].map(x => known.get(x)).find(Boolean);
    if (link) a.replaceWith(h(`button.cite.${link.ok ? "ok" : "no"}`, {type: "button", title: link.ok ? t("Trích dẫn đúng", "Correct citation") : t("Trích dẫn sai", "Wrong citation"), onclick: () => showSource(sources[link.source])}, ...a.childNodes));
    else if (/^https?:/.test(url)) { a.href = url; a.target = "_blank"; a.rel = "noopener"; }
    else a.replaceWith(h("span.cite.plain", {}, ...a.childNodes));
  });
  return box;
};

// ---- one sample
const parse = s => { try { const v = JSON.parse(s); return v && typeof v === "object" ? v : s; } catch { return s; } };
const isImage = s => typeof s === "string" && /^(data\/corpus\/images|runs\/images)\//.test(s);
const value = v => {
  if (v == null) return h("span", {}, "null");
  if (Array.isArray(v)) return v.length && v.every(x => x === null || typeof x !== "object") ? h("span", {}, v.join(", ")) : h("ol", {}, v.length ? v.map(x => h("li", {}, value(x))) : "[]");
  if (typeof v === "object") return h("dl", {}, Object.entries(v).map(([k, x]) => [h("dt", {}, k), h("dd", {}, value(x))]));
  return isImage(v) ? h("img", {src: v, alt: "", loading: "lazy"}) : h("span", {}, String(v));
};
const content = c => typeof c === "string" ? value(parse(c)) : h("ol", {}, c.filter(p => p.type === "text" || p.type === "image_url").map(p => h("li", {}, value(p.type === "text" ? parse(p.text) : p.image_url.url))));
const short = args => Object.entries(args ?? {}).filter(([k]) => /quer|text|title|aspect/.test(k)).map(([, v]) => Array.isArray(v) ? v.join("; ") : String(v)).join("; ").slice(0, 160);
const fold = (title, detail, side, fill) => {
  const box = h("div.in"), d = h("details", {ontoggle: () => d.open && !box.childElementCount && box.append(...[fill()].flat())}, h("summary", {}, h("span.t", {}, title, detail && h("span.d", {}, " " + detail)), h("span.n", {}, side ?? "")), box);
  return h("li", {}, d);
};
const tokens = u => u ? t(`${num(u.input_tokens)} input, ${num(u.output_tokens)} output token`, `${num(u.input_tokens)} input, ${num(u.output_tokens)} output tokens`) : "";
const raw = (...x) => h("div.raw", {tabindex: 0}, x);
const call = (name, args, result, ms, seen) => fold(h("code", {}, name), short(args) || [seen?.source, seen?.location].filter(Boolean).join(", "), ms == null ? "" : `${num(ms)} ms`, () => [
  h("h3", {}, t("Tham số", "Arguments")), raw(value(args)), h("h3", {}, t("Kết quả", "Result")), result == null ? h("p", {}, t("Không có kết quả.", "No result.")) : raw(content(result))]);
const said = (text, usage) => fold(t("Tutor nhắn cho sinh viên trong lúc tra cứu", "Message to the student while looking things up"), "", tokens(usage), () => markdown(text));
function steps(log) {
  const out = [], S = log.steps;
  if (S[0]?.data) {  // the two RAG systems
    const human = S.filter(s => s.type === "human").map(s => s.data.content), results = Object.fromEntries(S.filter(s => s.type === "tool").map(s => [s.data.tool_call_id, s.data.content]));
    const system = S.find(s => s.type === "system");
    if (system) out.push(fold("System prompt", "", "", () => raw(content(system.data.content))));
    out.push(fold(t("Thông tin lớp học", "Class information"), "", "", () => raw(h("div.pre", {}, human[0]))));
    if (human[2]) out.push(fold(t("Đoạn học liệu tìm được", "Retrieved passages"), "", t(`${log.searches.length} lượt tìm`, `${log.searches.length} searches`), () => raw(content(human[2]))));
    S.filter(s => s.type === "ai").forEach((s, i, all) => {
      const text = Array.isArray(s.data.content) ? s.data.content.filter(p => p.type === "text").map(p => p.text).join("\n") : s.data.content;
      if (text && i < all.length - 1) out.push(fold(t("Mô hình viết", "Model text"), "", tokens(s.data.usage_metadata), () => markdown(text)));
      (s.data.tool_calls ?? []).forEach(c => out.push(call(c.name, c.args, results[c.id])));
    });
    const last = S.filter(s => s.type === "ai").at(-1);
    out.push(fold(t("Viết câu trả lời", "Write the answer"), "", tokens(last.data.usage_metadata), () => h("p", {}, t("Câu trả lời nằm ở đầu phần này.", "The answer is at the top of this section."))));
    return out;
  }
  const results = Object.fromEntries(S.filter(s => s.type === "tool").map(s => [s.call_id, s])), models = S.filter(s => s.type === "model");
  models.forEach((s, i) => {
    if (i === models.length - 1 && !s.tool_calls.length) return out.push(fold(t("Viết câu trả lời", "Write the answer"), "", tokens(s.usage), () => h("p", {}, t("Câu trả lời nằm ở đầu phần này.", "The answer is at the top of this section."))));
    if (s.text) out.push(said(s.text, s.usage));
    s.tool_calls.forEach(c => out.push(call(c.name, c.args, results[c.id]?.content, results[c.id]?.ms, results[c.id]?.fetch)));
  });
  return out;
}
const chip = (s, ok) => h("li", {}, h("button.src" + (ok ? ".ok" : ""), {type: "button", onclick: () => showSource(s)}, h("span.k", {}, say(KINDS[s.kind])), h("span", {}, [s.title, at(s)].filter(Boolean).join(", ")), ok && h("span.tick", {}, "✓")));
async function sample() {
  const id = param("id"), [rows, d] = await Promise.all([get("site/data/samples.json"), get(`site/data/samples/${id}.json`), maths()]);
  const truth = h("ul.srcs"), pane = h("div.pane"), pick = h("div.pick");
  const show = async () => {
    const run = RUNS[param("run")] ? param("run") : "tutor", r = d.runs[run], file = `runs/${run}/${id}.json.gz`;
    truth.replaceChildren(...d.truth.map((k, i) => chip(d.sources[k], r.found.includes(i))));
    const item = k => h("li", {}, h("a", {href: href("sample", {...Object.fromEntries(new URLSearchParams(location.search)), run: k}), "aria-current": k === run && "true", onclick: e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault(); setParams({run: k}, true); show(); }}, h("span", {}, say(RUNS[k])), h("span", {}, num(d.runs[k].f1, 1))));
    const keys = Object.keys(RUNS);
    pick.replaceChildren(h("h2", {}, t("Cấu hình và F1", "Configuration and F1"), help("configurations")), h("ul", {}, keys.slice(0, 5).map(item), h("li.sep", {}, t("Phiên bản thay đổi của Tutor", "Modified versions of Tutor")), keys.slice(5).map(item)));
    pane.replaceChildren(h("p", {role: "status"}, t("Đang tải log…", "Loading the log…")));
    follow(rows, id, "sample");
    let log;
    try { log = await get(file); } catch { return pane.replaceChildren(h("p", {}, t("Không tải được log. Hãy tải lại trang.", "The log did not load. Reload the page."))); }
    if ((RUNS[param("run")] ? param("run") : "tutor") !== run) return;
    const fact = (k, v) => h("div", {}, h("dt", {}, k), h("dd", {}, v));
    pane.replaceChildren(
      h("dl.facts", {}, fact("F1", num(r.f1, 1)), fact("Precision", num(r.precision, 1)), fact("Recall", num(r.recall, 1)), fact(t("Trích dẫn đúng", "Correct citations"), `${r.right} / ${r.cited}`),
        fact(t("Input token", "Input tokens"), num(r.input)), fact(t("Output token", "Output tokens"), num(r.output)), fact(t("Lần gọi LLM", "LLM calls"), num(r.calls)), fact("USD", num(r.usd, 4))),
      h("section.answer", {}, h("h2", {}, t("Câu trả lời", "Answer"), help("answer")), cited(markdown(log.reply), r.links, d.sources, log.link_handles)),
      h("section.log", {}, h("div.bartop", {}, h("h2", {}, t("Từng bước", "Step by step"), help("steps")), h("a.csv", {href: file, download: `${run}-${id}.json.gz`}, t("Tải log (.json.gz)", "Download the log (.json.gz)"))), h("ol.steps", {}, steps(log))));
  };
  app.replaceChildren(
    crumbs([t("Dẫn chứng học liệu của Tutor", "Tutor’s citations of course materials"), "citations.html"], [t("500 mẫu", "500 samples"), backTo("samples")], [id]),
    h("header.item", {}, h("div.lead", {style: "align-items:flex-start"}, h("div", {}, h("h1", {}, tex(d.question)), h("p.meta", {}, h("span", {}, say(TYPES[d.type])), h("span", {}, t(`Lớp ${d.course}`, `Class ${d.course}`)), h("span", {}, t(`Sinh viên ${d.student}`, `Student ${d.student}`)))), pager(rows, id, "sample"))),
    h("section.truth", {}, h("h2", {}, t(`Ground truth: ${d.truth.length} minh chứng cần dẫn`, `Ground truth: ${d.truth.length} pieces of evidence to cite`), help("truth")), truth),
    h("div.split", {}, pick, pane));
  document.title = `${id}, ${document.title}`;
  onpopstate = show;
  await show();
}

// ---- one style question
async function question() {
  const id = param("id"), group = id.slice(0, id.lastIndexOf("-")), i = +id.split("-").at(-1);
  const [rows, g, titles, none] = await Promise.all([get("site/data/questions.json"), get(`style/questions/${group}.json`), get("site/data/videos.json"), get(`style/answers/none/${id}.json`), maths()]);
  const item = g.items[i], row = rows.find(r => r[0] === id), sets = Object.keys(SETS).filter((k, n) => row[4][n] != null);
  const pane = h("div.pane"), pick = h("div.pick");
  if (!sets.includes(param("set"))) setParams({set: ""});
  const show = async () => {
    const set = sets.includes(param("set")) ? param("set") : "own";
    pick.replaceChildren(h("h2", {}, t("So với Tutor không có hồ sơ", "Against Tutor without a profile"), help("versions")), h("ul", {}, sets.map(k => h("li", {}, h("a", {href: href("question", {...Object.fromEntries(new URLSearchParams(location.search)), set: k}), "aria-current": k === set && "true", onclick: e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault(); setParams({set: k}, true); show(); }}, h("span", {}, say(SETS[k])), h("span", {}, say(OUTCOME[row[4][Object.keys(SETS).indexOf(k)]])))))));
    follow(rows, id, "question");
    const files = [0, 1].map(o => `style/judgments/${set}/${id}-judge-${o}.json`), answer = set === "lecturer" ? null : `style/answers/${set}/${id}.json`;
    const [a, ...judged] = await Promise.all([answer ? get(answer) : {text: item.passage}, ...files.map(get)]);
    if ((sets.includes(param("set")) ? param("set") : "own") !== set) return;
    const reads = a.reads ?? [];
    pane.replaceChildren(
      h("section.pair", {}, h("div", {}, h("h3", {}, say(SETS[set]), help("pair")), h("div.txt", {}, tex(a.text))), h("div", {}, h("h3", {}, t("Tutor không có hồ sơ", "Tutor without a profile")), h("div.txt", {}, tex(none.text)))),
      h("section.judged", {}, h("h2", {}, t("Hai lần chấm", "The two judgments"), help("judgments")), judged.map((j, n) => {
        const other = j.first === "A" ? "B" : "A", name = {[j.first]: say(SETS[set]), [other]: t("Tutor không có hồ sơ", "Tutor without a profile")};
        return h("div.verdict", {}, h("h3", {}, t(`Lần ${n + 1}: `, `Judgment ${n + 1}: `), name[j.winner] ? t(`chọn ${name[j.winner].replace(/^Lời/, "lời")}`, `chose ${name[j.winner].replace(/^The/, "the")}`) : t("không chọn câu nào", "no choice")),
          h("p.ab", {}, `A: ${name.A}. B: ${name.B}.`), h("p", {lang: "en"}, j.reason));
      })),
      h("section", {}, h("h2", {}, t("Dữ liệu của câu hỏi này", "Data for this question")), h("ol.steps", {},
        reads.map(r => fold(h("code", {}, "read_lecturer_style"), short(r.args), t(`${r.returned} đặc điểm`, `${r.returned} traits`), () => raw(value(r.args)))),
        set !== "lecturer" && fold(t("Lời giảng thật của giảng viên", "The lecturer’s real words"), "", "", () => h("div.pre", {}, item.passage)),
        g.transcripts.map((text, n) => fold("Transcript:", titles[g.videos[n]], "", () => raw(h("div.pre", {}, text))))),
        h("p.files", {style: "margin-top:18px"}, [[`style/questions/${group}.json`, t("Câu hỏi và transcript", "Question and transcripts")], ...(answer ? [[answer, t("Câu trả lời có hồ sơ", "Answer with a profile")]] : []), [`style/answers/none/${id}.json`, t("Câu trả lời không có hồ sơ", "Answer without a profile")], ...files.map((f, n) => [f, t(`Lần chấm ${n + 1}`, `Judgment ${n + 1}`)])].map(([f, text]) => h("a", {href: f, download: true}, `${text} (JSON)`)))));
  };
  app.replaceChildren(
    crumbs([t("Đánh giá cách diễn đạt của Tutor", "Evaluation of Tutor’s wording"), "style.html"], [t("136 câu hỏi", "136 questions"), backTo("questions")], [id]),
    h("header.item", {}, h("div.lead", {style: "align-items:flex-start"}, h("div", {}, h("h1", {}, tex(item.question)), h("p.meta", {}, h("span", {}, say(ASPECTS[item.type])), h("span", {}, t(`Môn ${g.course}`, `Course ${g.course}`)))), pager(rows, id, "question"))),
    h("div.split", {}, pick, pane));
  onpopstate = show;
  await show();
}

// ---- one test question
const points = v => num(v, 4).replace(/([.,]\d\d)(\d*?)0+$/, "$1$2");  // at least two decimals
async function examQuestion() {
  const id = param("id"), [rows, q] = await Promise.all([get("site/data/exam-questions.json"), get(`site/data/exam/${id}.json`), maths()]);
  const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length, top = q.diem_toi_da, taken = q.ket_qua, essay = q.loai === "tu_luan";
  const picked = c => taken.filter(r => r[2].split(";").includes(c)).length;
  const name = paper(id);
  app.replaceChildren(
    crumbs([t("Đánh giá triển khai", "Pilot evaluation"), "learning.html"], [t("164 câu hỏi", "164 questions"), backTo("exam-questions")], [id]),
    h("header.item", {}, h("div.lead", {style: "align-items:flex-start"}, h("div", {}, h("h1", {}, name), h("p.meta", {}, h("span", {}, say(FORMS[q.loai])), h("span", {}, t(`Tối đa ${points(top)} điểm`, `${points(top)} points`)),
      h("span", {}, t(`Điểm trung bình ${num(mean(taken.map(r => r[1])), 2)}`, `Average ${num(mean(taken.map(r => r[1])), 2)}`)), h("span", {}, t("Chủ đề: ", "Topics: ") + q.chu_de.join("; ")))), pager(rows, id, "exam-question"))),
    h("div.qa", {},
      h("section", {}, h("h2", {}, t("Câu hỏi", "Question")), markdown(q.noi_dung, true), q.hinh && h("img.figure", {src: `data/kiem-tra/${q.hinh}`, alt: t(`Hình trong ${name}`, `Figure in ${name}`)})),
      essay ? h("section", {}, h("h2", {}, t("Đáp án mẫu", "Sample answer")), markdown(q.dap_an_mau, true))
        : h("section", {}, h("h2", {}, t("Các phương án", "Options"), help("exam-choices")), h("ul.choices", {}, q.lua_chon.map(c => h(`li${c.dung ? ".ok" : ""}`, {}, h("b", {}, c.ky_hieu), markdown(c.noi_dung), h("span.n", {}, picked(c.ky_hieu), c.dung && h("span.tick", {"aria-label": t("đáp án đúng", "correct")}, " ✓"))))))),
    !essay ? "" : h("section.key-table", {}, h("h2", {}, t("Barem", "Rubric"), help("exam-rubric")), h("div.scroll", {tabindex: 0}, h("table.rubric", {}, h("thead", {}, h("tr", {}, h("th", {}, t("Tiêu chí", "Criterion")), h("th", {}, t("Điểm trung bình", "Average")))),
      h("tbody", {}, q.barem.map((c, i) => { const got = mean(taken.map(r => r[2][i] ?? 0)); return h("tr", {}, h("th", {scope: "row"}, markdown(`${c.tieu_chi}\\. ${c.noi_dung}`)), h("td", {}, `${num(got, 3)} / ${points(c.diem_toi_da)}`, bar(100 * got / c.diem_toi_da))); }))))));
  document.title = `${id}, ${document.title}`;
}

// ---- one student
async function student() {
  const id = param("id"), [rows, s] = await Promise.all([get("site/data/students.json"), get(`site/data/student/${id}.json`)]);
  const signed = v => { const x = num(Math.abs(v), 2); return +Math.abs(v).toFixed(2) ? (v > 0 ? "+" : "−") + x : x; };
  const both = s.chu_de.filter(x => x[1] != null && x[2] != null).map(x => [...x, x[2] - x[1]]).sort((a, b) => b[3] - a[3] || a[0].localeCompare(b[0], "vi")), once = s.chu_de.filter(x => x[1] == null || x[2] == null);
  const fact = (k, v) => h("div", {}, h("dt", {}, k), h("dd", {}, v));
  const score = (v, own) => h(own ? "td.own" : "td", {}, v == null ? "–" : [num(v, 2), bar(10 * v)]);
  const table = (list, change) => h("div.scroll", {tabindex: 0}, h("table.tests.fit", {}, h("thead", {}, h("tr", {}, h("th", {scope: "col"}, t("Chủ đề", "Topic")), change && s.da_hoi && h("th", {scope: "col"}, t("Hỏi Tutor", "Asked Tutor")), h("th", {scope: "col"}, t("Bài 1", "Test 1")), h("th.own", {scope: "col"}, t("Bài 2", "Test 2")), change && h("th.num", {scope: "col"}, t("Chênh lệch", "Change")))),
    h("tbody", {}, list.map(x => h("tr", {}, h("th", {scope: "row"}, x[0]), change && s.da_hoi && h("td", {}, s.da_hoi.includes(x[0]) ? t("Đã hỏi", "Yes") : "–"), score(x[1]), score(x[2], true), change && h("td.num", {}, signed(x[3])))))));
  const byTopic = () => h("section", {}, h("h2", {}, t(`${both.length} chủ đề có trong cả hai bài`, `${both.length} topics in both tests`), help("student-topics")), table(both, true),
    once.length > 0 && h("details", {}, h("summary", {}, t(`Xem ${once.length} chủ đề chỉ có trong một bài`, `Show ${once.length} topics in only one test`)), table(once, false)));
  const byQuestion = () => h("section", {}, h("div.papers", {}, [1, 2].map(n => {
    const list = s.cau_hoi.filter(q => q[1] === n);
    return h("div", {}, h("h3", {}, t(`Bài ${n}, đề ${list[0][2]}`, `Test ${n}, version ${list[0][2]}`), n === 1 && help("student-questions")), h("ul.rows", {}, list.map(([code, , , at, topics, got, max]) => h("li", {}, h("a", {href: href("exam-question", {id: code})},
      h("span", {}, t(`Câu ${at}`, `Q${at}`)), h("span.t", {}, topics.join("; ")), h("span.v", {}, `${points(got)} / ${points(max)}`, bar(100 * got / max)))))));
  })));
  const VIEWS = {topics: [t("Từng chủ đề", "By topic"), byTopic], questions: [t("Từng câu hỏi", "By question"), byQuestion]};
  const nav = h("nav.tabs"), pane = h("div");
  const show = () => {
    const now = VIEWS[param("view")] ? param("view") : "topics";
    nav.replaceChildren(...Object.entries(VIEWS).map(([k, [text]]) => h("a", {href: href("student", {id, view: k}), "aria-current": k === now && "true", onclick: e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault(); setParams({view: k}, true); show(); }}, text)));
    pane.replaceChildren(VIEWS[now][1]());
    app.querySelector(".step").replaceWith(pager(rows, id, "student"));  // previous and next keep the current tab
    carry(app);
  };
  app.replaceChildren(
    crumbs([t("Đánh giá triển khai", "Pilot evaluation"), "learning.html"], [t("34 sinh viên", "34 students"), "learning.html#sinh-vien"], [id]),
    h("header.item", {}, h("div.lead", {style: "align-items:flex-start"}, h("div", {}, h("h1", {}, t(`Sinh viên ${id}, môn ${s.mon}`, `Student ${id}, ${s.mon}`)),
      h("dl.facts", {}, fact(t("Bài 1", "Test 1"), num(s.diem[0], 2)), fact(t("Bài 2", "Test 2"), num(s.diem[1], 2)), fact(t("Chênh lệch", "Change"), signed(s.diem[1] - s.diem[0])),
        fact(t("Chủ đề tăng điểm", "Topics that improved"), `${both.filter(x => x[3] > 1e-6).length} / ${both.length}`))), pager(rows, id, "student"))),
    h("div.student", {}, nav, pane));
  document.title = `${id}, ${document.title}`;
  onpopstate = show;
  show();
}

const draw = async () => {
  try { await (LISTS[page] ? list(LISTS[page]) : page === "sample" ? sample() : page === "question" ? question() : page === "student" ? student() : examQuestion()); }
  catch (e) {
    console.error(e);
    app.replaceChildren(h("p.empty", {}, t("Không tìm thấy dữ liệu của trang này. ", "The data for this page was not found. "), h("a", {href: {question: "questions.html", "exam-question": "exam-questions.html", student: "learning.html#sinh-vien"}[page] ?? "samples.html"}, t("Về danh sách", "Back to the list"))));
  }
  carry(app);
};
onLanguage.push(draw);
