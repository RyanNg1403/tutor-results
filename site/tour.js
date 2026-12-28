// The "?" button: a list of short guides, each a walk through screenshots with one highlighted control per step.
{
  const button = document.querySelector(".help");
  const read = () => { try { return JSON.parse(localStorage.getItem("guide")); } catch { return null; } };
  const save = v => { try { localStorage.setItem("guide", JSON.stringify(v)); } catch { /* private window */ } };
  let guides, dialog, state = null;  // state: null = the list, [guide, frame] = one step
  if (!read()) button.classList.add("new");

  const say = x => x[en() ? "en" : "vi"];
  const list = () => {
    const done = read() ?? [], next = guides.findIndex((_, i) => !done.includes(i));
    dialog.className = "guides";
    dialog.replaceChildren(
      h("div.dh", {}, h("div", {}, h("h2", {}, t("Hướng dẫn xem trang", "How to use this page")), h("p", {}, t("Chọn một bước để xem hướng dẫn.", "Pick a step to see how it works."))), close()),
      h("ol", {}, guides.map((g, i) => h("li" + (done.includes(i) ? ".done" : i === next ? ".next" : ""), {}, h("button", {type: "button", autofocus: i === Math.max(next, 0), onclick: () => go([i, 0])},
        h("span.no", {}, done.includes(i) ? "✓" : i + 1), h("span", {}, h("strong", {}, say(g)[0]), h("span.s", {}, say(g)[1])), h("span.c", {}, t(`${g.frames.length} mục`, `${g.frames.length} parts`)))))));
    dialog.querySelector("[autofocus]").focus();
  };
  const close = () => h("button.x", {type: "button", "aria-label": t("Đóng", "Close"), onclick: () => dialog.close()}, "×");
  const step = () => {
    const [g, f] = state, guide = guides[g], frame = guide.frames[f], [src, x, y, w, high] = say(frame.shot), last = f === guide.frames.length - 1;
    dialog.className = "tour";
    dialog.replaceChildren(
      h("div.dh", {}, h("h2", {}, `${g + 1}. ${say(guide)[0]}`), h("button.all", {type: "button", onclick: () => go(null)}, t("Tất cả hướng dẫn", "All guides")), close()),
      h("div.stage", {},
        h("div.shot", {}, h("img", {src: "site/tour/" + src, alt: t("Ảnh chụp trang", "Screenshot of the page")}), h("div.spot", {style: `left:${x}%;top:${y}%;width:${w}%;height:${high}%`})),
        h("div.say-panel", {}, h("h3", {}, say(frame)[0]), h("p", {"aria-live": "polite"}, say(frame)[1]),
          h("div.ctl", {}, h("span", {}, `${f + 1} / ${guide.frames.length}`),
            f > 0 && h("button.btn", {type: "button", onclick: back}, t("Trước", "Previous")),
            h("button.btn.main", {type: "button", onclick: forward}, last ? t("Xong", "Done") : t("Tiếp", "Next"))),
          h("p.hint", {}, t("Dùng phím mũi tên để chuyển, Esc để đóng.", "Use the arrow keys to move and Esc to close.")))));
    dialog.querySelector(".btn.main").focus();
    const after = guide.frames[f + 1];
    if (after) new Image().src = "site/tour/" + say(after.shot)[0];
  };
  const show = () => state ? step() : list();
  const go = to => { state = to; show(); };
  const back = () => state[1] > 0 && go([state[0], state[1] - 1]);
  const forward = () => {
    const [g, f] = state;
    if (f < guides[g].frames.length - 1) return go([g, f + 1]);
    save([...new Set([...(read() ?? []), g])]);
    go(null);
  };
  button.addEventListener("click", async () => {
    guides ??= await fetch("site/tour/tour.json").then(r => r.json());
    button.classList.remove("new");
    if (!read()) save([]);
    if (!dialog) {
      dialog = h("dialog", {onclick: e => e.target === dialog && dialog.close(), onclose: () => { state = null; button.focus(); }, onkeydown: e => {
        if (!state) return;
        if (e.key === "ArrowRight" && state[1] < guides[state[0]].frames.length - 1) { e.preventDefault(); forward(); }
        if (e.key === "ArrowLeft") { e.preventDefault(); back(); }
      }});
      document.body.append(dialog);
    }
    state = null;
    dialog.showModal();
    show();
  });
}
