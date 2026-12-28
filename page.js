const $$ = (q, el = document) => [...el.querySelectorAll(q)];
const views = Object.fromEntries($$(".view").map(v => [v.lang, v]));
const titles = {vi: document.title, en: "Tutor experiment results"};
let lang = "vi";
const num = n => (+n).toFixed(1).replace(".", lang === "vi" ? "," : ".");

// Score tables: F1, precision or recall
const showMetric = (table, k) => $$("tbody tr", table).forEach(tr => {
  const cells = $$("td", tr), comma = table.closest(".view").lang === "vi";
  const best = Math.max(...cells.map(c => +(+c.dataset[k]).toFixed(1)));
  cells.forEach(c => {
    const v = (+c.dataset[k]).toFixed(1), el = document.createElement(+v === best ? "mark" : "span");
    el.textContent = comma ? v.replace(".", ",") : v;
    c.firstElementChild.replaceWith(el);
    c.querySelector("i").style.setProperty("--v", c.dataset[k]);
  });
});
// Style tables: one of the three comparisons
const showSet = (box, k) => $$("[data-set]", box).forEach(t => t.hidden = t.dataset.set !== k);

const apply = sw => {
  const k = sw.querySelector("input:checked").value, target = document.getElementById(sw.dataset.for);
  sw.dataset.kind === "set" ? showSet(target, k) : showMetric(target, k);
};
$$(".switch").forEach(sw => {
  apply(sw);
  sw.addEventListener("change", () => {
    apply(sw);
    // keep the other language on the same choice
    const twin = $$(".switch").find(s => s !== sw && s.dataset.key === sw.dataset.key);
    $$("input", twin).find(i => i.value === sw.querySelector("input:checked").value).checked = true;
    apply(twin);
  });
});

// Language
const setLang = (next, keepPlace) => {
  if (next === lang) return;
  const blocks = v => $$(".intro,.exp,.part", v), from = blocks(views[lang]);
  let i = from.findLastIndex(b => b.getBoundingClientRect().top <= 1);
  const at = i < 0 ? null : (r => -r.top / r.height)(from[i].getBoundingClientRect());
  lang = next;
  for (const [l, v] of Object.entries(views)) v.hidden = l !== lang;
  document.documentElement.lang = lang;
  document.title = titles[lang];
  $$(".lang button").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  if (!keepPlace) return;
  if (at !== null) {
    const r = blocks(views[lang])[i].getBoundingClientRect();
    scrollTo({top: scrollY + r.top + at * r.height, behavior: "instant"});
  }
  const url = new URL(location);
  lang === "en" ? url.searchParams.set("lang", "en") : url.searchParams.delete("lang");
  if (url.hash) url.hash = url.hash.replace(/-en$/, "") + (lang === "en" ? "-en" : "");
  history.replaceState(null, "", url);
};
$$(".lang button").forEach(b => b.addEventListener("click", () => setLang(b.dataset.lang, true)));
if (new URLSearchParams(location.search).get("lang") === "en" || location.hash.endsWith("-en")) {
  setLang("en");
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView({behavior: "instant"});
}

// Tooltip on score cells
const tip = document.querySelector(".tip"), names = {f1: "F1", precision: "Precision", recall: "Recall"};
$$(".scores td").forEach(c => {
  c.addEventListener("pointermove", e => {
    if (e.pointerType === "touch") return;
    tip.replaceChildren(Object.assign(document.createElement("b"), {textContent: c.dataset.name}),
      Object.entries(names).map(([k, n]) => `${n} ${num(c.dataset[k])}%`).join(",  "));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 12) + "px";
    tip.style.top = e.clientY + 18 + "px";
  });
  c.addEventListener("pointerleave", () => tip.hidden = true);
});
addEventListener("scroll", () => tip.hidden = true, {passive: true});
