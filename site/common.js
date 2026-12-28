const $$ = (q, el = document) => [...el.querySelectorAll(q)];
const root = document.documentElement, page = document.body.dataset.page;
const en = () => root.lang === "en";
const t = (vi, english) => en() ? english : vi;
const num = (v, d = 0) => (+v).toLocaleString(en() ? "en-US" : "vi-VN", {minimumFractionDigits: d, maximumFractionDigits: d});
const onLanguage = [];

// Element builder: h("a.btn", {href}, "text", node, …)
const h = (tag, attrs = {}, ...kids) => {
  const [name, ...cls] = tag.split("."), el = document.createElement(name || "div");
  if (cls.length) el.className = cls.join(" ");
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    k.startsWith("on") ? el.addEventListener(k.slice(2), v) : k === "html" ? el.innerHTML = v : el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(9).filter(x => x != null && x !== false));
  return el;
};

// ---- language: Vietnamese unless ?lang=en, carried along by links inside the site
const local = a => a.origin === location.origin && /(\/|\.html)$/.test(a.pathname);
const carry = (el = document) => $$("a[href]", el).filter(local).forEach(a => {
  const url = new URL(a.href);
  en() ? url.searchParams.set("lang", "en") : url.searchParams.delete("lang");
  a.href = url;
});
const setLang = lang => {
  root.lang = lang;
  document.title = document.body.dataset[lang];
  $$(".lang button").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  document.querySelector(".help").setAttribute("aria-label", t("Hướng dẫn xem trang", "How to use this page"));
  document.querySelector(".help").title = t("Hướng dẫn xem trang", "How to use this page");
  onLanguage.forEach(f => f());
  carry();
};
$$(".lang button").forEach(b => b.addEventListener("click", () => {
  const url = new URL(location);
  b.dataset.lang === "en" ? url.searchParams.set("lang", "en") : url.searchParams.delete("lang");
  history.replaceState(history.state, "", url);
  setLang(b.dataset.lang);
}));

addEventListener("popstate", () => {
  const lang = new URLSearchParams(location.search).get("lang") === "en" ? "en" : "vi";
  if (lang !== root.lang) setLang(lang);
});

// ---- tabs: one section at a time, named by the hash
const tabs = $$(".tab");
if (tabs.length) {
  const show = () => {
    const names = tabs.map(x => x.dataset.tab), want = location.hash.slice(1), at = names.includes(want) ? want : names[0];
    tabs.forEach(x => x.hidden = x.dataset.tab !== at);
    $$(".tabs a").forEach(a => {
      const here = a.hash === "#" + at;
      here ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current");
      if (here && a.offsetParent) a.parentElement.scrollLeft = a.offsetLeft - a.parentElement.offsetLeft - 20;
    });
  };
  $$(".tabs a").forEach(a => a.addEventListener("click", e => {
    e.preventDefault();
    history.pushState(null, "", a.hash);
    show();
  }));
  addEventListener("popstate", show);
  onLanguage.push(show);
  addEventListener("hashchange", show);
  show();
}

// ---- switches above tables, kept the same in both languages
const showMetric = (table, k) => $$("tbody tr", table).forEach(tr => {
  const cells = $$("td", tr), best = Math.max(...cells.map(c => +(+c.dataset[k]).toFixed(1)));
  cells.forEach(c => {
    const v = (+c.dataset[k]).toFixed(1);
    c.firstElementChild.replaceWith(h(+v === best ? "b" : "span", {}, table.closest(".vi") ? v.replace(".", ",") : v));
    c.querySelector("i").style.setProperty("--v", c.dataset[k]);
  });
});
const showSet = (box, k) => $$("[data-set]", box).forEach(x => x.hidden = x.dataset.set !== k);
const apply = sw => {
  const k = sw.querySelector("input:checked").value, target = document.getElementById(sw.dataset.for);
  sw.dataset.kind === "set" ? showSet(target, k) : showMetric(target, k);
};
$$(".switch[data-for]").forEach(sw => {
  apply(sw);
  sw.addEventListener("change", () => {
    apply(sw);
    const twin = $$(".switch[data-for]").find(s => s !== sw && s.dataset.key === sw.dataset.key);
    $$("input", twin).find(i => i.value === sw.querySelector("input:checked").value).checked = true;
    apply(twin);
  });
});

document.addEventListener("DOMContentLoaded", () => setLang(root.lang));
