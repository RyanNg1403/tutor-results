# /// script
# dependencies = ["playwright"]
# ///
"""Take the screenshots of the guide behind the "?" button. Needs Chrome.

    python3 -m http.server 8137      (in the repository root, in another terminal)
    uv run site/make_tour.py
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8137/"
OUT = Path(__file__).resolve().parent / "tour"
W, H, PAD = 1280, 800, 8
PLACE = """el => {
  const r = el.getBoundingClientRect(), top = r.height > innerHeight - 160 ? r.top - 90 : r.top < 0 || r.bottom > innerHeight - 24 ? r.top - (innerHeight - r.height) / 2 : 0;
  scrollBy({top, behavior: 'instant'}); const b = el.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; }"""

guides = json.loads((OUT / "guides.json").read_text(encoding="utf-8"))
for old in OUT.glob("*.jpg"):
    old.unlink()
with sync_playwright() as p:
    page = p.chromium.launch(channel="chrome").new_context(viewport={"width": W, "height": H}, device_scale_factor=1.5, reduced_motion="reduce").new_page()
    page.add_init_script("localStorage.setItem('guide', '[]')")
    for lang in ("vi", "en"):
        shots = {}
        for guide in guides:
            for frame in guide["frames"]:
                url = f"{BASE}{frame['page']}{'&' if '?' in frame['page'] else '?'}lang={lang}"
                page.goto(url, wait_until="networkidle")
                page.evaluate("document.fonts.ready")
                page.add_style_tag(content="html{scrollbar-width:none;scrollbar-gutter:auto}")
                box = page.locator(f"{frame['at']} >> visible=true").first.evaluate(PLACE)
                x0, y0, x1, y1 = max(box[0] - PAD, 7), max(box[1] - PAD, 7), min(box[2] + PAD, W - 7), min(box[3] + PAD, H - 7)
                assert x1 > x0 and y1 > y0, frame
                key = frame["page"], page.evaluate("scrollY")
                if key not in shots:
                    shots[key] = f"{lang}-{len(shots) + 1}.jpg"
                    page.screenshot(path=OUT / shots[key], type="jpeg", quality=78)
                frame.setdefault("shot", {})[lang] = [shots[key], *(round(100 * v, 2) for v in (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H))]
(OUT / "tour.json").write_text(json.dumps([{"vi": g["vi"], "en": g["en"], "frames": [{"vi": f["vi"], "en": f["en"], "shot": f["shot"]} for f in g["frames"]]} for g in guides], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(list(OUT.glob("*.jpg"))), "screenshots")
