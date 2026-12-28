"""Profile-building inputs from the 70% videos only: profiles/<course>/input/."""
import json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;split=json.loads((H/"split.json").read_text())
for c,d in split.items():
    src=H.parent/"style"/c/"input";dst=H/"profiles"/c/"input";keep=set(d["profile"])
    if dst.exists(): shutil.rmtree(dst)
    (dst/"transcripts").mkdir(parents=True)
    videos=[v for v in json.loads((src/"videos.json").read_text()) if v["video_id"] in keep]
    pairing={k:v for k,v in json.loads((src/"pairing.json").read_text()).items() if k in keep}
    (dst/"videos.json").write_text(json.dumps(videos,ensure_ascii=False,indent=1));(dst/"pairing.json").write_text(json.dumps(pairing,ensure_ascii=False,indent=1))
    for v in keep: shutil.copy(src/"transcripts"/f"{v}.txt",dst/"transcripts")
    pages={(s["slide_id"],s["page"]) for v in pairing.values() for p in v for s in p["slide_pages"]};n=0
    for sid,page in pages:
        for ext in("txt","png"):
            f=src/"slides"/sid/f"p{int(page):03d}.{ext}"
            if f.exists(): (dst/"slides"/sid).mkdir(parents=True,exist_ok=True);shutil.copy(f,dst/"slides"/sid);n+=1
    held=set(d["test"])|set(d["unmapped"])
    text="".join(p.read_text() for p in dst.glob("*.json"))
    assert len(videos)==len(keep) and not any(h in text for h in held) and not any((dst/"transcripts"/f"{h}.txt").exists() for h in held)
    print(c,len(videos),"videos",len(pages),"slide pages",n,"files")
