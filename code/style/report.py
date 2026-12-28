"""python report.py trial|sample|full"""
import json,sys
from pathlib import Path
def cost(u):
    d=u["input_tokens_details"];c=d.get("cached_tokens") or 0;w=d.get("cache_write_tokens") or 0
    return ((u["input_tokens"]-c-w)*.1+c*.01+w*.125+u["output_tokens"]*.5)/1e6

def main():
    H=Path(__file__).resolve().parent;out=H/sys.argv[1]
    titles={v["video_id"]:v["title"] for c in("CS116","CS431","IT001") for v in json.loads((H.parent/"style"/c/"input/videos.json").read_text())}
    total=0;judged=[];both=[]
    for f in sorted(out.glob("*-questions.json")):
        r=json.loads(f.read_text());print("\n##",r["course"],titles[r["video"]])
        for l in r["log"]:
            if "usage" in l: total+=cost(l["usage"]);print("  attempt",l["attempt"],"returned",l["returned"])
            else: print("  ",l["problem"] or "ok",l["words"],"words, edits",l["edits"],l["edit_rate"])
        for i,q in enumerate(r["items"]):
            n=f"{r['video']}-{i}";t=json.loads((out/f"{n}-tutor2.json").read_text());total+=cost(t["usage"])
            print("Q:",q["question"]);print("LECTURER",q["words"],":",q["passage"]);print("TUTOR2",t["words"],":",t["text"])
            ok=[]
            for o in(0,1):
                j=json.loads((out/f"{n}-judge-{o}.json").read_text());total+=cost(j["usage"]);ok.append(j["winner"]==j["lecturer"])
                print("  judge","RIGHT" if ok[-1] else "WRONG",j["winner"],"|",j["reason"])
            judged+=ok;both.append(all(ok))
    print(f"\njudgments {sum(judged)}/{len(judged)}, both orders {sum(both)}/{len(both)}, cost ${total:.4f}")

if __name__=="__main__": main()
