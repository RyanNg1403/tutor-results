"""Main run totals: Tutor 1's score per question (win 1, tie 0.5, loss 0, mean of both orders)."""
import json,random,sys,statistics as S
from collections import Counter,defaultdict
from pathlib import Path
from report import cost
H=Path(__file__).resolve().parent;O=H/(sys.argv[1] if len(sys.argv)>1 else "main")
score=defaultdict(dict);win=Counter();calls=Counter();total=0;first=[];ratio=[]
for f in sorted(O.glob("*-tutor1.json")):
    n=f.name[:-12];vid=n[:-2];t=json.loads(f.read_text());total+=sum(map(cost,t["usage"]));calls[len(t["reads"])]+=1
    ratio.append(t["words"]/json.loads((H/"full"/f"{n}-tutor2.json").read_text())["words"]);p=[]
    for o in(0,1):
        j=json.loads((O/f"{n}-judge-{o}.json").read_text());total+=cost(j["usage"])
        p.append(.5 if j["winner"]=="tie" else float(j["winner"]==j["tutor1"]));win[p[-1]]+=1;first.append(j["winner"]=="A")
    score[j["course"]].setdefault(vid,[]).append(S.mean(p))
def ci(videos,k=10000):
    # resample videos, since two questions can share one transcript
    r=random.Random(2026);v=list(videos);m=[]
    for _ in range(k):
        x=[s for w in r.choices(v,k=len(v)) for s in w];m.append(sum(x)/len(x))
    m.sort();return m[int(.025*k)],m[int(.975*k)]
if __name__=="__main__":
    for c,d in [*score.items(),("all",{v:s for d in score.values() for v,s in d.items()})]:
        x=[s for v in d.values() for s in v];lo,hi=ci(d.values());print(c,len(x),"questions, Tutor 1 score",round(S.mean(x),3),f"95% CI {lo:.3f}-{hi:.3f}","both-win",x.count(1),"split",sum(0<s<1 for s in x),"both-lose",x.count(0))
    print("judgments",dict(win),"picked first",round(S.mean(first),3),"tool calls per answer",dict(sorted(calls.items())),"length ratio T1/T2",round(S.median(ratio),2),f"cost ${total:.3f}")
