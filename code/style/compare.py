"""python compare.py full full-2 ...: judge check totals per run"""
import json,sys,statistics as S
from collections import defaultdict
from pathlib import Path
H=Path(__file__).resolve().parent
for m in sys.argv[1:]:
    A=defaultdict(list);B=defaultdict(list);w=Counter=None;pol=tie=n=0;ratio=[];wrong=[]
    for f in sorted((H/m).glob("*-questions.json")):
        r=json.loads(f.read_text())
        for i,q in enumerate(r["items"]):
            k=[];b=f"{r['video']}-{i}"
            ratio.append(json.loads((H/m/f"{b}-tutor2.json").read_text())["words"]/q["words"])
            for x in(0,1):
                j=json.loads((H/m/f"{b}-judge-{x}.json").read_text());k.append(j["winner"]==j["lecturer"]);n+=1
                pol+="polished" in j["reason"];tie+=j["winner"]=="tie"
                if not k[-1]:wrong.append((r["course"],j["lecturer"],j["winner"],j["reason"]))
            A[r["course"]]+=k;B[r["course"]].append(all(k))
    print(m,{c:f"{sum(A[c])}/{len(A[c])} {sum(B[c])}/{len(B[c])}" for c in A},"all",sum(map(sum,A.values())),n,"both",sum(map(sum,B.values())),n//2,"ties",tie,"polished",pol,"median length ratio",round(S.median(ratio),2))
json.dump(wrong,open(H/m/"wrong.json","w"),ensure_ascii=False,indent=1)
