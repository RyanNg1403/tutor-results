import json,glob,random
from collections import defaultdict,Counter
types={json.loads(l)['id']:json.loads(l)['type'] for l in open('dataset.jsonl')}
V=('search-bm25','topics','full','embedding'); R={}
for v in V: R[v]={(r:=json.load(open(f)))['id']:r for f in glob.glob(f'results-rules-{v}/*-tutor.json')}
m=lambda x:sum(x)/len(x)
for v in V:
    rs=R[v]; print('\n',v,len(rs),'short replies',sum(len(r['reply'])<50 for r in rs.values()),'errors',len(glob.glob(f'results-rules-{v}/errors/*')))
    for k in('precision','recall','f1'): print('  ',k,round(100*m([r['metrics'][k] for r in rs.values()]),1),end='')
    print('\n   by type',{t:(round(100*m([r['metrics']['f1'] for i,r in rs.items() if types[i]==t]),1),sum(types[i]==t for i in rs)) for t in sorted(set(types.values()))})
    print('  ',{k:round(m([float(r['usage'][k]) for r in rs.values()]),5) for k in('input_tokens','cached_tokens','output_tokens','calls','usd')},'max input',max(r['usage']['input_tokens'] for r in rs.values()),'total',round(sum(float(r['usage']['usd']) for r in rs.values()),2))
    kinds=defaultdict(lambda:[0,0])
    for r in rs.values():
        for k,n in r['metrics']['total'].items(): kinds[k][1]+=n; kinds[k][0]+=r['metrics']['hits'].get(k,0)
    print('   found by kind',{k:f'{a}/{b} {100*a/b:.1f}' for k,(a,b) in kinds.items()})
    print('  ',Counter(t['name'] for r in rs.values() for s in r['steps'] for t in s.get('tool_calls') or []).most_common())
    if v!=V[0]:
        d=[rs[i]['metrics']['f1']-R[V[0]][i]['metrics']['f1'] for i in rs]; random.seed(0)
        b=sorted(m(random.choices(d,k=len(d))) for _ in range(5000)); print('   F1 diff',round(100*m(d),1),'95% interval',round(100*b[125],1),round(100*b[4874],1))
