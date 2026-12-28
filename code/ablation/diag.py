import json,glob
from collections import Counter,defaultdict
data={json.loads(l)['id']:json.loads(l) for l in open('dataset.jsonl')}
print({k:type(v).__name__ for k,v in next(iter(data.values())).items()})
for v in('search-bm25','topics','full','embedding'):
    e=Counter(); lim=Counter(); lost=Counter(); tot=Counter()
    for f in glob.glob(f'results-rules-{v}/*-tutor.json'):
        r=json.load(open(f)); names={}
        for s in r['steps']:
            for t in s.get('tool_calls') or []:
                names[t['id']]=t['name']
                if t['name']=='list_graded_answers': lim[bool(t['args'].get('only_failed')),t['args'].get('limit')]+=1
            if s['type']!='ai':
                x=s.get('text') or s.get('content') or ''; x=x if isinstance(x,str) else json.dumps(x,ensure_ascii=False)
                if not x.lstrip().startswith(('{','[')): e[s.get('name') or names.get(s.get('tool_call_id')),x[:110]]+=1
        h,t=r['metrics']['hits'].get('answers',0),r['metrics']['total'].get('answers',0)
        ty=data[r['id']]['type']; lost[ty]+=t-h; tot[ty]+=t
    print('\n',v,'answers missed by type',{k:f'{lost[k]}/{tot[k]}' for k in sorted(tot)}); print(lim.most_common(8)); [print('  ',n,k) for k,n in e.most_common(12)]
r=json.load(open(sorted(glob.glob('results-rules-topics/*-tutor.json'))[0])); print([{k:str(x)[:80] for k,x in s.items()} for s in r['steps'][:3]])
