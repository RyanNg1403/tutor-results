import json,glob,sys
from collections import Counter
from zipfile import ZipFile
docs=json.loads(ZipFile('corpus.zip').read('docs.json'))
q={(d['course'],d['student'],d['answer']):str(d['question']) for d in docs if d['kind']=='answers'}
data={json.loads(l)['id']:json.loads(l) for l in open('dataset.jsonl')}
for v in('search-bm25','topics','full'):
    c=Counter(); ex=[]; nr=Counter()
    for f in glob.glob(f'results-rules-{v}/*-tutor.json'):
        r=json.load(open(f)); row=data[r['id']]
        if row['type'] not in(2,3,6): continue
        listed=' '.join(str(s.get('content')) for s in r['steps'] if s.get('name')=='list_graded_answers')
        asked={x for s in r['steps'] for t in s.get('tool_calls') or [] if t['name']=='read_graded_answers' for x in t['args'].get('question_ids',[])}
        n=sum(1 for s in r['steps'] for t in s.get('tool_calls') or [] if t['name']=='read_graded_answers')
        used=any(s.get('name')=='list_graded_answers' for s in r['steps']); nr[len(asked)]+=1
        for a in row['key'].get('graded_answers',[]):
            qid=q[row['course_code'],row['student'],a]
            inreply=any(qid in r['link_handles'].get(h,'') and h in r['reply'] for h in r['link_handles']) or qid in r['reply']
            state='cited' if inreply else 'read, not cited' if qid in asked or(v=='full' and qid in listed) else 'listed, not read' if qid in listed else 'not listed' if used else 'never looked at answers'
            c[row['type'],state]+=1
            if state!='cited' and len(ex)<4: ex.append((r['id'],row['type'],state,row['question'][:230],len(asked)))
    print('\n',v); [print('  ',k,n) for k,n in sorted(c.items())]; print('  questions read per sample',sorted(nr.items()))
    if v=='topics': [print('  ',e) for e in ex]
