"""Aggregate the locked evaluation. Treat each reversed glossary as a repeated measurement."""
from build import ROOT,read,score,digest
from evaluate import evaluate
from collections import defaultdict,Counter
import json,re,sys,unicodedata
p=ROOT/'reports'/'q4'
rows=read(ROOT/'data/test.jsonl')
rev=read(p/'reversed.jsonl')
assert len(rows)==len(rev)==96
for a,b in zip(rows,rev):
    original=a['prompt'].splitlines()
    modified=b['prompt'].splitlines()
    assert original[0]==modified[0] and original[2:]==modified[2:]
    assert original[1].split(': ',1)[1][:-1].split('; ')==modified[1].split(': ',1)[1][:-1].split('; ')[::-1]
summary={}
events={}
for model in sys.argv[1:]:
    results=defaultdict(list)
    reports={}
    for name,items in [('original',rows),('reversed',rev)]:
        path=p/(model+('' if name=='original' else '-reverse')+'.jsonl')
        pred=read(path)
        reports[name]=evaluate(items,pred)
        reports[name]['stop']=dict(Counter(x['stop'] for x in pred))
        for r,x in zip(items,pred):
            assert r['id']==x['id']
            results[r['pair']].append(score(r,x['output'])['passes'])
    assert all(len(l)==4 for l in results.values())
    events[model]={k:all(l) for k,l in results.items()}
    reports['both_contexts_both_orders']=sum(events[model].values())
    reports['order_changed_pass_fail']=sum(l[i]!=l[i+2] for l in results.values() for i in (0,1))
    summary[model]=reports
if 'v2' in events:
    for m,e in events.items():
        if m=='v2':continue
        summary['v2 vs '+m]=dict(gained=[k for k in e if events['v2'][k] and not e[k]],lost=[k for k in e if not events['v2'][k] and e[k]])
(p/'comparison.json').write_text(json.dumps(summary,indent=2))
for m in events:
    print(m,[(summary[m][order]['all']['passes'],summary[m][order]['all']['both_pass']) for order in ['original','reversed']],summary[m]['both_contexts_both_orders'])
