import json,sys
from collections import defaultdict
from build import ROOT,read,score,digest

def evaluate(rows,predictions):
    byid={r['id']:r['output'] for r in predictions}
    if set(byid)!={r['id'] for r in rows} or len(byid)!=len(predictions):
        raise ValueError('Expect exactly one output per item')
    report={}
    for key in ['all','Hindi','Spanish']:
        subset=[r for r in rows if key=='all' or r['lang']==key]
        scores=[score(r,byid[r['id']]) for r in subset]
        groups=defaultdict(list)
        for r,s in zip(subset,scores):groups[r['pair']].append(s['passes'])
        assert all(len(pair)==2 for pair in groups.values())
        report[key]=dict(rows=len(subset),pairs=len(groups),both_pass=sum(all(p) for p in groups.values()),**{k:sum(s[k] for s in scores) for k in scores[0]})
    return report

if __name__=='__main__':
    split=sys.argv[1]
    assert split in ('dev','test')
    path=ROOT/'data'/(split+'.jsonl')
    assert digest(path)==json.loads((ROOT/'data/manifest.json').read_text())[path.name]['sha256']
    print(json.dumps(evaluate(read(path),read(sys.argv[2])),indent=2))
