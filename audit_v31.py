from build import *
import zipfile,csv,collections
from collections import defaultdict
R=ROOT/'reports'/'v31'
def write(name,rows):
    with (R/name).open('w',encoding='utf-8',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
summary=[]
external=[]
inputs=zipfile.ZipFile(ROOT/'V3.1-input.zip')
for label in ['V2','V3.1']:
    for kind,n in [('local',96),('fresh',288),('external',112)]:
        file=R/f'{kind}_{label}.json'
        if not file.exists():continue
        ref=sorted(json.loads(inputs.read('spanish.json')),key=lambda x:len(x['prompt'])) if kind=='external' else read(ROOT/'data'/('test.jsonl' if kind=='local' else 'v3-holdout.jsonl'))
        rows=json.loads(file.read_text(encoding='utf8'))
        assert len(rows)==len(ref)==n
        pairs=defaultdict(list);actions=defaultdict(list)
        for x,y in zip(ref,rows):
            assert x['id']==y['id'] and hashlib.sha256(x['prompt'].encode()).hexdigest()==y['prompt_sha256']
            out=y['output'].strip()
            if kind=='external':
                norm=lambda s:unicodedata.normalize('NFC',s).casefold()
                missing=[t for t in x['terms'] if norm(t) not in norm(out)]
                assert y['missing']==missing and y['all_terms']==(not missing)
            else:
                assert all(y[k]==v for k,v in score(x,out).items())
                pairs[x['pair']].append(y['passes'])
                if kind=='fresh':actions[x['action_pair']].append(out)
        if kind=='external':
            external.append(dict(model=label,all_terms_112=sum(r['all_terms'] for r in rows),terms_found=sum(r['count']-len(r['missing']) for r in rows),total_terms=sum(r['count'] for r in rows),at_limit=sum(r['at_limit'] for r in rows)))
        else:
            assert len(pairs)==n//2
            summary.append(dict(model=label,test=kind,n=n,passed=sum(y['passes'] for y in rows),pairs=sum(map(all,pairs.values())),term=sum(y['term_inside_tag'] for y in rows),structure=sum(y['structure'] for y in rows),exact=sum(y['reference_exact'] for y in rows),unchanged_despite_action_change=sum(a==b for a,b in actions.values()) if actions else '',at_limit=sum(y['at_limit'] for y in rows)))
print(summary,external)
write('checks.csv',summary)
if len(external)==2:
    write('external_glossary_only.csv',external)
    with zipfile.ZipFile(ROOT/'V3.1-results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in R.iterdir():
            if p.is_file():z.write(p,p.name)
