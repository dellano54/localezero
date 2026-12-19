"""Package the downloaded V3.1 adapter and create a new Colab benchmark without changing V2."""
import json,hashlib,zipfile,nbformat as nb
from pathlib import Path
from build import ROOT,digest,read,score
D=ROOT/'data'
for file,meta in json.loads((D/'manifest-v3.json').read_text()).items():
    assert digest(D/file)==meta['sha256']
old=ROOT/'Colab-input.zip'
assert digest(old)=='28b3482d0ebccd63c2ccb08c1a8bef33390af1850e74056f5f5f1c8986cf4dbe'
fresh=read(D/'v3-holdout.jsonl')
assert len(fresh)==288 and all(score(x,x['completion'])['passes'] for x in fresh)
def bundle(adapter):
    path=ROOT/'V3.1-input.zip'
    with zipfile.ZipFile(old) as src,zipfile.ZipFile(adapter) as new,zipfile.ZipFile(path,'w') as out:
        for f in ['adapter_model.safetensors','adapter_config.json']:
            a,b=src.read('V2/'+f),new.read(f)
            if f.endswith('safetensors'):
                assert a!=b
                for data in [a,b]:
                    n=int.from_bytes(data[:8],'little')
                    assert len([k for k in json.loads(data[8:8+n]) if 'lora_' in k])==192
            out.writestr('V2/'+f,a)
            out.writestr('V3.1/'+f,b)
        for f in ['test.jsonl','spanish.json']:out.writestr(f,src.read(f))
        out.write(D/'v3-holdout.jsonl','fresh.jsonl')
    return digest(path)

def notebook(sha):
    book=nb.read(ROOT/'notebooks/archive/LocaleZero.ipynb',as_version=4)
    cells=book.cells
    cells[0].source="""# LocaleZero V2 and V3.1 · translation fidelity
Run on a T4 with V3.1-input.zip in session storage or select the file when prompted. Keep the weights private.

The first 96 examples are a regression test. The separate 288 examples test six unseen terms and six instruction contrasts in both languages. Check both the meaning of the action and the context. Exact reference matches can miss legitimate synonyms. Distinct translations can both be wrong. Review blind.csv before opening key.csv.

The final diagnostic checks glossary inclusion across 112 Spanish prompts from [Tencent IFMTBench](https://huggingface.co/datasets/tencent/IFMTBench) revision 0d63f2612a0e974e6d496a2e5ed798904022b185. Official scoring requires further evaluation."""
    cells[2].source=cells[2].source.replace(digest(old),sha).replace('Colab-input.zip','V3.1-input.zip').replace('upload=files.upload()\nraw=next(iter(upload.values()))',"""p=Path('/content/V3.1-input.zip')
raw=p.read_bytes() if p.exists() else next(iter(files.upload().values()))""").replace("print('Verified both checkpoints and 208 evaluation items.')","""fresh=list(map(json.loads,z.read('fresh.jsonl').decode().splitlines()))
assert len(fresh)==288
print('Verified both checkpoints and 496 prompts.')""")
    cells[3].source=cells[3].source.replace("['V1','V2','base']","['V2','V3.1','base']")
    cells[4].source=cells[4].source.replace("labels=['base','V1','V2']","labels=['V2','V3.1']").replace("if task=='local':","if task!='external':").replace("rec=dict(id=r['id'],","rec=dict(prompt_sha256=hashlib.sha256(r['prompt'].encode()).hexdigest(),id=r['id'],").replace("localezero_results","v31_results").replace("rec['action_cue']=patterns","rec['action_cue']=None if task=='fresh' else patterns")
    cells[-1].source=cells[-1].source.replace('LocaleZero-results','V3.1-results')
    cells.insert(5,nb.v4.new_code_cell("""import random
blind=[]; key=[]; rng=random.Random(54321)
stats=[]
for label in labels:
    preds=run(label,fresh,'fresh',8,96)
    senses=defaultdict(list);actions=defaultdict(list)
    for r,x in zip(fresh,preds):
        assert r['id']==x['id']
        senses[r['pair']].append(x['passes'])
        actions[r['action_pair']].append(x['output'].strip())
        blind.append((label,dict(source=r['source'],reference=r['completion'],output=x['output'].strip(),meaning_ok='',fluent='')))
    assert len(actions)==len(senses)==144 and all(len(g)==2 for g in [*actions.values(),*senses.values()])
    stats.append(dict(model=label,passed_288=sum(x['passes'] for x in preds),pairs_144=sum(map(all,senses.values())),
        unchanged_despite_action_change=sum(a==b for a,b in actions.values()),exact=sum(x['reference_exact'] for x in preds),at_limit=sum(x['at_limit'] for x in preds)))
    for x in preds:key.append((label,x['id']))
order=list(range(len(key)));rng.shuffle(order)
pd.DataFrame([blind[i][1] for i in order]).to_csv(results/'blind.csv',index_label='row')
pd.DataFrame([key[i] for i in order],columns=['model','id']).to_csv(results/'key.csv',index_label='row')
pd.DataFrame(stats).to_csv(results/'fresh.csv',index=False)
display(pd.DataFrame(stats))"""))
    cells[3].source=cells[3].source.replace('torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16','torch.float16')
    cells[2].source=cells[2].source.replace('raw=p.read_bytes()', '''import time
if p.exists():
    for _ in range(240):
        if p.stat().st_size >= '''+str((ROOT/'V3.1-input.zip').stat().st_size)+''':break
        time.sleep(1)
raw=p.read_bytes()''')
    nb.validate(book)
    for c in cells:
        if c.cell_type=='code':compile(c.source,'colab','exec')
    return book
if __name__=='__main__':
    nb.write(notebook(bundle(ROOT/'LocaleZero-V3.1.zip')),ROOT/'notebooks/archive/LocaleZero-V3.1.ipynb')
