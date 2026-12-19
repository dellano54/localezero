from pathlib import Path
import io, json, hashlib, tarfile, zipfile
import nbformat as nb
import zstandard

archive = next((Path.home()/'Downloads').glob('*ebfa6a9c.tgz'))
with tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(archive.open('rb')).read())) as source:
    state = json.load(source.extractfile('./trainer_state.json'))
    assert state['epoch'] == 3
    with zipfile.ZipFile('LocaleZero-V4.zip','w') as adapter:
        for name in ('adapter_config.json','adapter_model.safetensors'):
            adapter.writestr(name,source.extractfile('./'+name).read())
    print('V4 optimizer updates',state['global_step'])

with zipfile.ZipFile('IFMTBench-adapters.zip','w') as bundle:
    for model in ('V3.1','V4'):
        with zipfile.ZipFile(f'LocaleZero-{model}.zip') as adapter:
            for name in adapter.namelist():
                bundle.writestr(f'{model}/{name}',adapter.read(name))
sha = hashlib.sha256(Path('IFMTBench-adapters.zip').read_bytes()).hexdigest()
previous = nb.read('notebooks/archive/LocaleZero-V3.1.ipynb',as_version=4)
load_models = previous.cells[3].source.replace("['V2','V3.1','base']","['V3.1','V4','base']")
generate = previous.cells[4].source.split('@torch.inference_mode()')[1].split('def run(')[0]
book=nb.v4.new_notebook(metadata=previous.metadata)
book.cells=[
nb.v4.new_markdown_cell('# LocaleZero V3.1 and V4 on IFMTBench\n\nThe matched pilot samples 12 unique sources per official single-constraint label. The full split can be selected in the setup cell. Add the judge credentials through Colab Secrets to score style, context, and the glossary fallback.'),
previous.cells[1],
nb.v4.new_code_cell(f"""from pathlib import Path
import os, subprocess, hashlib, io, json, zipfile, random
from google.colab import files
from safetensors.torch import load
root=Path('/content/Hy-MT2')
if not root.exists():
    subprocess.check_call(['git','clone','https://github.com/Tencent-Hunyuan/Hy-MT2.git',str(root)])
subprocess.check_call(['git','-C',str(root),'checkout','--detach','b3e25e3d3cee691e1ae5e3a52ff2ac9f06d40e0b'])
official=root/'IFMTBench'
subprocess.check_call(['pip','install','-q','-r',str(official/'requirements.txt')])
p=Path('/content/IFMTBench-adapters.zip')
raw=p.read_bytes() if p.exists() else next(iter(files.upload().values()))
assert hashlib.sha256(raw).hexdigest()=='{sha}'
z=zipfile.ZipFile(io.BytesIO(raw))
FULL=False
rows=[json.loads(line) for line in (official/'data/test_single_constraint.jsonl').read_text().splitlines()]
groups={{}}
for row in rows:
    groups.setdefault(tuple(row['class']),{{}}).setdefault(row['origin_text'],row)
rng=random.Random(20261214)
items=rows if FULL else [row for group in groups.values() for row in rng.sample(list(group.values()),min(12,len(group)))]
items=[dict(x, original_md5=x['md5'], md5=hashlib.sha256(x['input'].encode()).hexdigest()) for x in items]
assert len(set(x['md5'] for x in items))==len(items)
print('Cases per label',[(k,sum(tuple(x['class'])==k for x in items)) for k in groups])
out=Path('/content/localezero_ifmt')
out.mkdir(exist_ok=True)
def write(name, records):
    (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\\n' for r in records))
write('inputs.jsonl',items)
"""),
nb.v4.new_code_cell(load_models),
nb.v4.new_code_cell('@torch.inference_mode()'+generate+"""
from tqdm.auto import tqdm
ordered=sorted(items,key=lambda r:len(r['input']))
for label in ['V3.1','V4']:
    select(label)
    path=out/(label+'.jsonl')
    done={x['md5'] for x in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    pending=[x for x in ordered if x['md5'] not in done]
    with path.open('a',encoding='utf8') as stream:
        for start in tqdm(range(0,len(pending),4),desc=label):
            group=pending[start:start+4]
            answers,caps=generate([{'prompt':r['input']} for r in group],4096)
            for r,answer,cap in zip(group,answers,caps):
                stream.write(json.dumps(dict(md5=r['md5'],response=answer,at_limit=cap),ensure_ascii=False)+'\\n')
            stream.flush()
"""),
nb.v4.new_code_cell("""from google.colab import userdata
import shutil
judge_env=os.environ.copy()
for name in ['LLM_API_BASE','LLM_API_KEY','LLM_MODEL_NAME']:
    try:
        judge_env[name]=userdata.get(name)
    except (userdata.SecretNotFoundError,userdata.NotebookAccessError):
        pass
judged=all(judge_env.get(k) for k in ['LLM_API_BASE','LLM_API_KEY','LLM_MODEL_NAME'])
print('Judge enabled:',judged)
for label in ['V3.1','V4']:
    args=['python','run_eval.py','--input_data',str(out/'inputs.jsonl'),'--input_response',str(out/(label+'.jsonl')),'--output_dir',str(out/label)]
    subprocess.check_call(args+([] if judged else ['--skip-llm']),cwd=official,env=judge_env)
files.download(shutil.make_archive('/content/IFMTBench-results','zip',out))
""")]
nb.validate(book)
for cell in book.cells:
    if cell.cell_type=='code': compile(cell.source,'notebook','exec')
nb.write(book,'notebooks/archive/LocaleZero-IFMTBench.ipynb')

