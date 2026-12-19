"""Matched CPU test. Run python compare.py BASE_DIRECTORY ADAPTER_DIRECTORY."""
import sys,time,json,os
os.environ['HF_HUB_OFFLINE']='1'
from build import ROOT, read, digest
from evaluate import evaluate
import torch
from torch import nn
from transformers import AutoModelForImageTextToText,AutoTokenizer
from safetensors.torch import load_file
from pathlib import Path
torch.set_num_threads(4)
torch.set_grad_enabled(False)

base,adapter=sys.argv[1:3]
path=ROOT/'data/test.jsonl'
assert digest(path)==json.loads((ROOT/'data/manifest.json').read_text())[path.name]['sha256']
rows=read(path)
report=ROOT/'reports'
report.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(base,padding_side='left')
model=AutoModelForImageTextToText.from_pretrained(base,dtype=torch.bfloat16,local_files_only=True).eval()
cfg=json.loads((Path(adapter)/'adapter_config.json').read_text())
assert cfg['bias']=='none' and not cfg.get('use_rslora') and not cfg.get('use_dora')
weights=load_file(Path(adapter)/'adapter_model.safetensors')
active=False
class Projection(nn.Module):
    def __init__(self,layer,name):
        super().__init__()
        assert layer.bias is None
        self.weight=layer.weight

        prefix='base_model.model.'+name+'.lora_'
        self.a=weights.pop(prefix+'A.weight',None)
        if self.a is not None:
            self.a=self.a.float()
            self.b=weights.pop(prefix+'B.weight').float()
    def forward(self,x):
        y=torch.cat([nn.functional.linear(x.float(),w.float()) for w in self.weight.split(8192)],dim=-1)
        if active and self.a is not None:
            y=y+((x.float()@self.a.T)@self.b.T)*(cfg['lora_alpha']/cfg['r'])
        return y
for i,layer in enumerate(model.model.language_model.layers):
    for name,module in list(layer.named_modules()):
        if isinstance(module,nn.Linear):
            layer.set_submodule(name,Projection(module,f'model.language_model.layers.{i}.{name}'))
    for mod in layer.modules():
        if not isinstance(mod,Projection):
            for param in mod.parameters(recurse=False): param.data=param.data.float()
assert not weights,list(weights)[:2]
model.lm_head=Projection(model.lm_head,'lm_head')
model.model.language_model.embed_tokens.register_forward_hook(lambda m,i,o:o.float())
model.model.language_model.norm.float()
model.model.language_model.rotary_emb.float()
print('Loaded',flush=True)
pred={'base':[],'control':[]}
bs=24
for start in range(0,len(rows),bs):
    group=rows[start:start+bs]
    prompts=[tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in group]
    x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt')
    for label in pred:
        active=label=='control'
        t=time.time()
        ids=model.generate(**x,max_new_tokens=48,do_sample=False,use_cache=True)
        outputs=tok.batch_decode(ids[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        pred[label].extend(dict(id=r['id'],output=o) for r,o in zip(group,outputs))
        (report/(label+'.jsonl')).write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pred[label]),encoding='utf8')
        print(label,len(pred[label]),time.time()-t,repr(outputs[0]),flush=True)
result={k:evaluate(rows,v) for k,v in pred.items()}
(report/'comparison.json').write_text(json.dumps(result,indent=2))
print(result)


