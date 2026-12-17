import sys,json,zipfile,hashlib,csv
from pathlib import Path
sys.path.insert(0,'../../work/lz/metrics31')
from sacrebleu.metrics import CHRF,BLEU
items=sorted(json.loads(zipfile.ZipFile('V3.1-input.zip').read('spanish.json')),key=lambda x:len(x['prompt']))
assert items==sorted(json.loads(zipfile.ZipFile('Colab-input.zip').read('spanish.json')),key=lambda x:len(x['prompt']))
refs={x['input']:x['output'] for x in map(json.loads,open('../../work/lz/test_multi_constraint.jsonl',encoding='utf8'))}
gold=[refs[x['prompt']] for x in items]
print(len(set(gold)),gold[0][:100])
with open('reports/v31/translation.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','all_terms_112','individual_665','chrF++','BLEU'])
 for m in ['base','V1','V2','V3','V3.1']:
  a=json.loads(zipfile.ZipFile('LocaleZero-results.zip').read('external_'+m+'.json')) if m in ('base','V1') else json.loads(Path('reports',('v3' if m=='V3' else 'v31'),'external_'+m+'.json').read_text(encoding='utf8'))
  assert len(a)==112 and all(x['id']==y['id'] and x['count']==len(y['terms']) and ('prompt_sha256' not in x or x['prompt_sha256']==hashlib.sha256(y['prompt'].encode()).hexdigest()) for x,y in zip(a,items))
  hyp=[x['output'].strip() for x in a]
  row=[m,sum(x['all_terms'] for x in a),sum(x['count']-len(x['missing']) for x in a),*[round(metric.corpus_score(hyp,[gold]).score,2) for metric in [CHRF(word_order=2),BLEU()]]]
  print(row);w.writerow(row)
