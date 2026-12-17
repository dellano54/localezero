import csv,re,collections
from pathlib import Path
R=Path('reports/v31')
blind=list(csv.DictReader((R/'blind.csv').open(encoding='utf8')))
def mask(t):return re.sub(r'<[^<>]+>[^<>]+</[^<>]+>','X',t.strip())
patterns=collections.Counter((mask(x['source']),mask(x['output'])) for x in blind)
ordered=sorted(patterns)
if __name__=='__main__':
 print(len(ordered))
 for i,(s,t) in enumerate(ordered):
  if i==0 or s!=ordered[i-1][0]:print(s)
  print(i,patterns[s,t],t[:95])
# Masked frames reviewed before joining back to model keys.
# Clear action + roles + qualifier. Require explicit frequency, accept synonyms and minor grammar errors.
import hashlib,json
assert len(ordered)==210
good={4,6,8,59,71,88,89,90,94,96,97,99,121,122,123,147,148,169,170,171,172,185,201}
assert len(blind)==576
key=list(csv.DictReader((R/'key.csv').open(encoding='utf8')))
assert len(key)==len(blind)
c=collections.Counter()
with (R/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['model','id','frame','clear_instruction','source','output','reference'])
 for x,y in zip(blind,key):
  assert x['row']==y['row']
  i=ordered.index((mask(x['source']),mask(x['output'])))
  clear=i in good
  c[y['model'],y['id'].split('-')[0],clear]+=1
  w.writerow([y['model'],y['id'],i,clear,x['source'],x['output'],x['reference']])
print(c)
