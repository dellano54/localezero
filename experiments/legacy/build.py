"""Build controlled contrast pairs. No test data is sent to training."""
import json, random, hashlib, re, unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x]
def dump(path,rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
T=[
('Select {x} for {u}.','{u} के लिए {x} चुनें।','Selecciona la opción {x} para {u}.'),
('Show {x} to {u}.','{u} को {x} दिखाएँ।','Muestra la opción {x} a {u}.'),
('Add {x} to {u}.','{u} में {x} जोड़ें।','Añade la opción {x} a {u}.'),
('Remove {x} from {u}.','{u} से {x} हटाएँ।','Elimina la opción {x} de {u}.'),
('Search for {x} in {u}.','{u} में {x} खोजें।','Busca la opción {x} en {u}.'),
('Hide {x} from {u}.','{u} से {x} छिपाएँ।','Oculta la opción {x} para {u}.'),
('Pin {x} in {u}.','{u} में {x} पिन करें।','Fija la opción {x} en {u}.'),
('Move {x} to {u}.','{x} को {u} में ले जाएँ।','Mueve la opción {x} a {u}.'),
('Highlight {x} in {u}.','{u} में {x} हाइलाइट करें।','Resalta la opción {x} en {u}.'),
('Enable {x} for {u}.','{u} के लिए {x} चालू करें।','Activa la opción {x} para {u}.'),
('Mark {x} as a favorite in {u}.','{u} में {x} को पसंदीदा के रूप में चिह्नित करें।','Marca la opción {x} como favorita en {u}.'),
('Display {x} in the sidebar for {u}.','{u} के लिए साइडबार में {x} दिखाएँ।','Muestra la opción {x} en la barra lateral para {u}.')]
RULE='Choose the matching sense. Use its translation verbatim inside the original tags. Keep variables unchanged. Return only the full localized string.'
def create(split):
    rnd=random.Random(450+len(split))
    rows=[]
    for line in (ROOT/'data'/'lexicon.tsv').read_text(encoding='utf-8-sig').splitlines():
        part,word,c,h,e,d,j,f=line.split('|')
        if split!=part:continue
        for lang,a,b,index in [('Hindi',h,j,1),('Spanish',e,f,2)]:
            for i in {'train':range(8),'dev':[8,9],'test':[10,11]}[split]:
                tag=rnd.choice(['b','i','strong','em'])
                var=['{user}','{name}','{list}','{menu}','{folder}','{profile}','{panel}','{tab}','{workspace}','{team}','{app}','{customer}'][i]
                wrap=lambda w:f'<{tag}>{w}</{tag}>'
                original=T[i][0].format(x=wrap(word),u=var)
                display=[f'{c} = {a}',f'{d} = {b}']
                rnd.shuffle(display)
                for sense,(context,target,other) in enumerate([(c,a,b),(d,b,a)]):
                    head=rnd.choice([f'Localize into {lang}. Product: {context}.',f'Translate to {lang} for a {context} interface.',f'Context: {context}. Target language: {lang}.']) if split=='train' else f'Translate this label into {lang}. Screen context: {context}.'
                    prompt=f"{head}\nGlossary for {word}: {'; '.join(display)}.\n{RULE}\nSource: {original}"
                    pair=f'{lang}-{word}-{i}'
                    rows.append(dict(id=f'{pair}-{sense}',pair=pair,lang=lang,word=word,tag=tag,var=var,context=context,target=target,other=other,source=original,prompt=prompt,completion=T[i][index].format(x=wrap(target),u=var)))
    rnd.shuffle(rows)
    return rows
def score(r,out):
    norm=lambda s:unicodedata.normalize('NFC',s.strip())
    out=norm(out); target=norm(r['target']);other=norm(r['other'])
    tag=r['tag']; exact=f'<{tag}>{target}</{tag}>'
    tags=re.findall(r'<[^<>]*>',out)
    tokens=re.findall(r'\{[^{}]*\}',out)
    body=out.replace(exact,'').replace(r['var'],'')
    correct=exact in out and other not in out.replace(exact,'') and out.count(exact)==1
    intact=tags==[f'<{tag}>',f'</{tag}>'] and tokens==[r['var']] and out.count('{')==out.count('}')==1 and out.count('<')==out.count('>')==2
    full=bool(re.search('[ऀ-ॿ]' if r['lang']=='Hindi' else '[a-zA-Záéíóúñ]',body)) and '\n' not in out
    return dict(term_inside_tag=correct,structure=intact,has_surrounding_text=full,passes=correct and intact and full,reference_exact=out==norm(r['completion']))
if __name__=='__main__':
    index={}; seen=set()
    for split in ['train','dev','test']:
        rows=create(split)
        assert len(rows)==len({r['prompt'] for r in rows})==dict(train=1280,dev=32,test=96)[split]
        assert not seen.intersection(r['word'] for r in rows)
        seen.update(r['word'] for r in rows)
        for r in rows:assert score(r,r['completion'])['passes'],r
        path=ROOT/'data'/f'{split}.jsonl'
        dump(path,[dict(prompt=r['prompt'],completion=r['completion']) for r in rows] if split=='train' else rows)
        index[path.name]=dict(n=len(rows),sha256=digest(path))
    (ROOT/'data'/'manifest.json').write_text(json.dumps(index,indent=2),encoding='utf8')
    print(index)
