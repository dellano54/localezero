from build import ROOT,read,dump,digest,re,json,random
from collections import Counter
import sys
D=ROOT/'data'
for name,meta in json.loads((D/'manifest.json').read_text()).items():
    assert digest(D/name)==meta['sha256']
lex=[l.split('|') for l in (ROOT/'data'/'lexicon.tsv').read_text(encoding='utf-8-sig').splitlines()]
words=[l[1:] for l in lex if l[0]=='train']
words.extend(l.split('|') for l in (ROOT/'data'/'lexicon-v2.tsv').read_text(encoding='utf-8-sig').splitlines())
assert len(words)==len({l[0] for l in words})==72
assert not {l[1] for l in lex if l[0]!='train'} & {l[0] for l in words}
rng=random.Random(314159)
data=read(D/'train.jsonl')
counts=Counter(v1=len(data))
tokens=lambda s:sorted(re.findall(r'<[^>]+>|\{\w+\}|%\d+\$s',s))
def add(kind,prompt,src,out,terms):
    assert tokens(src)==tokens(out) and all(t in out for t in terms)
    if kind=='json':
        assert json.loads(src).keys()==json.loads(out).keys()
    counts[kind]+=1
    data.append(dict(prompt=prompt+'\n'+src,completion=out))
templates=[
('Copy X from {from} to {to}.','{from} से {to} में X कॉपी करें।','Copia la opción X de {from} a {to}.'),
('Do you want to restore X for {user}?','क्या आप {user} के लिए X बहाल करना चाहते हैं?','¿Quieres restaurar la opción X para {user}?'),
('Unable to load X. Try again in {seconds} seconds.','X लोड नहीं हो सका। {seconds} सेकंड बाद फिर से कोशिश करें।','No se pudo cargar la opción X. Vuelve a intentarlo en {seconds} segundos.'),
('Open X in {workspace} and verify the changes.','{workspace} में X खोलें और बदलावों की पुष्टि करें।','Abra la opción X en {workspace} y compruebe los cambios.'),
('Hi {name}, your shortcut to X is ready.','नमस्ते {name}, X का शॉर्टकट तैयार है।','Hola, {name}. Tu acceso directo a X está listo.'),
('We could not find X in {section}. Check the spelling or use a different search.','हमें {section} में X नहीं मिला। वर्तनी जाँचें या कुछ और खोजें।','No encontramos la opción X en {section}. Revisa la ortografía o prueba con otra búsqueda.'),
('Review X before saving.','सहेजने से पहले X की समीक्षा करें।','Revise la opción X antes de guardar.'),
('The entry “X” was updated by {author} on {day}.','{author} ने {day} को “X” प्रविष्टि अपडेट की।','{author} actualizó la entrada «X» el {day}.'),
('To continue, choose “X” and enter your access code. The code expires after ten minutes.','आगे बढ़ने के लिए “X” चुनें और अपना एक्सेस कोड दर्ज करें। कोड दस मिनट बाद समाप्त हो जाता है।','Para continuar, seleccione «X» e introduzca su código de acceso. El código caduca a los diez minutos.'),
('Download the report for X. Keep a copy for your records.','X की रिपोर्ट डाउनलोड करें। अपने रिकॉर्ड के लिए एक प्रति रखें।','Descargue el informe de X. Guarde una copia para sus archivos.'),
('Compare X and Y in {project}.','{project} में X और Y की तुलना करें।','Compara las opciones «X» y «Y» en {project}.'),
('Choose X or Y. You can change this preference later.','X या Y चुनें। आप यह प्राथमिकता बाद में बदल सकते हैं।','Elige «X» o «Y». Puedes cambiar esta preferencia más adelante.')]
for n,(word,c,h,e,d,j,f) in enumerate(words):
    for idx,lang,a,b in [(1,'Hindi',h,j),(2,'Spanish',e,f)]:
        for k,tpl in enumerate(templates):
            tag=rng.choice(['b','em','strong','i','u','span'])
            wrap=lambda s:f'<{tag}>{s}</{tag}>' if k not in [7,8,9,11] else s
            g=[(c,a),(d,b)]
            rng.shuffle(g)
            gloss='; '.join(f'{ctx} = {v}' for ctx,v in g)
            second=words[(n+17+k)%len(words)]
            y=second[idx+1]
            fmt=lambda s,x,z:s.replace('X',wrap(x)).replace('Y',z)
            src=fmt(tpl[0],word,second[0])
            for ctx,target in g:
                out=fmt(tpl[idx],target,y)
                kind='markup'
                terms=[wrap(target)]
                rule='Use the exact glossary spelling and capitalization. Preserve tags and variables. Return only the translation.'
                if k in (3,6,8,9):rule+=' Use a formal tone.'
                if k in (1,4,5,10,11) and idx==2:rule+=' Use informal singular Spanish.'
                if k in [2,6]:
                    kind='json'
                    pack=lambda s:json.dumps(dict(id=f'ui_{n}_{k}',message=s),ensure_ascii=False,separators=(',',':'))
                    src=pack(fmt(tpl[0],word,second[0]))
                    out=pack(out)
                    rule+=' Return valid JSON. Translate only the message value. Preserve keys and id.'
                if k in [7,8,9]:kind='prose'
                if k>=10:
                    kind='two_terms'
                    terms.append(y)
                    rule+=f' Also translate {second[0]} as {y} verbatim.'
                header=[f'Context: {ctx}. Target language: {lang}.',f'Translate from English into {lang} for this setting: {ctx}.',f'The user is working with {ctx}. Localize the text below into {lang}.'][k%3]
                p=f'{header}\nGlossary for {word}: {gloss}.\n{rule}\nSource:'
                if k in [8,9]:
                    p=f'Translate the following passage into {lang} for {ctx}. Use the required terms: {word} → {target}, '+(['access code → ','report → '][k-8])+([['एक्सेस कोड','रिपोर्ट'],['código de acceso','informe']][idx-1][k-8])+'. '+rule
                add(kind,p,src,out,terms)
assert len(data)==len({r['prompt'] for r in data})
assert not {r['prompt'] for r in data}&{r['prompt'] for s in ['test','dev'] for r in read(D/(s+'.jsonl'))}
if len(sys.argv)>1:
    ref=read(sys.argv[1])
    assert len(ref)==2838
    assert not {r['prompt'].strip() for r in data}&{r['input'].strip() for r in ref}
    assert not {r['prompt'].splitlines()[-1].strip() for r in data}&{r['origin_text'].strip() for r in ref}
rng.shuffle(data)
path=D/'LocaleZero-v2.jsonl'
dump(path,data)
manifest=dict(rows=len(data),counts=counts,sha256=digest(path))
(D/'manifest-v2.json').write_text(json.dumps(manifest,indent=2))
print(manifest)

