"""Create a fixed-size V3 candidate and an independent regression audit. No network."""
from build import ROOT,read,dump,digest,RULE
from collections import Counter
import csv,json,random,re,zipfile
D=ROOT/'data'
rng=random.Random(301)
v2=D/'LocaleZero-v2.jsonl'
assert digest(v2)=='cd402f6f14e717f48ee326952b5ecbb3b564744b1b950e095adbe21d509989d0'
rows=read(D/'train.jsonl')
original={r['prompt'] for r in rows}
fixes=0
for x in read(v2):
    p=x['prompt']
    if p in original: continue
    s=p.splitlines()[-1]
    if s.startswith(('Copy ','Do you want','Open ','Hi ','We could','The entry')): continue
    if s.startswith('Choose '):
        p,n=re.subn(r' or (\w+)\. \1ou can change',r' or \1. You can change',p)
        assert n==1
        fixes+=1
    out=x['completion'].replace(' लोड नहीं हो सका।',' को लोड करने में समस्या हुई।').replace('आप यह प्राथमिकता बाद में बदल सकते हैं।','आप यह सेटिंग बाद में बदल सकते हैं।')
    rows.append(dict(prompt=p,completion=out))
assert fixes==288 and len(rows)==3008
# Each two-line block varies the instruction while keeping glossary, formatting and roles fixed.
patterns="""Add X to your favorites in {workspace}.|{workspace} में X को अपने पसंदीदा में जोड़ें।|Añade la opción X a tus favoritos en {workspace}.
Remove X from your favorites in {workspace}.|{workspace} में X को अपने पसंदीदा से हटाएँ।|Quita la opción X de tus favoritos en {workspace}.
Set X as the default for {team}.|{team} के लिए X को डिफ़ॉल्ट बनाएँ।|Establece la opción X como predeterminada para {team}.
Set X as a favorite for {team}.|{team} के लिए X को पसंदीदा बनाएँ।|Marca la opción X como favorita para {team}.
Give X high priority in {queue}.|{queue} में X को उच्च प्राथमिकता दें।|Da prioridad alta a la opción X en {queue}.
Give X low priority in {queue}.|{queue} में X को कम प्राथमिकता दें।|Da prioridad baja a la opción X en {queue}.
In {project}, flag X as important.|{project} में X को महत्वपूर्ण के रूप में चिह्नित करें।|En {project}, marca la opción X como importante.
In {project}, flag X as a favorite.|{project} में X को पसंदीदा के रूप में चिह्नित करें।|En {project}, marca la opción X como favorita.
Pin X to the sidebar in {window}.|{window} के साइडबार में X को पिन करें।|Fija la opción X en la barra lateral de {window}.
Unpin X from the sidebar in {window}.|{window} के साइडबार से X को अनपिन करें।|Desancla la opción X de la barra lateral de {window}.
Show X in the toolbar of {editor}.|{editor} के टूलबार में X दिखाएँ।|Muestra la opción X en la barra de herramientas de {editor}.
Show X in the sidebar of {editor}.|{editor} के साइडबार में X दिखाएँ।|Muestra la opción X en la barra lateral de {editor}.
Hide X in the sidebar of {page}.|{page} के साइडबार में X छिपाएँ।|Oculta la opción X en la barra lateral de {page}.
Hide X in the main menu of {page}.|{page} के मुख्य मेन्यू में X छिपाएँ।|Oculta la opción X en el menú principal de {page}.
Move X from the sidebar to {folder}.|X को साइडबार से {folder} में ले जाएँ।|Mueve la opción X de la barra lateral a {folder}.
Move X from {folder} to the sidebar.|X को {folder} से साइडबार में ले जाएँ।|Mueve la opción X de {folder} a la barra lateral.
Share X with {person}.|{person} के साथ X साझा करें।|Comparte la opción X con {person}.
Do not share X with {person}.|{person} के साथ X साझा न करें।|No compartas la opción X con {person}.
Save X before closing {window}.|{window} बंद करने से पहले X सहेजें।|Guarda la opción X antes de cerrar {window}.
Save X after closing {window}.|{window} बंद करने के बाद X सहेजें।|Guarda la opción X después de cerrar {window}.
Copy X from {start} to {end}.|X को {start} से {end} में कॉपी करें।|Copia la opción X de {start} a {end}.
Copy X from {end} to {start}.|X को {end} से {start} में कॉपी करें।|Copia la opción X de {end} a {start}.
Only {owner} can edit X.|केवल {owner} ही X में बदलाव कर सकते हैं।|Solo {owner} puede editar la opción X.
Anyone except {owner} can edit X.|{owner} के अलावा कोई भी X में बदलाव कर सकता है।|Cualquiera excepto {owner} puede editar la opción X.
Restore X for {account}?|क्या {account} के लिए X बहाल करें?|¿Quieres restaurar la opción X para {account}?
Permanently delete X for {account}?|क्या {account} के लिए X को हमेशा के लिए मिटाएँ?|¿Quieres eliminar definitivamente la opción X para {account}?
Send X to {recipient} now.|X को अभी {recipient} को भेजें।|Envía la opción X a {recipient} ahora.
Send X to {recipient} tomorrow.|X को कल {recipient} को भेजें।|Envía la opción X a {recipient} mañana.
Keep X for at least {days} days.|X को कम से कम {days} दिन तक रखें।|Conserva la opción X durante al menos {days} días.
Keep X for at most {days} days.|X को अधिकतम {days} दिन तक रखें।|Conserva la opción X durante un máximo de {days} días.
If {name} approves, publish X.|अगर {name} मंज़ूरी दें, तो X प्रकाशित करें।|Si {name} da su aprobación, publica la opción X.
If {name} approves, archive X.|अगर {name} मंज़ूरी दें, तो X को संग्रह में रखें।|Si {name} da su aprobación, archiva la opción X.
Preview X in {workspace} without saving.|{workspace} में X को सहेजे बिना उसका पूर्वावलोकन देखें।|Previsualiza la opción X en {workspace} sin guardar.
Preview X in {workspace} and save it.|{workspace} में X का पूर्वावलोकन देखें और उसे सहेजें।|Previsualiza la opción X en {workspace} y guárdala.
Allow {member} to rename X.|{member} को X का नाम बदलने की अनुमति दें।|Permite que {member} cambie el nombre de la opción X.
Prevent {member} from renaming X.|{member} को X का नाम बदलने से रोकें।|Impide que {member} cambie el nombre de la opción X.""".splitlines()
lex=[s.split('|') for s in (ROOT/'data'/'lexicon.tsv').read_text(encoding='utf-8-sig').splitlines()]
words=[l[1:] for l in lex if l[0]=='train']+[s.split('|') for s in (ROOT/'data'/'lexicon-v2.tsv').read_text(encoding='utf-8-sig').splitlines()]
assert len(words)==72 and len(patterns)==36
rng.shuffle(words)
def generate(group,lines,testing=False):
    cases=[]
    for k in range(0,len(lines),2):
        for n,(w,c,h,e,d,j,f) in enumerate(group):
            if not testing and (n%6+(k//12)*(n//6))%6!=(k//2)%6: continue
            for lang,a,b,idx in [('Hindi',h,j,1),('Spanish',e,f,2)]:
                tag=rng.choice(['i','strong','em','b'])
                wrap=lambda v:f'<{tag}>{v}</{tag}>'
                g=[f'{c} = {a}',f'{d} = {b}']
                if (n//6+k//2+idx+n)%2:g.reverse()
                for t in [k,k+1]:
                    tpl=lines[t].split('|')
                    src=tpl[0].replace('X',wrap(w))
                    for sense,(ctx,target,other) in enumerate([(c,a,b),(d,b,a)]):
                        p=f"Localize into {lang}. Product: {ctx}.\nGlossary for {w}: {'; '.join(g)}.\n{RULE}\nSource: {src}"
                        row=dict(prompt=p,completion=tpl[idx].replace('X',wrap(target)))
                        if testing:
                            pair=f'{lang}-{w}-{t}'
                            row.update(id=f'{pair}-{sense}',pair=pair,word=w,lang=lang,context=ctx,source=src,tag=tag,target=target,other=other,action_pair=f'{lang}-{w}-{k//2}-{sense}')
                        cases.append(row)
    return cases
rows+=generate(words,patterns)
rng.shuffle(rows)
assert len(rows)==len({x['prompt'] for x in rows})==4736

from build import score
fresh="""draft|email composer|मसौदा|Borrador|airflow monitor|हवा का झोंका|Corriente de aire
match|sports calendar|मैच|Partido|search results|मिलान|Coincidencia
sample|music studio|ध्वनि नमूना|Muestra de audio|survey statistics|नमूना समूह|Muestra estadística
crane|bird atlas|सारस|Grulla|construction site|क्रेन|Grúa
star|night sky|तारा|Estrella|movie credits|फ़िल्म सितारा|Estrella de cine
wave|surf forecast|लहर|Ola|physics simulator|तरंग|Onda"""
probes="""Export X from {space} with comments.|{space} से X को टिप्पणियों सहित निर्यात करें।|Exporta la opción X de {space} con comentarios.
Export X from {space} without comments.|{space} से X को टिप्पणियों के बिना निर्यात करें।|Exporta la opción X de {space} sin comentarios.
Place X above {section}.|X को {section} के ऊपर रखें।|Coloca la opción X encima de {section}.
Place X below {section}.|X को {section} के नीचे रखें।|Coloca la opción X debajo de {section}.
Notify {admin} when X is available.|X उपलब्ध होने पर {admin} को सूचित करें।|Avisa a {admin} cuando la opción X esté disponible.
Notify {admin} when X is unavailable.|X उपलब्ध न होने पर {admin} को सूचित करें।|Avisa a {admin} cuando la opción X no esté disponible.
Find X in the footer of {document}.|{document} के पादलेख में X खोजें।|Busca la opción X en el pie de página de {document}.
Find X in the header of {document}.|{document} के शीर्षलेख में X खोजें।|Busca la opción X en el encabezado de {document}.
Back up X once for {client}.|{client} के लिए एक बार X का बैकअप लें।|Haz una copia de seguridad de la opción X una vez para {client}.
Back up X daily for {client}.|{client} के लिए रोज़ X का बैकअप लें।|Haz una copia de seguridad de la opción X a diario para {client}.
Lock X until {time}.|X को {time} तक लॉक रखें।|Mantén la opción X bloqueada hasta {time}.
Unlock X at {time}.|{time} पर X को अनलॉक करें।|Desbloquea la opción X a las {time}.""".splitlines()
hold=generate([x.split('|') for x in fresh.splitlines()],probes,True)
assert len(hold)==len({x['prompt'] for x in hold})==288
for x in hold:
    x['var']=re.search(r'\{\w+\}',x['source'])[0]
    assert score(x,x['completion'])['passes'],x
tests=hold+read(D/'test.jsonl')+read(D/'dev.jsonl')
assert not {x['word'] for x in tests}&{w[0] for w in words}
assert not {x['source'] for x in tests}&{x['prompt'].splitlines()[-1].removeprefix('Source: ') for x in rows}
external=json.loads(zipfile.ZipFile(ROOT/'Colab-input.zip').read('spanish.json'))
assert not {r['prompt'] for r in rows}&{x['prompt'] for x in tests+external}
tokens=lambda s:sorted(re.findall(r'<[^>]*>|\{\w+\}',s))
for x in rows:
    p=x['prompt']; s=p.splitlines()[-1]; o=x['completion']
    if s.startswith('{"'):
        a,b=json.loads(s),json.loads(o)
        assert a.keys()==b.keys() and a['id']==b['id']
    assert tokens(s)==tokens(o) and not re.search(r'[\u0400-\u06ff]',o)
    assert not re.search(r'\w{2,}ou can change',s) and s and o
    if 'Hindi' in p:assert not re.search('[a-zA-Z]',re.sub(r'<[^>]*>|\{\w+\}','',json.loads(o)['message'] if s.startswith('{"') else o))
assert sum('Hindi' in x['prompt'] for x in rows)==2368
paths=[D/'LocaleZero-v3-candidate.jsonl',D/'v3-holdout.jsonl']
for path,data in zip(paths,[rows,hold]):dump(path,data)
manifest={p.name:dict(rows=len(read(p)),sha256=digest(p)) for p in paths}
(D/'manifest-v3.json').write_text(json.dumps(manifest,indent=2))
print(manifest)
z=zipfile.ZipFile(ROOT/'LocaleZero-results.zip')
v1,v2=[{y['id']:y for y in json.loads(z.read('local_'+m+'.json'))} for m in ('V1','V2')]
audit=[]
for x in read(D/'test.jsonl'):
    i=x['id']; a,b=v1[i],v2[i]; out=b['output'].strip()
    if x['lang']=='Hindi':
        if '{app}' in out: finding='favorite replaced by priority'
        elif 'साइडबार' in out:finding='reference'
        elif re.search('[\u0400-\u06ff]',out):finding='mixed script in sidebar'
        else:finding='wrong or garbled location'
    elif 'panel lateral' in out:finding='plausible synonym, check recipient'
    elif 'menú lateral' in out:finding='sidebar narrowed to menu, check recipient'
    else:
        assert b['reference_exact']
        finding='reference'
    audit.append([i,x['source'],x['completion'],a['output'].strip(),out,a['passes'],b['passes'],finding])
print(Counter(x[-1] for x in audit))
with (ROOT/'reports'/'v2-fidelity.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['id','source','reference','V1','V2','V1_structure_and_term','V2_structure_and_term','V2_review'])
    writer.writerows(audit)

