from build import read, dump, digest, ROOT
import json, random, re
D = ROOT/'data'
rng = random.Random(47)
rows = read(D/'LocaleZero-v3-candidate.jsonl')
frames = [
("Back up @ once for {user}.", "Haz una copia de seguridad de @ una sola vez para {user}.", "{user} के लिए @ का एक बार बैकअप लें।"),
("Back up @ every week for {user}.", "Haz una copia de seguridad de @ cada semana para {user}.", "{user} के लिए हर हफ़्ते @ का बैकअप लें।"),
("Export @ from {workspace} without metadata.", "Exporta @ de {workspace} sin los metadatos.", "{workspace} से @ को मेटाडेटा के बिना निर्यात करें।"),
("Export @ from {workspace} with metadata.", "Exporta @ de {workspace} con los metadatos.", "{workspace} से @ को मेटाडेटा सहित निर्यात करें।"),
("Keep @ locked until {time}.", "Mantén @ bajo bloqueo hasta {time}.", "@ को {time} तक लॉक रखें।"),
("Unlock @ after {time}.", "Desbloquea @ después de {time}.", "@ को {time} के बाद अनलॉक करें।"),
("Alert {owner} only if @ is missing.", "Avisa a {owner} solo si falta @.", "@ मौजूद न होने पर ही {owner} को सूचित करें।"),
("Alert {owner} only if @ is available.", "Avisa a {owner} solo si @ está disponible.", "@ उपलब्ध होने पर ही {owner} को सूचित करें।"),
]
styles = [
("You can now view @.", "Ya puedes ver @.", "अब आप @ देख सकते हैं।"),
("You may now view @.", "Ya puede consultar @.", "अब आप @ का अवलोकन कर सकते हैं।")
]
lex = [x.split('|')[1:] for x in (ROOT/'data'/'lexicon.tsv').read_text(encoding='utf-8-sig').splitlines() if x.startswith('train|')]
lex += [x.split('|') for x in (ROOT/'data'/'lexicon-v2.tsv').read_text(encoding='utf-8-sig').splitlines()]
for i,(word,c,h,e,d,j,f) in enumerate(lex):
 for lang,idx,terms in [('Spanish',1,[(c,e),(d,f)]),('Hindi',2,[(c,h),(d,j)])]:
  for k,frame in enumerate(rng.sample(frames,4)):
   for sense,(ctx,term) in enumerate(terms):
    pack = (i+k)%4
    formal = (i+k+sense)%2
    source, target = frame[0], frame[idx]
    intro, translated_intro = styles[formal][0], styles[formal][idx]
    if formal and lang=='Spanish':
     for informal,polite in [('Haz ','Haga '),('Exporta ','Exporte '),('Mantén ','Mantenga '),('Desbloquea ','Desbloquee '),('Avisa ','Avise ')]:
      target=target.replace(informal,polite)
    if pack in (1,3):
     wrap=lambda s:f'<em>{s}</em>'
    else:
     wrap=lambda s:s
    source=source.replace('@',wrap(word))
    target=target.replace('@',wrap(term))
    intro=intro.replace('@',word)
    translated_intro=translated_intro.replace('@',term)
    code='UI_'+str(i)
    if pack==0:
     encode=lambda a,b:json.dumps({'code':code,'title':a,'body':b},ensure_ascii=False)
     spec='Return valid JSON. Translate title and body only. Preserve all keys and the code value.'
    elif pack==1:
     encode=lambda a,b:a+'\n---\n'+b
     spec='Preserve the three-line layout and the separator. Preserve the markup.'
    elif pack==2:
     encode=lambda a,b:f'{a}\n{b}\n[status] {code}'
     spec='Keep the three lines and preserve the final status line byte for byte.'
    else:
     encode=lambda a,b:f'<p>{a}</p>\n<p>{b}</p>'
     spec='Preserve tags, nesting, and the paragraph break.'
    src,out=encode(intro,source),encode(translated_intro,target)
    assert sorted(re.findall(r'<[^>]+>|\{\w+\}',src))==sorted(re.findall(r'<[^>]+>|\{\w+\}',out))
    assert src.count('\n')==out.count('\n') and term in out
    if pack==0:assert json.loads(src)['code']==json.loads(out)['code']
    ordered=terms[::-1] if (i+k+sense)%2 else terms
    gloss='; '.join(f'{context} = {label}' for context,label in ordered)
    tone='formal' if formal else 'conversational'
    prompt=f'Translate into {lang} for a {ctx} interface. Use a {tone} register. Glossary for {word}: {gloss}. Use the context-appropriate term exactly. {spec} Keep variables unchanged. Return only the translation.\nSource:\n{src}'
    rows.append(dict(prompt=prompt,completion=out))
rng.shuffle(rows)
assert len(rows)==len({x['prompt'] for x in rows})==5888
for path in (D/'test.jsonl',D/'dev.jsonl',D/'v3-holdout.jsonl',ROOT/'../../work/lz/test_multi_constraint.jsonl'):
 assert not {x['prompt'] for x in rows}&{y.get('prompt',y.get('input')) for y in read(path)}
out=D/'LocaleZero-v4-ifmt.jsonl'
dump(out,rows)
print(len(rows),digest(out))
