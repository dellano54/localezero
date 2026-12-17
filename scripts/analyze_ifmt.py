import json, collections, sys
root = r'C:\Users\Dellano\Documents\Codex\2026-12-12\https-hackculture-io-hackathons-adaptive-intelligence\work\lz\ifmt-official\IFMTBench\data'
for fn in ['test_single_constraint.jsonl', 'test_multi_constraint.jsonl']:
    rows = [json.loads(l) for l in open(root + '\\' + fn, encoding='utf-8') if l.strip()]
    print('===', fn, len(rows))
    print('classes:')
    for k, v in collections.Counter(tuple(r.get('class', [])) for r in rows).most_common():
        print(' ', v, ' | '.join(k))
    print('origin langs:', collections.Counter(r.get('origin_language') for r in rows).most_common(15))
    print('target langs:', collections.Counter(r.get('target_language') for r in rows).most_common(25))
    print('instr langs:', collections.Counter(r.get('instruction_lang') for r in rows).most_common(10))
