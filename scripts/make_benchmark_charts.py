import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = pathlib.Path('.')
out_dir = root / 'docs' / 'assets'
out_dir.mkdir(parents=True, exist_ok=True)

scores = json.loads((root/'submission/official_scores_local.json').read_text(encoding='utf-8'))['rows']
models = ['base','V3.1','V4','V5']
model_labels = {'base':'Base\nQwen3.5-2B','V3.1':'V3.1','V4':'V4','V5':'V5\n(recommended)'}
colors = {'base':'#b7bcbf','V3.1':'#7fa6c4','V4':'#3f8fb0','V5':'#147a6d'}

def style(ax, title, subtitle):
    ax.set_facecolor('#fbfaf7')
    ax.figure.set_facecolor('#fbfaf7')
    ax.grid(axis='y', color='#e6e3dc', linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ['top','right']:
        ax.spines[s].set_visible(False)
    for s in ['left','bottom']:
        ax.spines[s].set_color('#d8d5ce')
    ax.set_title(title, fontsize=13, fontweight='bold', loc='left', pad=14, color='#1f2a2e')
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.3, color='#667077', va='bottom')

# 1) Overall
splits = ['pilot','single','multi']
split_labels = ['Pilot (84)','Single-constraint (4,506)','Multi-constraint (2,838)']
data = {m:{} for m in models}
for r in scores:
    data[r['model']][r['split']] = r['overall_avg']*100

fig, ax = plt.subplots(figsize=(10.5, 5.4))
x = np.arange(len(splits))
w = 0.17
for i,m in enumerate(models):
    vals = [data[m][s] for s in splits]
    bars = ax.bar(x + (i-1.5)*w, vals, width=w, label=model_labels[m].replace('\n',' '), color=colors[m], zorder=3, edgecolor='white', linewidth=0.7)
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color='#344')
ax.set_xticks(x); ax.set_xticklabels(split_labels, fontsize=10, color='#2f3a3d')
ax.set_ylabel('Overall score (×100)', fontsize=10, color='#2f3a3d')
ax.set_ylim(0, 96)
style(ax, 'Overall IFMTBench scores', 'Local Qwen3.5-35B-A3B judge · greedy · enable_thinking=False · 256 new tokens · official run_eval.py (not leaderboard-comparable)')
ax.legend(frameon=False, fontsize=9, ncol=4, loc='upper left', bbox_to_anchor=(0,0.99))
fig.tight_layout()
fig.savefig(out_dir/'benchmark-overall.png', dpi=220, bbox_inches='tight')
plt.close()

# 2) Single-constraint per class
name_map = {
    "['机器翻译-代码标签保留翻译']": 'Code tags\npreserved',
    "['机器翻译-术语表约束翻译']": 'Glossary\nconstraint',
    "['机器翻译-带上下文背景翻译']": 'Context-aware\ntranslation',
    "['机器翻译-结构化数据翻译']": 'Structured data\ntranslation',
    "['机器翻译-风格指令遵循']": 'Style instruction\nfollowing',
    "['机器翻译-内联代码保留翻译']": 'Inline code\npreserved',
    "['机器翻译-布局保留翻译']": 'Layout\npreserved',
}
# order by V5 gain / importance
order = [
    "['机器翻译-术语表约束翻译']",
    "['机器翻译-带上下文背景翻译']",
    "['机器翻译-风格指令遵循']",
    "['机器翻译-结构化数据翻译']",
    "['机器翻译-布局保留翻译']",
    "['机器翻译-内联代码保留翻译']",
    "['机器翻译-代码标签保留翻译']",
]

def load_split(split):
    res = {}
    for m in models:
        p = root/f'runs/kaggle/runs/kaggle/scored_local/{m}/{split}/eval_summary.json'
        if p.exists():
            res[m]=json.loads(p.read_text(encoding='utf-8'))
    return res

single = load_split('single')
fig, ax = plt.subplots(figsize=(12.5, 5.6))
x = np.arange(len(order))
w = 0.17
for i,m in enumerate(models):
    vals = [single[m]['single_constraint'][k]['avg_score']*100 for k in order]
    bars = ax.bar(x + (i-1.5)*w, vals, width=w, label=model_labels[m].replace('\n',' '), color=colors[m], zorder=3, edgecolor='white', linewidth=0.7)
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.7, f'{v:.0f}', ha='center', va='bottom', fontsize=7.2, color='#445')
ax.set_xticks(x); ax.set_xticklabels([name_map[k] for k in order], fontsize=9, color='#2f3a3d')
ax.set_ylabel('Average score (×100)', fontsize=10, color='#2f3a3d')
ax.set_ylim(0, 112)
style(ax, 'Single-constraint breakdown (4,506 items)', 'Per-category average under the local Qwen3.5-35B-A3B judge · V5 improves glossary/context categories most')
ax.legend(frameon=False, fontsize=9, ncol=4, loc='upper left', bbox_to_anchor=(0,0.99))
fig.tight_layout()
fig.savefig(out_dir/'benchmark-single-breakdown.png', dpi=220, bbox_inches='tight')
plt.close()

# 3) Multi-constraint
multi = load_split('multi')
m_order = [
    "['机器翻译-带上下文背景翻译', '机器翻译-术语表约束翻译']",
    "['机器翻译-风格指令遵循', '机器翻译-术语表约束翻译']",
    "['机器翻译-带上下文背景翻译', '机器翻译-风格指令遵循', '机器翻译-术语表约束翻译']",
    "['机器翻译-结构化数据翻译', '机器翻译-术语表约束翻译']",
    "['机器翻译-结构化数据翻译', '机器翻译-术语表约束翻译', '机器翻译-风格指令遵循']",
]
m_labels = [
    'Context +\nGlossary',
    'Style +\nGlossary',
    'Context + Style +\nGlossary',
    'Structured data +\nGlossary',
    'Structured + Style +\nGlossary',
]
fig, ax = plt.subplots(figsize=(11.5, 5.4))
x = np.arange(len(m_order))
w = 0.17
for i,m in enumerate(models):
    vals = [multi[m]['multi_constraint'][k]['avg_score']*100 for k in m_order]
    bars = ax.bar(x + (i-1.5)*w, vals, width=w, label=model_labels[m].replace('\n',' '), color=colors[m], zorder=3, edgecolor='white', linewidth=0.7)
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.7, f'{v:.1f}', ha='center', va='bottom', fontsize=7.2, color='#445')
ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=9, color='#2f3a3d')
ax.set_ylabel('Average score (×100)', fontsize=10, color='#2f3a3d')
ax.set_ylim(0, 72)
style(ax, 'Multi-constraint breakdown (2,838 items)', 'Composed constraints scored by official run_eval.py (gate × avg_continuous) · local judge')
ax.legend(frameon=False, fontsize=9, ncol=4, loc='upper left', bbox_to_anchor=(0,0.99))
fig.tight_layout()
fig.savefig(out_dir/'benchmark-multi-breakdown.png', dpi=220, bbox_inches='tight')
plt.close()

# 4) delta chart
fig, ax = plt.subplots(figsize=(8.5,4.8))
cats = ['Pilot', 'Single', 'Multi']
base_vals = [data['base'][s] for s in splits]
v5_vals = [data['V5'][s] for s in splits]
deltas = [v-b for v,b in zip(v5_vals, base_vals)]
x=np.arange(len(cats))
bars=ax.bar(x, deltas, color='#147a6d', width=0.5, zorder=3)
ax.bar(x, base_vals, color='#d9dddf', width=0.5, zorder=2)
for i,(b,d,v5) in enumerate(zip(base_vals,deltas,v5_vals)):
    ax.text(i, b+d+0.8, f'+{d:.2f}', ha='center', fontsize=10, fontweight='bold', color='#147a6d')
    ax.text(i, b/2, f'base {b:.1f}', ha='center', fontsize=8.5, color='#555', va='center')
    ax.text(i, b + d/2, f'V5 {v5:.1f}', ha='center', fontsize=8.5, color='white', va='center', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=10)
ax.set_ylim(0, 95)
ax.set_ylabel('Overall score (×100)', fontsize=10)
style(ax, 'V5 improvement over base', 'Same benchmark, same local judge, same decoding policy')
fig.tight_layout()
fig.savefig(out_dir/'benchmark-delta.png', dpi=220, bbox_inches='tight')
plt.close()

print('ok')
