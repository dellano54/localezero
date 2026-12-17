# LocaleZero

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Base model](https://img.shields.io/badge/base-Qwen3.5--2B-111827)
![Adapter](https://img.shields.io/badge/adapter-LoRA-0f766e)
![License](https://img.shields.io/badge/license-Apache--2.0-1f6feb)
![Task](https://img.shields.io/badge/task-glossary--aware%20UI%20localization-6d5bd0)

LocaleZero is a small LoRA adaptation of [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) for **glossary-aware UI localization**. It translates UI strings while respecting product terminology, context, placeholders, markup, and formatting constraints.

This repository contains the full reproducibility package: training data lineage, Adaption Labs training records, benchmark generation scripts, the local judge harness, official score outputs, and release-ready model/dataset cards.

## Releases

| Platform | Link | What it contains |
|---|---|---|
| Hugging Face model | [dme5245/localezero-2b](https://huggingface.co/dme5245/localezero-2b) | Recommended V5 adapter (root) + V3.1/V4 ablations, model card, scores |
| Hugging Face dataset | [dme5245/localezero-dataset](https://huggingface.co/datasets/dme5245/localezero-dataset) | V1-V5 training data, held-out suites, lexicons, manifests, provenance |
| Kaggle model | [machinet5/localezero-2b](https://www.kaggle.com/models/machinet5/localezero-2b) | V5 / V4 / V3.1 PyTorch PEFT adapter variations |
| Kaggle dataset | [machinet5/localezero-kaggle-input](https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input) | Packaged benchmark input bundle |
| GitHub | [dellano54/localezero](https://github.com/dellano54/localezero) | Source, data, harness, reports, release staging |

## Results

Official IFMTBench evaluation was run with Tencent's unmodified `run_eval.py`. Generation and local-judge scoring ran on a **1x NVIDIA RTX PRO 6000 Blackwell GPU machine**. The judge was a local **Qwen3.5-35B-A3B** OpenAI-compatible endpoint (greedy, `enable_thinking=False`, 256 max new tokens).

> Scores are from a disclosed local judge for internal comparison. They are **not** directly comparable to published IFMTBench leaderboard numbers.

### Overall

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| Base Qwen3.5-2B | 78.57 | 57.03 | 27.80 |
| LocaleZero V3.1 | 78.10 | 61.04 | 31.87 |
| LocaleZero V4 | 82.62 | 60.92* | 32.15 |
| **LocaleZero V5 (recommended)** | **84.05** | **67.08** | **44.42** |

\*V4 single scored 4,505/4,506 rows (one unscored). V5 scored every evaluated row.

**V5 gain over base:** +5.48 (pilot), +10.05 (single), +16.62 (multi) points.

<p align="center">
  <img src="docs/assets/benchmark-overall.png" alt="Overall IFMTBench scores" width="920" />
</p>

### Single-constraint breakdown

The largest gains are in glossary-constrained and context-aware translation, while format-preservation categories remain strong.

<p align="center">
  <img src="docs/assets/benchmark-single-breakdown.png" alt="Single-constraint IFMTBench breakdown" width="980" />
</p>

### Multi-constraint breakdown

V5 improves most where glossary constraints are combined with context, style, and structured-data requirements.

<p align="center">
  <img src="docs/assets/benchmark-multi-breakdown.png" alt="Multi-constraint IFMTBench breakdown" width="960" />
</p>

### Improvement over base

<p align="center">
  <img src="docs/assets/benchmark-delta.png" alt="V5 improvement over base" width="760" />
</p>

Raw score artifact: [`submission/official_scores_local.json`](submission/official_scores_local.json).

## Task

Input is a UI localization instruction containing source text plus constraints (glossary, context, format/style rules). Output is the localized string.

```text
Translate the following UI string from English to Hindi.
Context: A saved-items button in a sidebar.
Glossary: translate 'Favorites' as 'पसंद'.
Source: Favorites
```

Expected behavior: pick the glossary sense that matches context, keep UI brevity, and preserve placeholders/tags/structure.

## Training (Adaption Labs)

All model training runs were executed on **Adaption Labs AutoScientist** using the same LoRA recipe over `Qwen/Qwen3.5-2B`. The V5 dataset also includes rows generated through **Adaption Labs Invent** and filtered locally before training.

### Common training recipe

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3.5-2B` |
| Method | LoRA |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj` |
| Learning rate / scheduler | `1e-4`, cosine |
| Batch / warmup / weight decay | 8 / 0.05 / 0.01 |
| Train on inputs | false |
| Loss / epochs | SFT / 3 |

### Per-run record

| Version | Dataset | Rows | Adaption run | Result | Notes |
|---|---|---:|---|---|---|
| V1 (control) | `train.jsonl` | 1,280 | `3a1044aa-d933-43e2-908a-c013d5b7dc46` | completed | Initial glossary-aware Hindi/Spanish baseline. |
| V2 | `LocaleZero-v2.jsonl` | 4,736 | `180b0e60-e6a6-4e0a-91a3-d4989b3fe5ac` | completed | Expanded coverage / harder constraints. |
| V3 (failed) | `LocaleZero-v3-candidate.jsonl` | 4,736 | `b143775b-fa7c-4960-ad9f-b14323d59d22` | failed | Under-trained; replaced by V3.1 rerun. |
| V3.1 | `LocaleZero-v3-candidate.jsonl` | 4,736 | `c4ba60ad-9c1f-4baf-bd10-6e3a1b4a4b94` | succeeded | Verified recipe retrain. Eval loss 0.00932, win rate 0.9515 (Adaption run metrics). |
| V4 | `LocaleZero-v4-ifmt.jsonl` | 5,888 | `ebfa6a9c-6935-4fe7-9909-bed150c88df1` | succeeded | Added 1,152 format/contrast rows. Win rate 0.9365. |
| V5 (attempt 1) | `LocaleZero-v5-ifmt.jsonl` | 8,144 | `3bb33086-a637-4962-a20f-7625830879b4` | failed | Pre-start failure. |
| V5 (final) | `LocaleZero-v5-ifmt.jsonl` | 8,144 | `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b` | succeeded | Final recommended model. Eval loss 0.1763, win rate 0.8333, 63 steps, 3 epochs. |

### V5 data generation (Adaption Invent)

V5 adds 2,256 accepted rows (from 2,300 requested, 49 rejected by local validation) on top of V4 (5,888 rows), for a total of 8,144 rows.

| Invent job | Purpose | Output rows used |
|---|---|---:|
| `64193034-90a7-4eca-a3c4-cb40d0a7d5fb` | Format-preserving localization | 800 |
| `b4e3dfa5-856c-485b-965a-9e484fc75bbf` | Glossary/style constraints | 800 |
| `8dee31da-0f0c-4387-8ec6-2c031373059d` | Broader IFMT-style coverage | 656 |

V5 processed dataset: `e9a5d249-922e-4097-8cea-4a9241328de6`.

Training/provenance records are included in [`reports/`](reports/), [`docs/`](docs/), and [`release/dataset/localezero/provenance/`](release/dataset/localezero/provenance/).

## Evaluation harness

The evaluation stack is intentionally simple and reproducible:

1. **Generation** (`scripts/run_bench_gpu.py`): loads base Qwen3.5-2B once, applies each LoRA adapter, generates deterministic outputs (`do_sample=False`, `enable_thinking=False`) for local/fresh/external/pilot/single/multi splits.
2. **Judge server** (`scripts/judge_server.py`): serves local Qwen3.5-35B-A3B behind an OpenAI-compatible `/v1/chat/completions` endpoint for the official evaluator.
3. **Scoring** (`scripts/judge_and_score.py`): hashes inputs (`md5 = sha256(input)` as used by this run), checks coverage, runs Tencent's unmodified `run_eval.py`, and writes summaries/details plus `official_scores_local.json`.

Hardware used for reported generation/scoring: **1x NVIDIA RTX PRO 6000 Blackwell GPU machine**.

## Quickstart (inference)

```bash
pip install -r requirements.txt
```

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-2B"
adapter = "dme5245/localezero-2b"  # V5 at repo root; V3.1 at v3.1/; V4 at v4/

tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

messages = [{"role": "user", "content": (
    "Translate the following UI string from English to Hindi.\n"
    "Context: A saved-items button in a sidebar.\n"
    "Glossary: translate 'Favorites' as 'पसंद'.\n"
    "Source: Favorites"
)}]

text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, do_sample=False, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Reproduce

### 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data

The final training set is included:

- `data/LocaleZero-v5-ifmt.jsonl` (8,144 rows)
- held-out: `data/test.jsonl`, `data/dev.jsonl`, `data/v3-holdout.jsonl`
- lexicons: `data/lexicon.tsv`, `data/lexicon-v2.tsv`
- manifests/provenance: `data/manifest*.json`, `data/v5-report.json`, `reports/`

Rebuild V5 from local inputs:

```bash
python scripts/build_v5.py
```

### 3. Generate benchmark outputs

```bash
python scripts/run_bench_gpu.py \
  --base-model Qwen/Qwen3.5-2B \
  --adapters V5=LocaleZero-V5.zip V4=LocaleZero-V4.zip V3.1=LocaleZero-V3.1.zip \
  --out runs/kaggle/generation
```

### 4. Run local judge + official scoring

```bash
python scripts/judge_server.py --model /path/to/Qwen3.5-35B-A3B --port 8877 --batch-size 16 --max-new-tokens 256
python scripts/judge_and_score.py
```

`judge_and_score.py` writes hashed inputs, validates response coverage, runs `run_eval.py`, and saves:
- `runs/kaggle/scored_local/<label>/<split>/eval_summary.json`
- `runs/kaggle/scored_local/<label>/<split>/eval_details.jsonl`
- `runs/kaggle/official_scores_local.json`

### 5. Regenerate charts

```bash
python scripts/make_benchmark_charts.py
```

## Repository layout

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── data/                       # Training/held-out data, lexicons, manifests, V5 report
├── docs/                       # Plans/audit/notes + generated benchmark charts
│   └── assets/
├── scripts/                    # Build, generation, judge, scoring, packaging, chart scripts
├── reports/                    # Run summaries and evaluation records
├── release/                    # HF/Kaggle-ready model + dataset staging
├── submission/                 # Submission write-up, model/data cards, checklist, scores
├── build.py ... build_v4.py    # V1-V4 dataset builders
└── *.ipynb                     # Experiment/notebook records
```

## Evaluation notes

- **Judge:** local Qwen3.5-35B-A3B, greedy, no thinking, 256 max new tokens.
- **Metric:** official IFMTBench `run_eval.py` aggregate/constraint scores.
- **Coverage:** 21,852 / 21,853 rows scored overall; one V4 single row unscored.
- **Hardware:** 1x NVIDIA RTX PRO 6000 Blackwell GPU machine for generation and local-judge scoring.
- **Caveat:** local-judge scores are for controlled comparison in this project and should not be compared to public leaderboard numbers.

## Limitations

- Training data is synthetic/adapted and may miss real-world localization edge cases.
- The local judge shares model family with the evaluated base; use it as an internal consistency signal, not a final human evaluation.
- Coverage is strongest for the included Hindi/Spanish UI terminology and V5 constraint patterns.
- The model targets UI localization constraints, not general literary translation quality.

## License

- Code/data packaging in this repository: Apache-2.0 (`LICENSE`).
- Base model: Qwen3.5-2B (upstream license applies).
- Third-party benchmark/evaluator: IFMTBench / Tencent (upstream terms apply).

## Citation

```bibtex
@misc{localezero2026,
  title        = {LocaleZero: Glossary-Aware UI Localization LoRA for Qwen3.5-2B},
  author       = {Fernandez, Dellano Samuel},
  year         = {2026},
  howpublished = {Hugging Face, Kaggle, and GitHub release},
  url          = {https://github.com/dellano54/localezero}
}
```
