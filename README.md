# LocaleZero-2B — glossary-aware UI localization with a 2B open model

**Dellano Samuel Fernandez** (solo) · Adaptive Intelligence Challenge, HackCulture · submitted **17 December 2026** (deadline 17 Dec 2026, 23:59 IST)

> **Status:** released on Hugging Face and Kaggle, with source and documentation on GitHub. Kaggle notebook publication and the HackCulture form remain.

**LocaleZero-2B** is a set of LoRA adapters for [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0) that teach a 2B model to localize UI strings against an unfamiliar company glossary — picking the right sense of an ambiguous term from product context while preserving HTML tags, inline code, placeholders, variables, ICU syntax, JSON/XML keys and style instructions. Hindi and Spanish are the primary targets.

**Public releases:** [Hugging Face model](https://huggingface.co/dme5245/localezero-2b) · [Hugging Face dataset](https://huggingface.co/datasets/dme5245/localezero-dataset) · [Kaggle model](https://www.kaggle.com/models/machinet5/localezero-2b) · [GitHub repository](https://github.com/dellano54/localezero)

## Official IFMTBench results (local Qwen3.5-35B-A3B judge)

Evaluator: Tencent `run_eval.py`, unmodified. Splits: `single` 4,506 rows, `multi` 2,838 rows, `pilot` 84 rows. Judge: local **Qwen3.5-35B-A3B** (bf16, offline, greedy, 256 new tokens) through `scripts/judge_server.py`; greedy policy decoding with `enable_thinking=False`.

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| base `Qwen/Qwen3.5-2B` | 78.57 | 57.03 | 27.80 |
| V3.1 | 78.10 | 61.04 | 31.87 |
| V4 | 82.62 | 60.92 | 32.15 |
| **V5 (recommended)** | **84.05** | **67.08** | **44.42** |

V5 vs base: **+5.48 / +10.05 / +16.64** points. Coverage: 21,852 / 21,853 rows scored (one V4/single item unscored). Raw scores: [`submission/official_scores_local.json`](submission/official_scores_local.json).

These are **disclosed local-judge scores**, not the published IFMTBench leaderboard judge; do not compare them to leaderboard numbers. See the limitations in the submission write-up.

## Submission documents

| File | Purpose |
|---|---|
| [`submission/SUBMISSION.md`](submission/SUBMISSION.md) | Full write-up: problem, data, training, evaluation, limitations, reproducibility, rubric mapping |
| [`submission/SUBMISSION_SHORT.md`](submission/SUBMISSION_SHORT.md) | 330-word HackCulture submission copy |
| [`submission/MODEL_CARD.md`](submission/MODEL_CARD.md) | Hugging Face model card (V5 recommended; V3.1/V4 ablations) |
| [`submission/DATASET_CARD.md`](submission/DATASET_CARD.md) | Hugging Face dataset card (V1–V5 data, provenance, filters, hashes) |
| [`submission/RELEASE_CHECKLIST.md`](submission/RELEASE_CHECKLIST.md) | Exact publish/upload steps + submission checklist |
| [`submission/official_scores_local.json`](submission/official_scores_local.json) | Raw official-evaluator score rows |

Upload-ready staging lives in `release/model/localezero-2b` (V5 at root, `v3.1/`, `v4/`, model card, scores) and `release/dataset/localezero` (training sets, held-out suites, lexicons, manifests, provenance, dataset card). Rebuild with `python scripts/stage_release.py`.

## Repo map

| Path | Contents |
|---|---|
| `build.py`, `build_v2.py`, `build_v3.py`, `build_v4.py`, `scripts/build_v5.py` | V1–V5 dataset builders and validation |
| `data/` | Frozen datasets (`LocaleZero-v5-ifmt.jsonl` 8,144 rows is final), held-out suites, lexicons, manifests, `v5-report.json` |
| `scripts/run_bench_gpu.py` | Offline GPU generation for base / V3.1 / V4 / V5 across local, fresh, external, pilot and full splits |
| `scripts/judge_server.py`, `scripts/judge_and_score.py` | Local OpenAI-compatible judge server + one-shot background start, health wait, md5 check, official scoring, `official_scores_local.json` |
| `scripts/score_official.py`, `scripts/upload_adaption.py`, `scripts/fetch_adaption.py` | Official-evaluator API wrapper and Adaption dataset helpers |
| `scripts/build_kaggle_bundle.py`, `build_kaggle_notebook.py`, `LocaleZero-Kaggle.ipynb` | Kaggle input/notebook packaging. Generation and scoring ran on a 1× NVIDIA RTX PRO 6000 Blackwell GPU machine. The checked-in notebook still has the earlier online API-judge Part 3; the local-judge flow actually used is `scripts/judge_server.py` + `scripts/judge_and_score.py` |
| `LocaleZero-V5.zip`, `LocaleZero-V4.zip`, `LocaleZero-V3.1.zip`, `LocaleZero-V2.zip`, `LocaleZero-V3.zip` | LoRA adapter archives (PEFT) |
| `reports/`, `docs/` | Per-version run records, score CSVs, design/audit notes, older README checkpoint (`docs/checkpoint-2026-12-12.md`) |
| `submission/`, `release/` | Write-up, cards, score file, and upload-ready staging |

## Quick use

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-2B"
adapter = "dme5245/localezero-2b"          # V5 at repo root; V3.1 at v3.1/; V4 at v4/
tok = AutoTokenizer.from_pretrained(base_id, padding_side="left")
model = AutoModelForImageTextToText.from_pretrained(base_id, dtype="bfloat16", device_map="auto").eval()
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

## Reproduce scoring (1× RTX PRO 6000 Blackwell GPU machine)

```bash
# after Part 1 cache + Part 2 generation exist under /kaggle/working/localezero
python /kaggle/working/localezero/scripts/judge_server.py \
  --model /kaggle/input/models/qwen-lm/qwen-3-5/transformers/qwen3.5-35b-a3b/1 \
  --port 8877 --batch-size 16 --max-new-tokens 256   # (judge_and_score.py starts this for you)
python /kaggle/working/localezero/scripts/judge_and_score.py
```

`judge_and_score.py` writes `inputs_hashed_{single,multi}.jsonl` (md5 = sha256(input)), starts the judge in the background (log: `runs/kaggle/judge_server.log`), waits up to 30 min for `/health`, asserts md5 coverage, scores every label/split with unmodified `run_eval.py` into `runs/kaggle/scored_local/<label>/<split>/`, and saves `runs/kaggle/official_scores_local.json`.

## Caveats

- Local **Qwen3.5-35B-A3B** judge (same model family as the policy), greedy, 256 new tokens — internal scores, not leaderboard-comparable.
- Training data is synthetic (author templates + Adaption Invent outputs), not native-speaker certified.
- One V4/single item (of 4,506) was unscored; all other rows scored.
- Earlier 84-pilot under a Qwen3.5-4B judge (V3.1 81.67% → V4 87.62%) is a different run/judge — kept separate in `submission/SUBMISSION.md` §7.5.
- `LocaleZero-Kaggle.ipynb` in git still references the Adaption API judge in Part 3; the executed local-judge flow is the judge scripts above.

## Links

[Adaptive Intelligence Challenge](https://hackculture.io/hackathons/adaptive-intelligence-challenge) · [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [IFMTBench](https://huggingface.co/datasets/tencent/IFMTBench) · [WMT 2026 hard-example study](https://aclanthology.org/2026.wmt-main.116/)
