# LocaleZero-2B Submission (Adaptive Intelligence Challenge 2026)

**Project:** LocaleZero-2B — glossary-aware UI localization LoRA for Qwen3.5-2B  
**Author:** Dellano Samuel Fernandez (solo)  
**Date:** 17 Dec 2026

## Public release links

| Artifact | Link |
|---|---|
| Hugging Face model | https://huggingface.co/dme5245/localezero-2b |
| Hugging Face dataset | https://huggingface.co/datasets/dme5245/localezero-dataset |
| Kaggle model | https://www.kaggle.com/models/machinet5/localezero-2b |
| Kaggle dataset (benchmark input) | https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input |
| GitHub | https://github.com/dellano54/localezero |

## Summary

LocaleZero-2B is a small LoRA adaptation of `Qwen/Qwen3.5-2B` for glossary-aware UI localization. The model is trained to preserve product terminology, context, placeholders, markup, and formatting constraints. Training and data generation used Adaption Labs (AutoScientist for runs; Invent for V5 data expansion), with local validation and official IFMTBench scoring.

## Benchmark results (local judge, disclosed)

Official evaluator: Tencent `run_eval.py` (unmodified).  
Generation + local-judge scoring hardware: **1x NVIDIA RTX PRO 6000 Blackwell GPU machine**.  
Judge: local `Qwen3.5-35B-A3B` (OpenAI-compatible endpoint), greedy, `enable_thinking=False`, 256 max new tokens.

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| Base Qwen3.5-2B | 78.57 | 57.03 | 27.80 |
| V3.1 | 78.10 | 61.04 | 31.87 |
| V4 | 82.62 | 60.92* | 32.15 |
| **V5 (recommended)** | **84.05** | **67.08** | **44.42** |

\*V4 single scored 4,505/4,506 rows. V5 scored every evaluated row.

**V5 gain over base:** +5.48 / +10.05 / +16.62 points.  
Raw scores: `submission/official_scores_local.json`.

> Internal comparison only. Not directly comparable to published IFMTBench leaderboard numbers.

## Training (Adaption Labs)

Common recipe (all runs): Qwen/Qwen3.5-2B + LoRA (r=16, alpha=32, dropout=0.05), LR 1e-4 cosine, batch 8, warmup 0.05, weight decay 0.01, SFT 3 epochs, train_on_inputs=false.

| Version | Rows | Adaption AutoScientist run | Result | Notes |
|---|---:|---|---|---|
| V1 | 1,280 | `3a1044aa-d933-43e2-908a-c013d5b7dc46` | completed | Baseline. |
| V2 | 4,736 | `180b0e60-e6a6-4e0a-91a3-d4989b3fe5ac` | completed | Expanded coverage. |
| V3 | 4,736 | `b143775b-fa7c-4960-ad9f-b14323d59d22` | failed | Under-trained; replaced by V3.1. |
| V3.1 | 4,736 | `c4ba60ad-9c1f-4baf-bd10-6e3a1b4a4b94` | succeeded | Verified retrain (eval loss 0.00932, win rate 0.9515). |
| V4 | 5,888 | `ebfa6a9c-6935-4fe7-9909-bed150c88df1` | succeeded | +1,152 format/contrast rows (win rate 0.9365). |
| V5 attempt 1 | 8,144 | `3bb33086-a637-4962-a20f-7625830879b4` | failed | Pre-start failure. |
| V5 final | 8,144 | `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b` | succeeded | Final model (eval loss 0.1763, win rate 0.8333). |

V5 data generation (Adaption Invent): `64193034...` (800), `b4e3dfa5...` (800), `8dee31da...` (656) = 2,256 accepted rows (2,300 requested, 49 rejected). V5 processed dataset: `e9a5d249-922e-4097-8cea-4a9241328de6`.

## Reproducibility

- Data/build: `build.py`-`build_v4.py`, `scripts/build_v5.py`, `data/`, `reports/`
- Generation: `scripts/run_bench_gpu.py`
- Judge: `scripts/judge_server.py`
- Official scoring: `scripts/judge_and_score.py` (uses Tencent `run_eval.py`)
- Charts: `scripts/make_benchmark_charts.py`
- Release staging: `scripts/stage_release.py`, `release/`

## Known limitations

- Local judge is same model family as base (internal comparison signal).
- Training data is synthetic/adapted; not native-speaker-certified.
- V4 single has one unscored row; all V5 rows scored.

## Submission checklist (rule alignment)

- [x] Original work with reproducible scripts/data
- [x] Open-weight adapter release (HF + Kaggle model)
- [x] Dataset release (HF + Kaggle dataset)
- [x] Model card / dataset card / docs / score files
- [x] Benchmark evidence and reproducibility instructions
- [x] Public GitHub repository
