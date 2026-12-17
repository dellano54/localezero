# LocaleZero V5 — data, training and benchmark plan (16 Dec 2026)

Deadline: 17 Dec 2026, 23:59 IST. Frozen fallbacks: V3.1 and V4 adapters (never overwrite).

## 1. V5 data (Adaption Invent + V4)

Status 16 Dec 22:55 IST: all three Invent datasets succeeded and were downloaded to
`data/adaption/` (16 Dec 22:50 IST). `scripts/build_v5.py` kept 2,256 of 2,300 new rows
(49 rejected: HTML balance 10, missing placeholder 17, invalid JSON 2, wrong script 12,
refusal/text errors 2, duplicates 2, etc.) and merged them with all 5,888 V4 rows:
**8,144 rows** (`data/LocaleZero-v5-ifmt.jsonl`, sha256 `fcc70af8…06314d`).
Targets: Hindi 3,513, Spanish 3,414, other languages 1,217. Leakage screening against
held-out and official single-constraint sources found no matches.

Two invented datasets launched on Adaption (16 Dec, ~21:08 IST):

| Name | Dataset ID | Rows | Focus |
|---|---|---|---|
| LocaleZero-v5-format | `64193034-90a7-4eca-a3c4-cb40d0a7d5fb` | 400 | HTML/code tags, inline code, layout, structured data (JSON/XML/YAML) |
| LocaleZero-v5-gloss-style | `b4e3dfa5-856c-485b-965a-9e484fc75bbf` | 400 | glossary disambiguation, background/context, style instructions |

Broad dataset (launched 16 Dec 21:31 IST / 16:01 UTC after rate-limit reset):
`LocaleZero-v5-ifmt-broad`, ID `8dee31da-0f0c-4387-8ec6-2c031373059d`, 1,500 rows,
idempotency key `lz-v5-ifmt-broad-20261216`, all 7 IFMTBench constraint classes,
multi-constraint rows (~25%), English + Chinese (+some Spanish/Hindi) instructions,
with at least 200 Hindi-target and 200 Spanish-target UI rows. Estimated ~150 credits.

Assembly: `python scripts/build_v5.py`
- Normalises Adaption exports (`enhanced_prompt`/`enhanced_completion` → `prompt`/`completion`).
- Keeps V4's 5,888 rows unchanged; adds filtered Adaption rows.
- Rejects empty/meta/refusal rows, missing placeholders, dropped/unbalanced HTML tags,
  invalid JSON when valid JSON is required, wrong-script Hindi/Spanish completions.
- Deduplicates prompts and screens leakage against local held-out sets and IFMTBench
  source passages.
- Writes `data/LocaleZero-v5-ifmt.jsonl` and `data/v5-report.json`.

## 2. V5 training (AutoScientist, same verified recipe as V3.1/V4)

1. Upload `data/LocaleZero-v5-ifmt.jsonl` with `create_dataset_upload`
   (`processing_mode: "raw"`, `column_mapping: {prompt: "prompt", completion: "completion"}`);
   processed columns are then exposed as `original_prompt`/`original_completion`.
   `scripts/upload_adaption.py` does the upload + completion. Processed dataset:
   `e9a5d249-922e-4097-8cea-4a9241328de6` (8,144 rows, succeeded 22:54 IST).
2. Launch `create_autoscientist_run` (first attempt 22:55 IST failed before start due to a
   temporary training-data storage outage; relaunched 22:57 IST as experiment
   `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b`, idempotency key `lz-v5-20261216-r2`):
   - dataset_id = V5 processed dataset, model `Qwen/Qwen3.5-2B`, `training_method: "instruction"`,
   - hyperparams: lora_r 16, lora_alpha 32, lora_dropout 0.05, n_epochs 3, batch_size 8,
     learning_rate 0.0001, cosine, scheduler_num_cycles 0.5, warmup_ratio 0.05,
     weight_decay 0.01, min_lr_ratio 0.1, max_grad_norm 1, train_on_inputs false,
     lora_trainable_modules `k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj`, training_type lora.
   - AutoScientist `column_mapping: {prompt: "original_prompt", completion: "original_completion"}`;
     `max_iterations: 1`, `target_win_rate: 0.7`, augmentation rows 0, idempotency_key `lz-v5-20261216`.
3. On success download adapter, keep as `LocaleZero-V5.zip`; V5 ships only if it beats V3.1/V4.

## 3. Benchmarks (GPU: RTX PRO 6000 Blackwell 96 GB preferred)

Generation — `scripts/run_bench_gpu.py` loads Qwen3.5-2B once, switches adapters
(base / V3.1 / V4 / V5) with the verified LoRA forward hooks, and is resumable:

```bash
python scripts/run_bench_gpu.py --out runs/blackwell \
  --adapters base= V3.1=IFMTBench-adapters.zip V4=IFMTBench-adapters.zip V5=LocaleZero-V5.zip \
  --official-dir /path/to/IFMTBench/data \
  --tasks local fresh external pilot full
```

- `local` 96, `fresh` 288, `external` 112 Spanish glossary-only diagnostic, `pilot` 84
  (exact reproduction of the published 84-prompt selection, md5-verified).
- `full` = official single (4,506) + multi (2,838), outputs with `instruction_lang`.

Official scoring — Tencent `run_eval.py` unmodified through
`scripts/score_official.py`, using Adaption's OpenAI-compatible judge endpoint
(`https://api.prod.adaptionlabs.ai/api/v1`, model e.g. `qwen3.5-397b` or `gemma-4-31b-it`).
The key is read into memory from the local OpenCode config; never printed.

```bash
python scripts/score_official.py --official-repo /path/to/IFMTBench \
  --input-data /path/to/IFMTBench/data/test_single_constraint.jsonl \
  --response runs/blackwell/generation/V5/single.jsonl \
  --output-dir runs/blackwell/scored/V5/single --judge-model qwen3.5-397b
```

Honesty rules for reporting:
- Published leaderboard comparisons only for full official splits (7,344 rows), never for
  the 84-prompt pilot or 112-prompt diagnostic.
- Judge choice must be disclosed; 84-pilot with a different judge is not identical to the
  earlier local Qwen3.5-4B-judged pilot.

## 4. Kaggle online-cache → offline-GPU notebook

Files:
- `LocaleZero-Kaggle.ipynb` — built by `python build_kaggle_notebook.py`
- `LocaleZero-Kaggle-input.zip` (~81 MB) — built by `python scripts/build_kaggle_bundle.py`;
  upload as a Kaggle Dataset and add it to the notebook under **Input**.
  Contains `scripts/run_bench_gpu.py`, `scripts/score_official.py`,
  `scripts/fetch_adaption.py`, `data/test.jsonl`, `data/v3-holdout.jsonl`,
  `data/spanish.json`, `adapters/IFMTBench-adapters.zip` (V3.1 + V4), and
  `adapters/LocaleZero-V5.zip` when available.

Notebook layout:
- **Part 1 (ONLINE)**: extracts input bundle; `pip download` wheelhouse
  (transformers 5.14.1 + HF stack + judge deps, no torch) into `cache/wheels`;
  downloads `Qwen/Qwen3.5-2B` @ `15852e8c…` into `cache/models/Qwen3.5-2B`;
  downloads pinned Hy-MT2/IFMTBench commit `b3e25e3…` (evaluator + both official
  splits, 4,506 + 2,838); writes `cache_manifest.json` with hashes.
- **Part 2 (OFFLINE GPU)**: the offline GPU host uses the same Kaggle image as the
  online session (same Python/ABI, preinstalled CUDA torch), so the Part 1 wheelhouse is
  ABI-compatible and no torch wheel is needed. Sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  installs from wheelhouse with `--no-index --find-links`, runs quick suite
  (local 96 + fresh 288 + Spanish 112 + pilot 84) and then full official generation
  for base/V3.1/V4 (+V5 when present); packages `runs/kaggle` into a zip.
- **Part 3 (ONLINE scoring)**: sets `ADAPTION_API_KEY` (Kaggle Secret or prompt) and runs
  official `run_eval.py` through `scripts/score_official.py` with `qwen3.5-397b`
  (override `JUDGE_MODEL`); saves `official_scores.json` and refreshes the results zip.

Kaggle CLI note: local `kaggle` credentials/token are rejected by the API
(`Authentication required`), so the bundle dataset must be uploaded through the
Kaggle web UI (or after `kaggle auth login` / a fresh token).
