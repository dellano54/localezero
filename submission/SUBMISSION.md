# LocaleZero-2B — a tiny open model that localizes UI text with a company glossary

**Author:** Dellano Samuel Fernandez (solo entry)
**Event:** Adaptive Intelligence Challenge — HackCulture · **Submitted:** 17 December 2026 (deadline 17 Dec 2026, 23:59 IST)
**Base model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0, 2B parameters)
**Recommended checkpoint:** LocaleZero **V5** LoRA adapter (V3.1 and V4 are released alongside as documented ablations)

## Links

> Staged, upload-ready copies live in `release/`.

| Artifact | Link | Status |
|---|---|---|
| Model (HF, LoRA adapters V5 + V3.1 + V4) | [`dme5245/localezero-2b`](https://huggingface.co/dme5245/localezero-2b) | staged in `release/model/localezero-2b` |
| Dataset (HF, training data + provenance) | [`dme5245/localezero-dataset`](https://huggingface.co/datasets/dme5245/localezero-dataset) | staged in `release/dataset/localezero` |
| Kaggle model (V5 + V3.1 + V4 variations) | [`machinet5/localezero-2b`](https://www.kaggle.com/models/machinet5/localezero-2b) | public on Kaggle |
| Kaggle notebook (reproducible input/notebook packaging) | `TBD` | benchmark generation/scoring ran on a 1× NVIDIA RTX PRO 6000 Blackwell GPU machine |
| Kaggle dataset (input bundle) | [`machinet5/localezero-kaggle-input`](https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input) | `LocaleZero-Kaggle-input.zip` built |
| GitHub repo | [`dellano54/localezero`](https://github.com/dellano54/localezero) | public, commit `c844851` |
| Score file (official evaluator, local judge) | [`submission/official_scores_local.json`](official_scores_local.json) | ready |

---

## 1. Summary

**LocaleZero-2B is a 2B-parameter Qwen3.5-2B model with a small LoRA adapter that learns to use an unfamiliar company glossary to localize UI strings, choosing the right sense of an ambiguous term from context while preserving markup, placeholders and variables.**

The adapter is trained through **Adaption AutoScientist** on synthetic instruction data (author-built lexicon-driven templates + Adaption *Invent* / data-generation outputs), and evaluated with **Tencent's unmodified IFMTBench evaluator** on the full official test splits plus the 84-prompt pilot.

Under a local, disclosed judge (**Qwen3.5-35B-A3B**, greedy decoding, 256 new tokens), the recommended **V5** adapter beats the untrained base model on every split:

| Model | Pilot (84) | Single-constraint (4,506) | Multi-constraint (2,838) |
|---|---:|---:|---:|
| base `Qwen/Qwen3.5-2B` | 78.57 | 57.03 | 27.80 |
| V3.1 | 78.10 | 61.04 | 31.87 |
| V4 | 82.62 | 60.92 | 32.15 |
| **V5** | **84.05** | **67.08** | **44.42** |

Overall average reported by the official evaluator on a 0–100 scale. V5 vs base: **+5.48** pilot, **+10.05** single, **+16.64** multi; V5 vs V4: **+1.43 / +6.16 / +12.27**. All 4 models × 3 splits were scored: 21,852 of 21,853 response rows (one V4/single item unscored; see §8).

Everything is released: the LoRA adapters, the 8,144-row training set and its provenance, the generation/scoring/judge scripts, the Kaggle notebook flow, the score file, and the model/dataset cards.

---

## 2. The problem

A localization team's hardest constraints are not fluency:

- **Glossary disambiguation.** A company glossary says *favorite* (a saved sidebar item) is "पसंद" in one product context and *favorite* (preferred) is "प्राथमिकता" in another. The same English word must become different Hindi strings depending on the screen and the context supplied in the prompt.
- **Constraint preservation.** UI strings are full of tags (`<b>`, `<a href>`), inline code (`` `$USER_ID` ``), variables (`{count}`), ICU plural syntax, JSON/XML/YAML keys, layout and markdown. Translating the string must not break any of them.
- **Honouring instructions.** Style, tone, context background and "translate only the value / keep keys untouched" instructions must all survive.

IFMTBench (Tencent, 2026; ACL anthology WMT 2026 hard-example study) formalizes seven single-constraint classes and multi-constraint combinations of this task. LocaleZero's product target is narrower and concrete: **Hindi and Spanish UI localization with a company glossary**, evaluated on a frozen held-out local suite plus the official IFMTBench splits as an external transfer test.

---

## 3. Approach: data-first adaptation of a 2B model

1. **Authored a small, interpretable data engine.** `lexicon.tsv` (40 ambiguous English headwords with Hindi/Spanish senses and context triggers) and `lexicon-v2.tsv` (72 terms) drive templated prompt/completion pairs covering markup, JSON, prose, two-term sentences, action frames, reversed glossary orders and context contrasts. Dev/test words are disjoint from training words; a separate held-out set (`v3-holdout.jsonl`) was kept out of training and model selection.
2. **Used Adaption as the data + training loop.** Uploaded datasets to Adaption **Data**, generated extra rows with **Invent**, and trained **Qwen/Qwen3.5-2B** instruction-LoRA adapters with **AutoScientist** (`max_iterations: 1`, target win rate 0.70, 0 augmentation rows, 0 credits recorded on the voucher).
3. **Iterated with documented failures.** V3 collapsed because its recorded recipe was under-trained (1 epoch, lr 1e-5, 21 steps) and failed the local checks (14/96); V3.1 retrained the same data with the verified recipe and passed 96/96. V4 added 1,152 lexicon-driven format/contrast rows. V5 added 2,256 filtered Invent rows spanning format, gloss/style and all IFMTBench constraint classes.
4. **Evaluated honestly.** Local held-out checks, an IFMTBench-derived Spanish diagnostic, and the official evaluator on the full 4,506 + 2,838 splits and the 84-prompt pilot — every condition disclosed, judges named, judge-choice caveats stated.

---

## 4. Iterations (V1 → V5)

| Version | Role | Adaption experiment ID | Adaption processed dataset ID | Rows | Recorded recipe | Outcome |
|---|---|---|---|---:|---|---|
| base | Untrained reference | — | — | — | — | 78.57 / 57.03 / 27.80 (pilot / single / multi) |
| V1 | Frozen control | `3a1044aa-d933-43e2-908a-c013d5b7dc46` | `058635d2-456f-48e2-9a85-7334d697b0e9` | 1,280 | 1 epoch, r=16, α=32, dropout 0.0, lr 5e-5, 22 steps | AutoScientist reported 92% preference wins vs base; final eval loss 0.2012 |
| V2 | First expansion | `180b0e60-e6a6-4e0a-91a3-d4989b3fe5ac` | `ef56e883-cdda-414f-8552-2b00ffc6cb2c` | 4,736 | 3 epochs, lr 1e-4, 63 steps (AutoScientist-selected) | Fixed several V1 Hindi failures; exposed a `You → Y` copy bug in 288 prompts (fixed in V3 data) |
| V3 | Candidate retrain | `b143775b-fa7c-4960-ad9f-b14323d59d22` | `99417897-66a5-4f2c-86c9-0f8a412ea7aa` | 4,736 | 1 epoch, lr 1e-5, 21 steps (under-trained / recipe mismatch) | **Failed**: 14/96 local, 70/288 fresh → rejected |
| V3.1 | Verified retrain of same data | `c4ba60ad-9c1f-4baf-bd10-6e3a1b4a4b94` | `99417897-66a5-4f2c-86c9-0f8a412ea7aa` | 4,736 | **Verified recipe**: 3 epochs, lr 1e-4, 63 steps, r=16, α=32, dropout 0.05, batch 8, cosine, warmup 0.05, wd 0.01, max_grad_norm 1, train_on_inputs false, modules `k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj`; eval loss 0.00932; win rate 0.9515 | 96/96 local (44 exact); 284/288 fresh; 112-external glossary 81/112 (72.32%) |
| V4 | Lexicon + format expansion | `ebfa6a9c-6935-4fe7-9909-bed150c88df1` | `4d49edec-acdd-4547-b045-2de0c27d7d63` | 5,888 | Identical verified recipe; win rate 0.9365 | Earlier 84-pilot (Qwen3.5-4B judge): V3.1 81.67% → V4 87.62% — gains are format/structure; one context regression disclosed |
| **V5** | **Broad IFMT + format + gloss/style** | `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b` (relaunch; first attempt `3bb33086-a637-4962-a20f-7625830879b4` failed pre-start on a temporary storage-provider outage) | `e9a5d249-922e-4097-8cea-4a9241328de6` | 8,144 | Identical verified recipe; 3 epochs, 63 steps; win rate 0.8333; final eval loss 0.1763 | **Best on every split** with the local 35B judge (table above) |

Notes:

- All runs: `Qwen/Qwen3.5-2B`, `training_method: "instruction"`, LoRA `r=16`, `alpha=32`, `dropout=0.05`, 7 projection modules, `column_mapping: {prompt: original_prompt, completion: original_completion}`, `max_iterations: 1`, `target_win_rate: 0.7`.
- Both V3.1 and V5 record `n_epochs=3`, `global_step=63` (`trainer_state.json`); AutoScientist caps optimizer steps, so epochs and steps are both reported as recorded.
- V1's initial recipe (reported in the earlier README) was 1 epoch, rank 16, alpha 32, dropout 0, lr 5e-5, batch 8, cosine, weight decay 0.01, 22 steps.

---

## 5. Data

### 5.1 Sources and provenance

| Dataset | Origin | Rows | Where stored |
|---|---|---:|---|
| V1 control | Author-built from `lexicon.tsv` via `build.py` (40 ambiguous terms, Hindi + Spanish, twin context pairs, dev 32, test 96) | 1,280 | `data/train.jsonl` |
| V2 | V1 + 3,456 rows (markup 1,440, JSON 576, prose 864, two-term 576) from 12 new sentence patterns via `build_v2.py`; 32 headwords informed by an Adaption Invent pilot (`6a0b39dc-6061-49b5-93b1-986cb36990bb`, 100 Hindi rows) but re-authored into controlled templates | 4,736 | `data/LocaleZero-v2.jsonl` |
| V3 candidate | `build_v3.py`: kept 1,280 V1 rows, repaired the `You → Y` corruption, retained 1,728 rows across six V2 patterns, replaced 1,728 rows with 18 pairs of instruction variants over 12 training headwords in both senses and both languages | 4,736 | `data/LocaleZero-v3-candidate.jsonl` |
| V4 | V3 candidate + 1,152 templated contrastive/format examples built by `build_v4.py` from `lexicon.tsv` + `lexicon-v2.tsv` (72 terms; 8 action frames; JSON/layout/markup packs); exact prompt overlaps with local test/dev/holdout and IFMTBench multi-constraint rejected | 5,888 | `data/LocaleZero-v4-ifmt.jsonl` |
| V5 | V4 (5,888 unchanged) + 2,256 accepted rows from three Adaption Invent datasets (below) via `scripts/build_v5.py` | 8,144 | `data/LocaleZero-v5-ifmt.jsonl` |

**Invent datasets used for V5 (all generated through Adaption on 16 Dec 2026):**

| Dataset | ID (as recorded in `docs/v5-plan.md`) | Requested rows | Accepted | Focus |
|---|---|---:|---:|---|
| LocaleZero-v5-format | `64193034-90a7-4eca-a3c4-cb40d0a7d5fb` | 400 | 394 | HTML/code tags, inline code, layout, structured data (JSON/XML/YAML) |
| LocaleZero-v5-gloss-style | `b4e3dfa5-856c-485b-965a-9e484fc75bbf` | 400 | 399 | Glossary disambiguation, background context, style instructions |
| LocaleZero-v5-ifmt-broad | `8dee31da-0f0c-4387-8ec6-2c031373059d` | 1,500 | 1,463 | All 7 IFMTBench constraint classes, multi-constraint rows (~25%), English + Chinese instructions (some Spanish/Hindi), ≥200 Hindi-target and ≥200 Spanish-target UI rows |
| **Total added** | | **2,300** | **2,256** | merged with V4's 5,888 rows → **8,144** |

V5 composition: Hindi 3,513 · Spanish 3,414 · other targets 1,217. SHA-256: `fcc70af82a198305c9eb9c3c4ee479e391760480f7be1a3fdb4b6b760806314d` (`data/v5-report.json`).

### 5.2 Assembly and filtering (V5)

`scripts/build_v5.py` normalises Adaption exports (`enhanced_prompt`/`enhanced_completion` → `prompt`/`completion`), keeps V4's 5,888 rows unchanged, and rejects rows that: are empty/meta/refusals (1), miss a required placeholder (17), drop or unbalance HTML tags (10), are invalid JSON when valid JSON is required (2), lack Devanagari script or contain too little Hindi (11), lack expected Spanish text (1), or duplicate another completion (2). Total rejected: 49 of 2,300. Examples of every rejection class are recorded in `data/v5-report.json`.

### 5.3 Leakage and held-out shields

- Training prompts are screened for exact overlap with `data/test.jsonl`, `data/dev.jsonl`, `data/v3-holdout.jsonl` and IFMTBench multi-constraint sources; no matches remain.
- `data/dev.jsonl` (32) and `data/test.jsonl` (96) use only two source sentences and 12 ambiguous words; `data/v3-holdout.jsonl` (288) crosses six new words with six paired instruction contrasts in each language. None of the three is used for training or model selection.
- Data is **synthetic** (author-authored templates + LLM-generated Adaption Invent rows). It is not native-speaker-certified and should be treated as a training/benchmark artifact, not a production translation memory.

---

## 6. Training and compute

- **Framework:** Adaption AutoScientist (instruction LoRA) on `Qwen/Qwen3.5-2B`; adapters are standard PEFT `adapter_config.json` + `adapter_model.safetensors`.
- **Cost:** every training run was recorded at **0 credits** using the first-month AutoScientist voucher. Invent data generation is metered separately (pilot quote 10 credits; broad dataset estimate ~150 credits) — check the Adaption usage dashboard for the billed total.
- **Generation benchmarks:** `scripts/run_bench_gpu.py` on a 1× NVIDIA RTX PRO 6000 Blackwell GPU machine: loads the 2B base once, hot-swaps adapters with verified LoRA hooks, greedy decoding (`do_sample=False`), `enable_thinking=False`, `padding_side='left'`; caps: local/fresh 96 tokens, external 768, pilot/full 4,096; batch 8 for quick suite, 16 for full splits; resumable per-prompt output files.
- **Scoring:** Tencent `run_eval.py` unmodified, called from `scripts/judge_and_score.py` on the same 1× RTX PRO 6000 Blackwell machine against the local judge server on `127.0.0.1:8877` (§7.1). Kaggle is used for input/notebook packaging and artifact transfer, not as the hardware description.

---

## 7. Evaluation

### 7.1 Conditions and disclosure (read before comparing numbers)

- **Policy runtime:** `Qwen/Qwen3.5-2B` (bf16) + LoRA adapters, swapped via forward hooks (`scripts/run_bench_gpu.py`); chat template with `enable_thinking=False`.
- **Official evaluator:** IFMTBench `data/test_single_constraint.jsonl` (4,506 rows), `data/test_multi_constraint.jsonl` (2,838 rows), plus the 84-prompt pilot (12 unique origins per class × 7 classes, seed 20261214, from `test_single_constraint.jsonl`). Responses are matched to inputs by `md5`; because generated rows use `md5 = sha256(input)`, the driver writes `runs/kaggle/inputs_hashed_single.jsonl` / `inputs_hashed_multi.jsonl` and asserts input/response md5 sets are equal before each scoring job.
- **Judge:** a **local Qwen3.5-35B-A3B** (bf16, ~71.9 GB, `local_files_only`) exposed through `scripts/judge_server.py`, a dependency-free OpenAI-compatible HTTP server (`/v1/chat/completions`). The official evaluator sees `LLM_API_BASE=http://127.0.0.1:8877/v1`, `LLM_MODEL_NAME=Qwen3.5-35B-A3B`, `LLM_TEMPERATURE=0.0`, `LLM_MAX_TOKENS=256`, 16 workers, 3 retries. Judge decoding: greedy, `enable_thinking=False`, max 256 new tokens, batched 16, prompt-key cache, OOM batch split.
- **Why local:** the RTX PRO 6000 Blackwell machine continued directly after generation without internet. The server writes to `runs/kaggle/judge_server.log`; model loading took several minutes.
- **Not the leaderboard judge.** The published IFMTBench leaderboard uses a different judge/harness. These numbers are **internal, self-reported scores under a disclosed local judge** and must not be presented as leaderboard results or compared to published IFMTBench percentages.

### 7.2 Official IFMTBench — primary results (local Qwen3.5-35B-A3B judge)

Overall average as reported by `run_eval.py` (`overall_avg` × 100):

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| base | 78.57 | 57.03 | 27.80 |
| V3.1 | 78.10 | 61.04 | 31.87 |
| V4 | 82.62 | 60.92 | 32.15 |
| **V5** | **84.05** | **67.08** | **44.42** |

Deltas (percentage points):

| Comparison | Pilot | Single | Multi |
|---|---:|---:|---:|
| V3.1 − base | −0.47 | +4.01 | +4.06 |
| V4 − base | +4.05 | +3.89 | +4.35 |
| V5 − base | **+5.48** | **+10.05** | **+16.64** |
| V5 − V4 | +1.43 | +6.16 | +12.27 |
| V5 − V3.1 | +5.95 | +7.04 | +13.75 |
| V4 − V3.1 | +4.52 | −0.12 | +0.28 |

Coverage: all rows scored 100% except **V4/single: 4,505 / 4,506** (one item unscored; 99.98%). Raw values: `submission/official_scores_local.json` (copied from `/kaggle/working/localezero/runs/kaggle/official_scores_local.json`); per-class breakdowns and per-item details are in `runs/kaggle/scored_local/<label>/<split>/eval_summary.json` and `eval_details.jsonl` in the Kaggle output.

Reading the table:

- **V5 is the clear winner** on all three splits; the largest gain is on multi-constraint prompts (+16.64 vs base), where V4 was already +4.35 over base.
- **V4 ≈ V3.1** on single/multi (within 0.3 pts); V4's gain is on the pilot (+4.52 vs V3.1), consistent with V4's format/contrast rows.
- **Multi is much harder** than single for every model (27.8–44.4 vs 57.0–67.1).
- V3.1 is slightly below base on the 84-pilot (−0.47, 84 items), while clearly above it on the full single and multi splits.

### 7.3 Local held-out checks (Hindi + Spanish, frozen suites)

| Suite | V2 | V3 | V3.1 |
|---|---|---|---|
| Local 96 (`test.jsonl`): passed | 96/96 | 14/96 | **96/96** |
| Local 96: both contexts pass (48 pairs) | 48/48 | 2/48 | **48/48** |
| Local 96: exact reference match | 32 | 0 | **44** |
| Local 96: passes with action cue | 56 | 67 | **96** |
| Fresh 288 (`v3-holdout.jsonl`): passed | 288/288 | 70/288 | **284/288** (98.61%) |
| Fresh 288: both contexts pass (144 pairs) | 144/144 | 6/144 | **141/144** |
| Fresh 288: exact reference | 36 | 0 | 29 |
| Fresh 288: unchanged despite action change (lower better) | 17 | 6 | 8 |

- Untrained base on the 96-prompt local test (4-bit GGUF, earlier CPU check): **1/96 (1.04%)** — it emitted a glossary list instead of a localized string. This base number is a diagnostic from an earlier run, not the same runtime as the bf16 adapter runs.
- The headless templates make `test.jsonl` narrow: "context pairs" here means two contexts per ambiguous word in Hindi and Spanish; `fresh` is the more informative generalization check. V3.1 trades fewer exact references for far fewer unchanged-output failures and perfect action-cue coverage.

### 7.4 IFMTBench-derived 112-prompt diagnostic (English → Spanish, glossary-only)

Whole English→Spanish slice of `test_multi_constraint.jsonl` (112 prompts, ~16 distinct source passages), scored by a **custom glossary-only check** — not official `run_eval.py`:

| Model | All terms in glossary | Individual terms | chrF++ | BLEU |
|---|---:|---:|---:|---:|
| base | 44 / 112 (39.29%) | 552 / 665 | 72.12 | 56.62 |
| V1 | 73 | 596 | 72.93 | 57.97 |
| V2 | 78 | 602 | 73.12 | 58.96 |
| V3 | 50 (44.64%) | 563 | 72.91 | 57.50 |
| **V3.1** | **81 / 112 (72.32%)** | **606 / 665** | **73.27** | **58.48** |

This diagnostic only checks whether glossary terms appear; it cannot certify meaning or fluency, and the corpus is small. It is reported here as supporting evidence for the base → V1 → V2 → V3.1 trend (V3's dip mirrors the under-trained run).

### 7.5 Earlier 84-prompt pilot under a different judge (Qwen3.5-4B)

Before the full-split run, V3.1 and V4 were scored on the same 84-prompt pilot through unmodified `run_eval.py` with a **local Qwen3.5-4B** judge (a different judge, a different run, no base entry). Results: **V3.1 81.67% → V4 87.62%** overall. Per class (V3.1 → V4): code/tag preservation 75.0 → 100.0; inline code 91.67 → 100.0; layout 83.33 → 100.0; structured data 91.67 → 91.67; glossary 75.0 → 75.0; style 83.33 → 83.33; context 71.67 → 63.33. The evaluator falls back to the judge for glossary/style/context classes, so those are judge scores, not rule gates.

Two disclosures: (1) **do not blend this table with §7.2** — different judge; (2) the headline improvement is narrow — format/structure fixes — and V4 lost one context item because it prepended background commentary instead of translating only. The 84-pilot contains **no Hindi or Spanish target prompts** (targets: Chinese 34, English 17, German 10, Russian 10, French 5, Korean 5, Japanese 2, English 1; all instructions in Chinese), so it measures cross-lingual transfer of constraint following, not the product's Hindi/Spanish localization case.

An earlier partial judged archive (`IFMTBench-judged.zip`) predates these numbers and is superseded by `submission/official_scores_local.json`.

---

## 8. What this does and does not show (limitations)

1. **Judge dependence.** All headline official-evaluator scores come from a local Qwen3.5-35B-A3B judge (same model family as the policy), greedy, 256 new tokens. Scores will move under a different judge, and are not comparable to published IFMTBench leaderboard numbers. Judge choice and decoding are disclosed here and in the model card.
2. **One unscored item.** V4/single is 4,505/4,506 (99.98%); the missing item is a judge-side failure/timeout and does not affect any ranking or delta beyond ±0.01.
3. **Synthetic training data.** Templates and Invent outputs were not reviewed by native speakers. Observed risks: occasional context-commentary leakage, wrong-sense glossary use, or low-quality Hindi (several such rows were filtered in V5, but not all can be caught by rules).
4. **Narrow local suites.** `test.jsonl` covers 12 words in two sentences; `v3-holdout.jsonl` covers six new words in crossed instruction pairs. Neither is a general localization benchmark or a full measure of fluency.
5. **Scope of the evaluated policy.** The adapters target text-only UI localization for Hindi and Spanish (V5 training also includes other target languages from Invent). Arbitrary JSON/XML beyond the tested patterns, character limits, tone, formatting across long documents and human-quality fluency are not certified.
6. **Earlier pilot caveats.** §7.5 is an earlier run with a different (4B) judge and no base entry; the pilot has no Hindi/Spanish targets; V4 regressed on one context item under that judge.
7. **Reproduction cost.** The 35B judge needs ~72 GB of GPU memory (bf16) or a smaller judge with thresholds re-checked; the scoring run took hours for 21,853 rows.

---

## 9. Reproducibility

### 9.1 Repository layout

| Path | What it does |
|---|---|
| `build.py`, `build_v2.py`, `build_v3.py`, `build_v4.py` | Rebuild V1/V2/V3/V4 datasets and manifests from `lexicon.tsv` / `lexicon-v2.tsv` |
| `scripts/build_v5.py`, `scripts/upload_adaption.py`, `scripts/fetch_adaption.py` | Merge/filter V5 data and create/download Adaption datasets |
| `scripts/build_kaggle_bundle.py`, `build_kaggle_notebook.py` | Build `LocaleZero-Kaggle-input.zip` and `LocaleZero-Kaggle.ipynb` |
| `scripts/run_bench_gpu.py` | Offline GPU generation for base/V3.1/V4/V5 on local, fresh, external, pilot and full splits |
| `scripts/judge_server.py` | Local OpenAI-compatible judge server (stdlib HTTP + queue + cache + OOM split) |
| `scripts/judge_and_score.py` | One-shot driver: hash inputs, start judge in background, wait for `/health`, score every label/split with official `run_eval.py`, write `official_scores_local.json` |
| `scripts/score_official.py` | Direct official-evaluator wrapper (used for the earlier API-judge pilot) |
| `data/`, `docs/`, `reports/` | Frozen datasets, manifests, design/audit notes, run records and score CSVs |
| `submission/` | This write-up, short submission copy, model card, dataset card, release checklist, `official_scores_local.json` |
| `release/` | Upload-ready Hugging Face model + dataset staging folders (built 17 Dec 2026) |

### 9.2 Reproducing training data

```bash
python build.py && python build_v2.py && python build_v3.py && python build_v4.py
# scripts/build_v5.py needs the Adaption Invent exports under data/adaption/
python scripts/build_v5.py
```
Hashes to verify: `data/manifest.json`, `data/manifest-v2.json`, `data/manifest-v3.json`, `data/v5-report.json`.

### 9.3 Reproducing generation and scoring (1× RTX PRO 6000 Blackwell machine)

1. **Part 1 (online, cache):** extract `LocaleZero-Kaggle-input.zip` to `/kaggle/working/localezero`; download wheels (transformers + HF stack), `Qwen/Qwen3.5-2B`, and IFMTBench evaluator + splits into `cache/`; verify `cache_manifest.json`.
2. **Part 2 (offline GPU):** install from wheelhouse (`--no-index`), set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`; run quick suite (`local fresh external pilot`) and then `full` (single + multi) via `scripts/run_bench_gpu.py` for `base`, `V3.1`, `V4`, `V5`. Outputs: `runs/kaggle/generation/<label>/{pilot,single,multi}.jsonl`.
3. **Part 3 (local judge, no internet):** on the 1× RTX PRO 6000 Blackwell machine, write `scripts/judge_server.py` and `scripts/judge_and_score.py` into `localezero/scripts/`, run `python /kaggle/working/localezero/scripts/judge_and_score.py`. It hashes `test_single_constraint.jsonl` / `test_multi_constraint.jsonl` into `runs/kaggle/inputs_hashed_{single,multi}.jsonl`, starts the judge in the background (`runs/kaggle/judge_server.log`), waits up to 30 min for `/health`, asserts md5 coverage, runs official `run_eval.py` per label/split, and writes `runs/kaggle/official_scores_local.json`.

Note: the checked-in `LocaleZero-Kaggle.ipynb` still carries the earlier **online API-judge** Part 3 variant (`scripts/score_official.py` with Adaption's endpoint); the local-judge flow actually used for this submission is `scripts/judge_server.py` + `scripts/judge_and_score.py`. The Kaggle output archive remains the authoritative record of the executed cells.

### 9.4 Using the adapters

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-2B"
adapter = "dme5245/localezero-2b"          # V5 at repo root; V3.1 at v3.1/, V4 at v4/
tok = AutoTokenizer.from_pretrained(base_id, padding_side="left")
model = AutoModelForImageTextToText.from_pretrained(base_id, dtype="bfloat16", device_map="auto").eval()
model = PeftModel.from_pretrained(model, adapter)

messages = [{"role": "user", "content": "Translate the following UI string from English to Hindi.\n"
             "Context: A saved-items button in a sidebar. Translate 'Favorites'.\nSource: Favorites"}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, do_sample=False, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
Adapters were trained and evaluated with greedy decoding, `enable_thinking=False`, and the tokenizer's left padding.

---

## 10. Release inventory

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `LocaleZero-V5.zip` (V5 LoRA adapter) | 40,299,629 | `3da1a4e4ec3003ac854ec8c4e6c2b29b88e2e4b366b674d2fdc01876773d1697` |
| `LocaleZero-V4.zip` (V4 LoRA adapter) | 43,685,635 | `1fc3599be72664d9876bdaa5a0ff0b88aaeaffa0765d6047dadd6816851e87b3` |
| `LocaleZero-V3.1.zip` (V3.1 LoRA adapter) | 43,685,635 | `b94dd1b55833e89aced1f2692edb9b831993ea364c04b016a8cf3d9a0339b42f` |
| `data/LocaleZero-v5-ifmt.jsonl` (V5 training set) | 4,541,053 | `fcc70af82a198305c9eb9c3c4ee479e391760480f7be1a3fdb4b6b760806314d` |
| `data/LocaleZero-v3-candidate.jsonl` (V3/V3.1 set) | 2,333,386 | `5df24fc29dd2e3f2bff93bd4e4d62d7fa2f1e92a27420e2ac95ff409e8fc2ad1` |
| `data/train.jsonl` (V1 control set) | 542,478 | `80efa9ec36b15b8b3129c562876c3e877860b402fa8ad5cd22d891ffd0a08dfc` |
| `data/test.jsonl` (96 local) | 73,896 | `8eb7e506a6c9ae2f0b29f1fc7295b89e795eda924d75d0749922f88d9f2bb6fa` |
| `data/v3-holdout.jsonl` (288 fresh) | 217,184 | `12e27b8a40593b7f4d9058dc2a6d6adcc15ae6e12adbca3e51512c39c2ed4a92` |
| `data/dev.jsonl` (32 dev) | 22,480 | `8539486b2e101585dae710bb9ba156faf0240f42893c8a1d2ef10586a936de70` |
| `submission/official_scores_local.json` | 1,602 | (copied to `release/model/localezero-2b/`) |

Also released: `LocaleZero-Kaggle-input.zip`, `LocaleZero-Kaggle.ipynb`, `LocaleZero-V3.1.ipynb`, `LocaleZero-V4.zip`, `IFMTBench-adapters.zip`, `LocaleZero-results.zip`, `V3.1-results.zip`, `reports/` (run records, judge outputs, review CSVs), `docs/`, and both judge scripts.

---

## 11. How Adaption was used

| Adaption capability | Usage |
|---|---|
| Dashboard / account | Verified HackCulture registration; solo entry |
| Data (uploads + processing) | Five processed training datasets: `058635d2…` (V1), `ef56e883…` (V2), `99417897…` (V3/V3.1), `4d49edec…` (V4), `e9a5d249…` (V5); raw mode with `prompt`/`completion` mapping → `original_prompt`/`original_completion` |
| AutoScientist | Six runs: control V1 `3a1044aa…`; V2 `180b0e60…`; V3 `b143775b…`; V3.1 `c4ba60ad…`; V4 `ebfa6a9c…`; V5 `9167e8d0…` (plus failed pre-start attempt `3bb33086…`). Each `max_iterations: 1`, target win rate 0.70; AutoScientist selected/confirmed the recipe (3 epochs, lr 1e-4, 63 steps, r=16/α=32) shared by V3.1/V4/V5 |
| Invent | Hindi pilot `6a0b39dc…` (100 rows; informed lexicon expansion to 72 terms) and three V5 datasets: format, gloss/style, IFMT-broad (2,300 requested, 2,256 accepted) |
| Training cost | 0 credits recorded on every training run (first-month AutoScientist voucher); Invent usage is separate and should be checked on the dashboard |
| Visualize | Not used — no claim made |

---

## 12. HackCulture rubric mapping

**1. Improvement over the baseline.**
- Full official IFMTBench (local Qwen3.5-35B-A3B judge): V5 beats base on single-constraint **67.08 vs 57.03** (+10.05 pts) and multi-constraint **44.42 vs 27.80** (+16.64 pts); pilot **84.05 vs 78.57** (+5.48).
- Local held-out: untrained base 1.04% on the 96-prompt test; V3.1 **96/96** (44 exact, 96 action-cue passes vs 56 for V2); fresh 288 **284/288** (141/144 pairs).
- IFMTBench-derived 112-prompt glossary diagnostic: base **44/112** → V3.1 **81/112** (+33 pts); chrF++ 72.12 → 73.27; BLEU 56.62 → 58.48.
- Earlier 84-pilot (Qwen3.5-4B judge): V3.1 81.67% → V4 87.62%, driven by format/structure fixes (one context regression disclosed).

**2. Dataset quality.**
- 72-term bilingual glossary lexicon expanded from 40; twin context pairs; eight action frames; reversed-order checks; instruction-paraphrase pairs; JSON/layout/markup packs.
- Documented data bug found and fixed (288 corrupted V2 prompts), rejection log for V5 (49 rows across 8 reasons), exact-overlap and leakage screening against three held-out suites and IFMTBench sources, immutable manifests and SHA-256 hashes, frozen held-out suites never used for selection.

**3. Real-world applicability.**
- Directly models the UI-localization workflow: company glossary disambiguation from context while preserving HTML tags, inline code, ICU placeholders, variables, JSON/XML/YAML structure and style instructions for Hindi and Spanish UI strings.
- Same official evaluator that the IFMTBench benchmark uses, on the full 7,344-row test set, with transparent local-judge conditions.

**4. Adaption usage.**
- End-to-end use of Adaption: five Data uploads, six AutoScientist runs (including a failed run that was diagnosed and fixed with a verified retrain), four Invent generations, recipe selection and recorded zero-credit training.
- Failure → diagnosis → retrain (V3 → V3.1) and data → expansion → evaluation (V4 → V5) form the adaptive-intelligence loop.

**5. Open release.**
- Three released LoRA adapters (V5 recommended; V3.1/V4 ablations) compatible with `Qwen/Qwen3.5-2B` (Apache-2.0), training datasets with provenance and hashes, generation/scoring/judge scripts, Kaggle notebook, raw score files, model card and dataset card.
- Staged in `release/` and documented in this folder; publication links are filled via [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).

---

## 13. Team & contact

- **Dellano Samuel Fernandez** — solo participant, ideation, data construction, Adaption runs, GPU benchmarking, evaluation and release.
- Base model: Qwen3.5-2B (`Qwen/Qwen3.5-2B`, Apache-2.0); benchmark: IFMTBench (`tencent/IFMTBench`, Tencent);
- Additional references: [Adaptive Intelligence Challenge](https://hackculture.io/hackathons/adaptive-intelligence-challenge), [WMT 2026 hard-example study](https://aclanthology.org/2026.wmt-main.116/).
