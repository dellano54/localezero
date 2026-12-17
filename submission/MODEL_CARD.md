---
base_model: Qwen/Qwen3.5-2B
library_name: peft
license: apache-2.0
language:
  - hi
  - es
  - en
pipeline_tag: text-generation
tags:
  - peft
  - lora
  - localization
  - glossary
  - ifmtbench
  - adaption
---

# LocaleZero-2B (LoRA adapters for Qwen3.5-2B)

**Author:** Dellano Samuel Fernandez · **Released:** 17 December 2026 · **Base model:** [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0)

## Model summary

LocaleZero-2B is a set of small LoRA adapters for `Qwen/Qwen3.5-2B` that teach a 2B model to localize UI strings while following an unfamiliar company glossary: choosing the right sense of an ambiguous term from the product context, and preserving HTML tags, inline code, ICU placeholders, variables, JSON/XML keys and style instructions. The main target languages are **Hindi** and **Spanish**; V5's training data also includes other target languages.

**Recommended adapter: V5 (repository root).** V3.1 and V4 are included as ablations:

| Folder | Version | Training rows | Notes |
|---|---|---:|---|
| root | **V5** | 8,144 | Best on every evaluated split (single, multi, pilot) under the local judge |
| `v3.1/` | V3.1 | 4,736 | Verified-recipe retrain; best exact-reference Hindi/Spanish local checkpoint |
| `v4/` | V4 | 5,888 | Adds 1,152 lexicon/format contrast rows; format-focused gains on the earlier 4B-judged pilot |

Each folder contains the standard PEFT files `adapter_config.json` and `adapter_model.safetensors` (LoRA r=16, α=32, dropout 0.05, target modules `k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj`; base config names `togethercomputer/Qwen3.5-2B`, weights are `Qwen/Qwen3.5-2B`).

## Intended use

- **Direct use:** instruction-style UI string translation with an inline glossary and context (e.g. "Translate this UI label from English to Hindi. Context: … Glossary: translate 'Favorites' as … Source: …"), greedy decoding, thinking disabled.
- **Downstream use:** prototyping glossary-aware localization pipelines, research on constrained translation/instruction following, or initialization for further fine-tuning.
- **Out-of-scope use:** production translation without human review; legal/medical/safety-critical content; character-limited or long-form documents; languages outside the trained set; claims of official IFMTBench leaderboard parity.

## Training data and provenance

Built by the author from a bilingual glossary lexicon plus Adaption-generated data:

- **V1** `data/train.jsonl` (1,280 rows): 40 ambiguous English terms, Hindi + Spanish, twin context pairs, tags/variables; dev 32, test 96 kept separate.
- **V2** 4,736 rows: adds markup (1,440), JSON (576), prose (864) and two-term (576) rows from 12 authored patterns informed by an Adaption Invent pilot (100 Hindi rows, ID `6a0b39dc-6061-49b5-93b1-986cb36990bb`).
- **V3 / V3.1** (4,736 rows, `data/LocaleZero-v3-candidate.jsonl`, sha256 `5df24fc2…`): fixes 288 corrupted V2 prompts and rebalances instruction-contrast pairs; `v3-holdout.jsonl` (288) is held out.
- **V4** (5,888 rows): V3 candidate + 1,152 lexicon-driven contrast/format rows (72 terms, 8 action frames, JSON/layout/markup packs).
- **V5** (8,144 rows, `LocaleZero-v5-ifmt.jsonl`, sha256 `fcc70af82a198305c9eb9c3c4ee479e391760480f7be1a3fdb4b6b760806314d`): V4 + 2,256 accepted rows from three Adaption Invent datasets — format (`64193034-90a7-4eca-a3c4-cb40d0a7d5fb`, 400 requested), gloss/style (`b4e3dfa5-856c-485b-965a-9e484fc75bbf`, 400) and broad IFMT constraint classes (`8dee31da-0f0c-4387-8ec6-2c031373059d`, 1,500). 49 rows were rejected for unbalanced HTML, missing placeholders, invalid JSON, wrong script, refusals or duplicates; see `v5-report.json`. Language targets: Hindi 3,513, Spanish 3,414, other 1,217.

The data is **synthetic** (author templates plus LLM-generated Adaption Invent outputs), collected/curated by the author, and **has not received independent native-speaker review**. No personal data is used.

## Training procedure

Adaption **AutoScientist** instruction LoRA runs on `Qwen/Qwen3.5-2B` (`max_iterations: 1`, target win rate 0.70, 0 augmentation rows, 0 credits recorded on the voucher). Verified recipe shared by V3.1, V4 and V5:

- LoRA r=16, alpha=32, dropout=0.05, 7 projection modules, `train_on_inputs=false`
- 3 epochs, batch size 8, lr 1e-4, cosine schedule, warmup ratio 0.05, weight decay 0.01, max grad norm 1
- 63 recorded optimizer steps (`trainer_state.json`; AutoScientist step cap)

Run IDs: V3.1 `c4ba60ad-9c1f-4baf-bd10-6e3a1b4a4b94` (win rate 0.9515, eval loss 0.00932) · V4 `ebfa6a9c-6935-4fe7-9909-bed150c88df1` (0.9365) · V5 `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b` (0.8333, eval loss 0.1763). V1 control: `3a1044aa-d933-43e2-908a-c013d5b7dc46`; V2: `180b0e60-e6a6-4e0a-91a3-d4989b3fe5ac`; V3 (failed, under-trained): `b143775b-fa7c-4960-ad9f-b14323d59d22`.

## Evaluation

### Official IFMTBench, full splits + 84-prompt pilot

Evaluator: Tencent's unmodified `run_eval.py` (`single` 4,506 rows, `multi` 2,838 rows, `pilot` 84 rows). Policy generation: greedy, `enable_thinking=False`, max 4,096 new tokens, chat template. **Judge: a local Qwen3.5-35B-A3B (bf16, offline) served through a custom OpenAI-compatible endpoint — greedy, max 256 new tokens.** This is a disclosed internal judge, **not** the published leaderboard judge; do not compare these numbers to leaderboard results.

Overall average (`overall_avg` × 100):

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| base `Qwen/Qwen3.5-2B` | 78.57 | 57.03 | 27.80 |
| V3.1 | 78.10 | 61.04 | 31.87 |
| V4 | 82.62 | 60.92 | 32.15 |
| **V5 (recommended)** | **84.05** | **67.08** | **44.42** |

V5 vs base: **+5.48 / +10.05 / +16.64** points; V5 vs V4: **+1.43 / +6.16 / +12.27**. Coverage: 21,852 of 21,853 response rows scored (one V4/single item unscored; 99.98%). Raw scores: `official_scores_local.json`.

### Local held-out suites (Hindi + Spanish)

- Untrained base on `test.jsonl` (96 prompts, 4-bit GGUF diagnostic): **1/96 (1.04%)**.
- V3.1: **96/96** on local test (48/48 context pairs, 44 exact references, 96 action-cue passes vs 56 for V2); **284/288 (98.61%)** on the fresh holdout (141/144 pairs, 29 exact, 8 unchanged-despite-action-change vs 17 for V2).
- V2: 96/96 local (32 exact), 288/288 fresh (36 exact).
- V3 (under-trained failure): 14/96 local, 70/288 fresh — rejected and retrained as V3.1.

### IFMTBench-derived 112-prompt diagnostic (English → Spanish, glossary-only check)

Base 44/112 (39.29%) → V1 73 → V2 78 → V3 50 → **V3.1 81/112 (72.32%)**; individual terms 552/665 → 606/665; chrF++ 72.12 → 73.27; BLEU 56.62 → 58.48. Not official `run_eval.py` scoring.

### Earlier 84-prompt pilot with a different (Qwen3.5-4B) judge

V3.1 81.67% → V4 87.62% overall; gains came from the format/structure classes, with one context-class regression (V4 prepended background commentary to an item). This earlier table uses a different judge and has no base entry — do not blend it with the table above.

## Limitations and risks

- **Judge dependence:** headline scores are under a local Qwen3.5-35B-A3B judge (same family as the policy) and are not comparable to published IFMTBench results.
- **Synthetic data:** no native-speaker certification; possible grammar, sense or style errors; bias toward the authored template patterns and the generating LLM's language variants.
- **Evaluation scope:** local tests are small and headless-template-heavy; the official 84-pilot contains no Hindi/Spanish target prompts (it measures cross-lingual transfer of constraint following). One V4/single item is unscored.
- **Losses are not quality:** V4/single −0.12 vs V3.1 is noise; prefer V5 which leads all splits.
- **Generation settings:** trained/evaluated at greedy decoding with thinking disabled; other decoding may behave differently. Other languages in V5 data (beyond Hindi/Spanish) are less validated.
- **No human fluency certification.**

## Ethical considerations

Training data is synthetic and contains no personal data. The model can reproduce biases of its base model and generating LLM; outputs should be reviewed by a human before production localization use. Released under Apache-2.0, compatible with the base model's license (verify downstream license compliance for `Qwen/Qwen3.5-2B`).

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-2B"
adapter = "dme5245/localezero-2b"      # V5 at repo root; V3.1 at v3.1/; V4 at v4/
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

The adapters were trained with `enable_thinking=False`, greedy decoding and left padding. Policy generation and official scoring were run on a **1× NVIDIA RTX PRO 6000 Blackwell GPU machine** using Transformers 5.x with PyTorch CUDA; PEFT 0.15.1 exported the adapters. Kaggle is used for notebook/input packaging and result transfer, not as the benchmark hardware.

## Files, environment and citation

- Framework versions: PEFT 0.15.1; PyTorch CUDA; Transformers 5.x; Adaption AutoScientist; IFMTBench evaluator (pinned commit `b3e25e3…`, Tencent).
- Kaggle model release: [machinet5/localezero-2b](https://www.kaggle.com/models/machinet5/localezero-2b) (V5, V3.1, V4 variations).
- Related artifacts: training dataset, build scripts, judge server, score file, and write-up linked from the repository/model card.
- Base model: Qwen3.5-2B (Qwen Team, 2026) — cite `@misc{qwen3.5, ...}` per the Qwen model card. Benchmark: IFMTBench / WMT 2026 hard-example study (`https://aclanthology.org/2026.wmt-main.116/`).

**Model card author:** Dellano Samuel Fernandez (solo) · **Contact:** via the repository/HackCulture entry · **Last updated:** 17 December 2026.
