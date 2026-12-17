---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - qwen3.5
  - localization
  - translation
  - glossary
  - hindi
  - spanish
  - ifmtbench
  - adaption-labs
language:
  - en
  - hi
  - es
datasets:
  - dme5245/localezero-dataset
model-index:
  - name: LocaleZero-2B V5
    results:
      - task:
          type: text-generation
          name: IFMTBench (local judge)
        dataset:
          name: IFMTBench
          type: tencent/IFMTBench
          split: test
        metrics:
          - name: Pilot overall (84)
            type: accuracy
            value: 84.05
          - name: Single-constraint overall (4506)
            type: accuracy
            value: 67.08
          - name: Multi-constraint overall (2838)
            type: accuracy
            value: 44.42
---

# LocaleZero-2B

LocaleZero-2B is a **LoRA adapter** for [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) built for **glossary-aware UI localization**. It translates UI strings while respecting product terminology, context, placeholders, markup, and formatting constraints.

- **Recommended adapter:** V5 (repository root)
- **Ablations included:** `v4/`, `v3.1/`
- **Base model:** `Qwen/Qwen3.5-2B`
- **License:** Apache-2.0
- **Author:** Dellano Samuel Fernandez

## Release links

| Platform | Link |
|---|---|
| Dataset | [dme5245/localezero-dataset](https://huggingface.co/datasets/dme5245/localezero-dataset) |
| Kaggle model | [machinet5/localezero-2b](https://www.kaggle.com/models/machinet5/localezero-2b) |
| Kaggle dataset | [machinet5/localezero-kaggle-input](https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input) |
| GitHub | [dellano54/localezero](https://github.com/dellano54/localezero) |
| Raw scores | [`official_scores_local.json`](./official_scores_local.json) |

## Benchmark results

Official IFMTBench evaluation used Tencent's unmodified `run_eval.py`. Generation and local-judge scoring ran on a **1x NVIDIA RTX PRO 6000 Blackwell GPU machine**. The judge was a local **Qwen3.5-35B-A3B** OpenAI-compatible endpoint (greedy, `enable_thinking=False`, 256 max new tokens).

> Scores are from a disclosed local judge for internal comparison. They are **not** directly comparable to published IFMTBench leaderboard numbers.

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
|---|---:|---:|---:|
| Base Qwen3.5-2B | 78.57 | 57.03 | 27.80 |
| LocaleZero V3.1 | 78.10 | 61.04 | 31.87 |
| LocaleZero V4 | 82.62 | 60.92* | 32.15 |
| **LocaleZero V5** | **84.05** | **67.08** | **44.42** |

\*V4 single scored 4,505/4,506 rows (one unscored). V5 scored every evaluated row.

<p align="center">
  <img src="assets/benchmark-overall.png" alt="Overall IFMTBench scores" width="900" />
</p>

<p align="center">
  <img src="assets/benchmark-single-breakdown.png" alt="Single-constraint breakdown" width="960" />
</p>

<p align="center">
  <img src="assets/benchmark-multi-breakdown.png" alt="Multi-constraint breakdown" width="940" />
</p>

<p align="center">
  <img src="assets/benchmark-delta.png" alt="V5 improvement over base" width="740" />
</p>

## Intended use

Use this adapter when you need to localize short UI/product strings where the translation must follow a glossary and preserve product context and formatting.

**Good inputs**
- UI labels, buttons, settings, error messages, notifications
- Strings with glossary constraints ("translate X as Y")
- Strings with placeholders/tags/ICU/JSON/XML/markup that must be preserved

**Not the target**
- Long-form literary translation
- Unconstrained general chat
- High-stakes legal/medical translation without human review

## Training (Adaption Labs)

All training runs were executed on **Adaption Labs AutoScientist** using the same LoRA recipe over `Qwen/Qwen3.5-2B`. V5 training data also includes rows generated through **Adaption Labs Invent** and filtered locally.

### Common recipe

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3.5-2B` |
| Method | LoRA (PEFT) |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj` |
| Learning rate / scheduler | `1e-4`, cosine |
| Batch / warmup / weight decay | 8 / 0.05 / 0.01 |
| Train on inputs | false |
| Loss / epochs | SFT / 3 |

### Per-run record

| Version | Rows | Adaption AutoScientist run | Result | Notes |
|---|---:|---|---|---|
| V1 (control) | 1,280 | `3a1044aa-d933-43e2-908a-c013d5b7dc46` | completed | Initial glossary-aware baseline. |
| V2 | 4,736 | `180b0e60-e6a6-4e0a-91a3-d4989b3fe5ac` | completed | Expanded coverage. |
| V3 | 4,736 | `b143775b-fa7c-4960-ad9f-b14323d59d22` | failed | Under-trained; replaced by V3.1. |
| V3.1 | 4,736 | `c4ba60ad-9c1f-4baf-bd10-6e3a1b4a4b94` | succeeded | Verified recipe retrain (eval loss 0.00932, win rate 0.9515). |
| V4 | 5,888 | `ebfa6a9c-6935-4fe7-9909-bed150c88df1` | succeeded | +1,152 format/contrast rows (win rate 0.9365). |
| V5 attempt 1 | 8,144 | `3bb33086-a637-4962-a20f-7625830879b4` | failed | Pre-start failure. |
| V5 final | 8,144 | `9167e8d0-a5e6-4ab5-8c2f-4d1f9df7040b` | succeeded | Final recommended model (eval loss 0.1763, win rate 0.8333). |

### V5 data generation (Adaption Invent)

| Invent job | Purpose | Rows used |
|---|---|---:|
| `64193034-90a7-4eca-a3c4-cb40d0a7d5fb` | Format-preserving localization | 800 |
| `b4e3dfa5-856c-485b-965a-9e484fc75bbf` | Glossary/style constraints | 800 |
| `8dee31da-0f0c-4387-8ec6-2c031373059d` | Broader IFMT-style coverage | 656 |

V5 processed dataset: `e9a5d249-922e-4097-8cea-4a9241328de6`.

## Evaluation harness

- **Generation:** `scripts/run_bench_gpu.py` (deterministic, `do_sample=False`, `enable_thinking=False`).
- **Judge:** `scripts/judge_server.py` (local Qwen3.5-35B-A3B, OpenAI-compatible endpoint).
- **Scoring:** `scripts/judge_and_score.py` + Tencent's unmodified `run_eval.py`.
- **Hardware:** 1x NVIDIA RTX PRO 6000 Blackwell GPU machine.

## How to use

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

## Files

```text
.
├── README.md
├── adapter_config.json                # V5 (recommended)
├── adapter_model.safetensors          # V5 (recommended)
├── official_scores_local.json
├── assets/
│   ├── benchmark-overall.png
│   ├── benchmark-single-breakdown.png
│   ├── benchmark-multi-breakdown.png
│   └── benchmark-delta.png
├── v3.1/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
└── v4/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

## Limitations

- Synthetic/adapted training data may miss real-world localization edge cases.
- Local judge shares model family with the evaluated base; use as an internal signal, not a substitute for human evaluation.
- Strongest on included Hindi/Spanish UI terminology and V5 constraint patterns.
- Not intended for long-form literary translation or high-stakes domains without review.

## License

Apache-2.0. Base model license/terms from Qwen3.5-2B apply.
