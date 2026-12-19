---
license: apache-2.0
task_categories:
  - text-generation
  - translation
language:
  - en
  - hi
  - es
tags:
  - localization
  - ui-translation
  - glossary
  - instruction-tuning
  - ifmtbench
  - adaption-labs
pretty_name: LocaleZero UI Localization Dataset
size_categories:
  - 1K<n<10K
configs:
  - config_name: v5
    data_files: "LocaleZero-v5-ifmt.jsonl"
    default: true
  - config_name: v4
    data_files: "LocaleZero-v4-ifmt.jsonl"
  - config_name: v3-candidate
    data_files: "LocaleZero-v3-candidate.jsonl"
  - config_name: v2
    data_files: "LocaleZero-v2.jsonl"
  - config_name: v1-train
    data_files: "train.jsonl"
  - config_name: dev
    data_files: "dev.jsonl"
  - config_name: test
    data_files: "test.jsonl"
  - config_name: holdout
    data_files: "v3-holdout.jsonl"
---

# LocaleZero Dataset

LocaleZero is a dataset for **glossary-aware UI localization**: translating UI strings while preserving product terminology, context, placeholders, markup, and formatting constraints.

It was built for training [LocaleZero-2B](https://huggingface.co/dme5245/localezero-2b), a LoRA adaptation of `Qwen/Qwen3.5-2B`.

## Release links

| Platform | Link |
|---|---|
| Model | [dme5245/localezero-2b](https://huggingface.co/dme5245/localezero-2b) |
| Kaggle model | [machinet5/localezero-2b](https://www.kaggle.com/models/machinet5/localezero-2b) |
| Kaggle dataset | [machinet5/localezero-kaggle-input](https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input) |
| GitHub | [dellano54/localezero](https://github.com/dellano54/localezero) |

## Dataset summary

| File | Rows | Purpose |
|---|---:|---|
| `LocaleZero-v5-ifmt.jsonl` | 8,144 | Final training set (recommended) |
| `LocaleZero-v4-ifmt.jsonl` | 5,888 | V4 training set |
| `LocaleZero-v3-candidate.jsonl` | 4,736 | V3/V3.1 training set |
| `LocaleZero-v2.jsonl` | 4,736 | V2 training set |
| `train.jsonl` | 1,280 | V1 control training set |
| `dev.jsonl` | 32 | Held-out dev |
| `test.jsonl` | 96 | Held-out local test |
| `v3-holdout.jsonl` | 288 | Held-out generalization suite |

Supporting files: `lexicon.tsv`, `lexicon-v2.tsv`, `manifest*.json`, `v5-report.json`, `provenance/`.

## Schema

The training files contain one JSON object per line.

```json
{
  "prompt": "Translate from English to Spanish. Use «Guardar» for «Save». Source: Save",
  "completion": "Guardar",
  "source": "v4"
}
```

Earlier training splits contain `prompt` and `completion`. V5 also includes a `source` label. Held-out suites include additional regression-test metadata alongside the prompt and completion.

## Data lineage

[Training recipe and Adaption Labs runs](https://github.com/dellano54/localezero/blob/main/docs/training.md)

| Version | Rows | Built from | Notes |
|---|---:|---|---|
| V1 | 1,280 | `build.py` + `lexicon.tsv` | Initial glossary-aware Hindi/Spanish baseline. |
| V2 | 4,736 | `build_v2.py` | Expanded coverage and harder constraints. |
| V3 candidate | 4,736 | `build_v3.py` | Prompt repair + rebalance (used by V3.1). |
| V4 | 5,888 | `build_v4.py` | Added 1,152 format/contrast examples. |
| V5 | 8,144 | `scripts/build_v5.py` | Added 2,256 accepted Adaption Invent rows (from 2,300 requested; 44 rejected by local validation). |

## V5 generation (Adaption Labs Invent)

V5 combines V4 with Invent-generated rows that were filtered locally.

| Invent job | Purpose | Rows used |
|---|---|---:|
| `64193034-90a7-4eca-a3c4-cb40d0a7d5fb` | Format-preserving localization | 394 |
| `b4e3dfa5-856c-485b-965a-9e484fc75bbf` | Glossary/style constraints | 399 |
| `8dee31da-0f0c-4387-8ec6-2c031373059d` | Broader IFMT-style coverage | 1,463 |

Processed dataset: `e9a5d249-922e-4097-8cea-4a9241328de6`.

## Validation / quality controls

- JSONL parse + required fields (`prompt`, `completion`)
- Duplicate filtering
- Control/placeholder preservation checks in build pipeline
- Local acceptance filter for Invent rows (44 rejected from 2,300)
- Held-out evaluation suites kept separate (`test.jsonl`, `dev.jsonl`, `v3-holdout.jsonl`)

See `v5-report.json` and `provenance/` for build metadata.

## Intended use

- Fine-tuning small LMs for glossary-aware UI localization
- Studying constraint-following translation (terminology, placeholders, markup)
- Reproducing LocaleZero training/evaluation

## Limitations

- Synthetic/adapted data; not a substitute for native-speaker-reviewed production localization.
- Primary language focus is Hindi/Spanish UI strings; other languages appear in V5 broad coverage but are not the main target.
- Contains generated data; users should validate for their domain before deployment.

## License

Apache-2.0 for this dataset packaging. Upstream tool/model/data terms may also apply where relevant.
