# LocaleZero-2B

LocaleZero is a LoRA adapter for Qwen3.5-2B that localizes UI strings with a product glossary while preserving placeholders, markup, and formatting. V5 is the recommended checkpoint for Hindi and Spanish UI localization.

[Hugging Face weights](https://huggingface.co/dme5245/localezero-2b) · [Kaggle weights](https://www.kaggle.com/models/machinet5/localezero-2b) · [Training dataset](https://huggingface.co/datasets/dme5245/localezero-dataset) · [Kaggle benchmark bundle](https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input)

## IFMTBench results

![Scores for the base model and three LocaleZero adapters across pilot, single-constraint, and multi-constraint IFMTBench splits](docs/assets/benchmark-overall.png)

| Model | Pilot (84) | Single (4,506) | Multi (2,838) |
| --- | ---: | ---: | ---: |
| Base Qwen3.5-2B | 78.57 | 57.03 | 27.80 |
| LocaleZero V3.1 | 78.10 | 61.04 | 31.87 |
| LocaleZero V4 | 82.62 | 60.92* | 32.15 |
| **LocaleZero V5** | **84.05** | **67.08** | **44.42** |
| **V5 gain over base** | **+5.48** | **+10.05** | **+16.62** |

Scores are on a 100-point scale using Tencent's evaluator with a local Qwen3.5-35B-A3B judge. Generation and scoring ran on one NVIDIA RTX PRO 6000 Blackwell. Use scores for comparisons within this run. *One V4 single-constraint response was unscored.

[Single-constraint results](docs/assets/benchmark-single-breakdown.png) · [Multi-constraint results](docs/assets/benchmark-multi-breakdown.png) · [V5 gains](docs/assets/benchmark-delta.png) · [Source summaries](reports/ifmtbench/)

## Workflows

| Goal | Start here |
| --- | --- |
| Run V5 on a UI string | [Inference quickstart](docs/inference.md) |
| Rebuild the dataset or inspect each Adaption Labs run | [Training and data lineage](docs/training.md) |
| Generate, score, or plot benchmarks | [Reproduction guide](docs/evaluation.md) |
| Use a hosted notebook | [Kaggle notebook source](notebooks/LocaleZero-Kaggle.ipynb) |
| Inspect model use and dataset coverage | [Model card](submission/MODEL_CARD.md) · [Dataset card](submission/DATASET_CARD.md) |

## Repository layout

- [`data/`](data/) contains training data, held-out data, lexicons, and manifests.
- [`scripts/`](scripts/) contains the current dataset builder, generation runner, judge, scoring harness, and release utilities.
- [`reports/`](reports/) contains Adaption Labs run records and evaluation summaries.
- [`experiments/legacy/`](experiments/legacy/) and [`notebooks/archive/`](notebooks/archive/) contain earlier experiments.

The strongest evidence is for glossary-aware UI translation under the included test conditions. For deployment, validate glossary terms, placeholders, and structured output against your own strings. The judge and evaluated model share a model family.

Released under [Apache-2.0](LICENSE). Upstream terms apply to Qwen3.5 and IFMTBench. Cite via [CITATION.cff](CITATION.cff).
