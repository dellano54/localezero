# Training on Adaption Labs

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

### V5 data generation

Adaption Labs Invent supplied 2,300 candidate rows. Local validation retained 394 format, 399 glossary/style, and 1,463 broader IFMT-style examples. The 2,256 retained examples bring V5 to 8,144 rows. See [the build report](../data/v5-report.json) and [AutoScientist records](../reports/).

V5 processed dataset ID: `e9a5d249-922e-4097-8cea-4a9241328de6`.

## Rebuild the V5 training data

From the repository root, run `python scripts/build_v5.py --out runs/rebuilt-v5.jsonl` after creating the `runs/` directory. The builder uses V4 and the included [Invent exports](../data/adaption/). The [released V5 dataset](../data/LocaleZero-v5-ifmt.jsonl) contains 8,144 rows. Earlier local builders are in [experiments/legacy](../experiments/legacy/).
