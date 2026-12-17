---
license: apache-2.0
language:
  - en
  - hi
  - es
task_categories:
  - text-generation
tags:
  - localization
  - ifmtbench
  - instruction-following
  - synthetic
  - adaption
pretty_name: LocaleZero-2B training data (V1–V5)
---

# LocaleZero dataset — glossary-aware UI localization training data

**Author:** Dellano Samuel Fernandez · **Released:** 17 December 2026 · **License:** Apache-2.0 (data), subject to the terms of the generating platforms and the base-model license for derived weights.

## Dataset summary

Synthetic instruction-tuning data for **glossary-aware UI localization**: given an English source string, a company glossary and product context, translate into a target language (primarily **Hindi** and **Spanish**) while preserving HTML tags, inline code, placeholders/variables, ICU plural syntax, JSON/XML/YAML structure, layout and style instructions.

The files trace one controlled data-engineering lineage (V1 → V5, 1,280 → 8,144 rows). The final training set is `LocaleZero-v5-ifmt.jsonl` (8,144 rows) used for the recommended LocaleZero V5 LoRA adapter on `Qwen/Qwen3.5-2B`.

## Files

| File | Rows | SHA-256 | Description |
|---|---:|---|---|
| `LocaleZero-v5-ifmt.jsonl` | 8,144 | `fcc70af82a198305c9eb9c3c4ee479e391760480f7be1a3fdb4b6b760806314d` | **Final V5 training set** (V4 + 2,256 Invent rows) |
| `LocaleZero-v4-ifmt.jsonl` | 5,888 | — (see `v5-report.json`/`build_v4.py`) | V4 training set (V3 candidate + 1,152 format/contrast rows) |
| `LocaleZero-v3-candidate.jsonl` | 4,736 | `5df24fc29dd2e3f2bff93bd4e4d62d7fa2f1e92a27420e2ac95ff409e8fc2ad1` | V3/V3.1 training set (repaired V2 prompts, rebalanced instruction pairs) |
| `LocaleZero-v2.jsonl` | 4,736 | `cd402f6f14e717f48ee326952b5ecbb3b564744b1b950e095adbe21d509989d0` | V2 training set (includes a known prompt bug later fixed in V3) |
| `train.jsonl` | 1,280 | `80efa9ec36b15b8b3129c562876c3e877860b402fa8ad5cd22d891ffd0a08dfc` | V1 control training set |
| `dev.jsonl` | 32 | `8539486b2e101585dae710bb9ba156faf0240f42893c8a1d2ef10586a936de70` | Held-out dev (never trained on) |
| `test.jsonl` | 96 | `8eb7e506a6c9ae2f0b29f1fc7295b89e795eda924d75d0749922f88d9f2bb6fa` | Held-out local test (12 ambiguous words, 2 source sentences, Hindi + Spanish) |
| `v3-holdout.jsonl` | 288 | `12e27b8a40593b7f4d9058dc2a6d6adcc15ae6e12adbca3e51512c39c2ed4a92` | Held-out fresh generalization suite (6 new words × 6 contrasts × 2 languages) |
| `lexicon.tsv`, `lexicon-v2.tsv` | 40 / 72 terms | — | Author-built bilingual glossaries (senses, context triggers) |
| `spanish.json` | 112 prompts | — | IFMTBench-derived English→Spanish diagnostic slice (derived from `test_multi_constraint.jsonl`, for diagnostic only) |
| `manifest.json`, `manifest-v2.json`, `manifest-v3.json`, `v5-report.json` | — | — | Row counts, hashes, V5 rejection log and examples |

Training record examples are in each row's `prompt`/`completion` (some exports use `enhanced_prompt`/`enhanced_completion`; `scripts/build_v5.py` normalises them). Target-language distribution of V5: Hindi 3,513 · Spanish 3,414 · other 1,217.

## Construction pipeline

1. **Author templates (`build.py`, V1).** 40 ambiguous English headwords, two senses each, Hindi + Spanish, three task formats: plain translation, choose-the-sense, preserve-tags/variables, plus reversed-order and "do not translate" variants. 1,280 rows; dev/test words disjoint from training.
2. **Expansion (`build_v2.py`, V2).** Adds 3,456 rows (markup 1,440, JSON 576, prose 864, two-term 576) across 12 new sentence patterns; 32 headwords informed by an Adaption Invent pilot (`6a0b39dc-6061-49b5-93b1-986cb36990bb`, 100 Hindi rows).
3. **Repair and rebalance (`build_v3.py`, V3 candidate).** Keeps V1 (1,280), fixes the 288 V2 rows with a `You → Y` substitution bug, retains 1,728 rows across six V2 patterns, replaces 1,728 rows with 18 instruction-pair templates over 12 headwords in both senses and both languages. 4,736 rows; adds 288-prompt `v3-holdout.jsonl`.
4. **Format/contrast expansion (`build_v4.py`, V4).** Adds 1,152 rows from `lexicon.tsv` + `lexicon-v2.tsv` (72 terms; 8 action frames; JSON/layout/markup packs), asserting no exact prompt overlap with test/dev/holdout or IFMTBench sources. 5,888 rows.
5. **Broad Invent expansion (`scripts/build_v5.py`, V5).** Merges V4 (5,888) with three Adaption Invent datasets (2,300 requested → 2,256 accepted):
   - LocaleZero-v5-format (`64193034-90a7-4eca-a3c4-cb40d0a7d5fb`, 400 → 394): HTML/code tags, inline code, layout, JSON/XML/YAML.
   - LocaleZero-v5-gloss-style (`b4e3dfa5-856c-485b-965a-9e484fc75bbf`, 400 → 399): glossary disambiguation, context/background, style instructions.
   - LocaleZero-v5-ifmt-broad (`8dee31da-0f0c-4387-8ec6-2c031373059d`, 1,500 → 1,463): all seven IFMTBench constraint classes, ~25% multi-constraint, English + Chinese instructions, ≥200 Hindi-target and ≥200 Spanish-target rows.

**Filtering (V5, 49 rejected):** unbalanced HTML (10), missing placeholder (17), invalid JSON (2), missing/low Hindi script (11), missing Spanish text (1), meta/refusal (1), duplicate completion (2); plus empty/meta rows. Examples per category are in `v5-report.json`.

**Leakage control:** exact prompts are screened against `test.jsonl`, `dev.jsonl`, `v3-holdout.jsonl` and IFMTBench single/multi sources; none of the held-out files is used for training or model selection.

## Provenance and licensing

- Author-constructed templates and lexicons: authored for this project.
- LLM-generated rows: produced with **Adaption** Invent / data generation on 16 Dec 2026 under the author's Adaption account; rows were filtered, normalised and re-validated by the author's scripts.
- No personal data, no user logs, no scraped corpora. The IFMTBench-derived slices are included only for evaluation diagnostics, not as training data (V5 training rows were checked for exact overlap).
- Released under Apache-2.0. Qwen3.5-2B is Apache-2.0; verify compliance with any third-party terms before commercial use.

## Intended uses

- Training/fine-tuning and evaluating glossary-aware constrained localization models, especially Hindi/Spanish UI strings.
- Benchmarking data-filtering, leakage screening and instruction-following evaluation methodology.

**Not intended for:** production translation memories, native-speaker quality certification, legal/medical/security-critical content, or claims of official IFMTBench leaderboard results.

## Limitations

- **Synthetic and not native-speaker certified.** Generated rows can contain wrong senses, script-mixing, awkward grammar, style drift or template artifacts; rules catch only some of these.
- **Template bias.** V1–V4 are built from a small set of headwords (40 → 72) and sentence patterns; models may overfit instruction wording.
- **Language imbalance and coverage.** Hindi/Spanish dominate; "other" targets in V5 are unvalidated. Hindi gender/case agreement and Spanish dialect variation are not controlled.
- **Noise from the V2 bug** remains in `LocaleZero-v2.jsonl` (fixed only in V3 onward).
- **Diagnostic slice** `spanish.json` has ~16 distinct source passages; it checks glossary-term coverage only, not translation quality.

## Citation and attribution

- Base model: Qwen3.5-2B (Qwen Team, 2026), `https://huggingface.co/Qwen/Qwen3.5-2B`.
- Benchmark: IFMTBench (Tencent, 2026), `https://github.com/Tencent-Hunyuan/IFMTBench` / `https://huggingface.co/datasets/tencent/IFMTBench`; hard-example study at `https://aclanthology.org/2026.wmt-main.116/`.
- Platform: Adaption (Data, Invent, AutoScientist) — run/dataset IDs recorded in `docs/` and the model card.

**Dataset card author:** Dellano Samuel Fernandez (solo) · **Last updated:** 17 December 2026.
