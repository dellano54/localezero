**LocaleZero-2B — a 2B model that localizes UI text against a company glossary**

*Dellano Samuel Fernandez (solo) · Adaptive Intelligence Challenge · 17 December 2026*

UI localization fails for reasons fluency cannot fix: the same English term needs different translations in different screens, and tags, variables and keys must survive untouched. LocaleZero teaches Qwen/Qwen3.5-2B this skill through small LoRA adapters trained with Adaption AutoScientist, and tests it with Tencent's unmodified IFMTBench evaluator.

**Improvement over baseline.** Under a disclosed local Qwen3.5-35B-A3B judge (greedy decoding and 256 new tokens; not the leaderboard judge), the recommended V5 adapter scores **67.08** on the full official single-constraint split (4,506 items) against 57.03 for the base model (+10.05 points), **44.42** on multi-constraint (2,838 items) against 27.80 (+16.64), and **84.05** on the 84-prompt pilot against 78.57 (+5.48). V4 gains +4.35 on multi, and V3.1 gains +4.01 on single.

**Dataset quality.** I built a 72-term bilingual glossary engine with twin context pairs, action frames, reversed-order checks and JSON/layout/markup packs; kept frozen test/dev/holdout suites out of training; fixed a documented prompt-corruption bug; and screened V5's 8,144 rows for placeholders, markup balance, script and overlap.

**Real-world applicability.** The task mirrors production UI localization: pick the glossary sense that fits the screen context while preserving HTML tags, placeholders, variables, ICU syntax and structured-data keys, for Hindi and Spanish UI strings.

**How I used Adaption.** Five datasets uploaded to Data (1,280 → 8,144 rows), six AutoScientist runs (including a diagnosed under-trained failure, V3, repaired by V3.1), four Invent generations (a Hindi pilot plus format, gloss/style and broad IFMT datasets), and a verified shared recipe (LoRA r=16, α=32, 3 epochs, lr 1e-4, 63 steps). Training recorded 0 credits on the voucher.

**Open release.** All LoRA adapters (V5 recommended; V3.1/V4 ablations), training data with provenance and hashes, scripts, judge server, notebook, raw score file, model/dataset cards, and public Kaggle model variations: https://www.kaggle.com/models/machinet5/localezero-2b

**Hardware.** Policy generation and local-judge scoring were run on a 1× NVIDIA RTX PRO 6000 Blackwell GPU machine.

**Caveats.** Training data is synthetic and not native-speaker-certified; scores come from a local judge and are not comparable to published IFMTBench leaderboard numbers; one V4 single-constraint item (of 4,506) was unscored.
