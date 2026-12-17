# LocaleZero-2B · project checkpoint
12 December 2026 • Adaptive Intelligence Challenge • solo submission due 17 December, 23:59 IST.

Can a small model use an unfamiliar company glossary to localize the same English UI text differently when the product context changes, while preserving the tags and variable? Initial languages are Hindi and Spanish. The trial covers terminology, tags and single variables. It does not yet test arbitrary JSON, tone or character limits.

## Confirmed on Adaption
- [Dashboard](https://adaptionlabs.ai/app/dashboard). HackCulture registration confirmed by email. Keep the current account.
- Control dataset 058635d2-456f-48e2-9a85-7334d697b0e9. Adaption accepted all 1,280 raw rows. Mapped original_prompt and original_completion.
- Control training 3a1044aa-d933-43e2-908a-c013d5b7dc46 launched at 19:21 IST. First-month AutoScientist voucher active. Order total 0 credits. Both expansions zero. Tiny AutoScientist, Qwen/Qwen3.5-2B, instruction LoRA, initial recipe one epoch, rank 16, alpha 32, dropout 0, learning rate 0.00005, cosine scheduling, weight decay 0.01. Up to 3 search iterations with target preference win rate 0.70. Completed after one iteration at 19:41 IST with this recipe. AutoScientist reported 92% preference wins against the base. The export records 22 steps and final evaluation loss 0.2012.
- Invent pilot 6a0b39dc-6061-49b5-93b1-986cb36990bb. Hindi only, 100 rows requested, 10 credits quoted separately. Generation completed with 100 rows. Specification in docs/invent-pilot.txt. The pilot is separate from control training.

## Frozen comparison
Run python build.py to regenerate the synthetic control, development and test files from lexicon.tsv. Check hashes against data/manifest.json. Only train.jsonl was uploaded. Dev has 32 prompts over four words. Test has 96 prompts over twelve different words, two new template families, two target languages and two senses per item. These are authored synthetic examples, not human-certified production translations. Do not use either split for training. Filter pilot and future data against held-out words and templates before training.

Primary measure is both contexts passing in each of 48 pairs. Also report individual pass rate, term in correct tags, unchanged tokens, completeness and independent blind fluency/meaning review. The automatic surrounding-text check cannot certify translation quality. Compare the original and trained model on the same prompts and decoding, including a worked-example baseline. Report failures and both languages. Keep platform win rates separate from benchmark scores.

## Next work
1. Audit Invent examples for context, wrong senses, placeholders and natural Hindi. Use Visualize to document specific imbalances, then fix them in a second equally sized training set. Preserve the control. Compare under equivalent settings and disclose differences.
2. Evaluate base and exported adapters. Keep IFMTBench external. Its 2,838 multi-constraint prompts do not include Hindi. Report only full comparable scores as official results. Larger models and Hy-MT2 are stretch comparisons.
3. Release tested weights with instructions, dataset provenance, model card, score files and demonstration on Hugging Face and Kaggle. Verify access before irreversible HackCulture submission. Neither publication nor submission is complete.

[Challenge](https://hackculture.io/hackathons/adaptive-intelligence-challenge) • [Base model](https://huggingface.co/Qwen/Qwen3.5-2B) • [IFMTBench](https://huggingface.co/datasets/tencent/IFMTBench) • [Hard-example study](https://aclanthology.org/2026.wmt-main.116/)

