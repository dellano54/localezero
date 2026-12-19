# Release Checklist (LocaleZero-2B)

## Accounts / auth
- Hugging Face: `dme5245` (token used for upload)
- Kaggle: `machinet5` (API token used for upload)
- GitHub: `dellano54/localezero`

## Artifacts
- [x] Model adapters staged: `runs/release/huggingface/model/localezero-2b/` (V5 root, `v3.1/`, `v4/`)
- [x] Dataset staged: `runs/release/huggingface/dataset/localezero/`
- [x] Raw scores: `reports/ifmtbench/overall.json`
- [x] Model card: `submission/MODEL_CARD.md` / HF README
- [x] Dataset card: `submission/DATASET_CARD.md` / HF README
- [x] Benchmark charts: `docs/assets/*.png`
- [x] Repro scripts: `scripts/run_bench_gpu.py`, `scripts/judge_server.py`, `scripts/judge_and_score.py`

## Published
- [x] Hugging Face model: https://huggingface.co/dme5245/localezero-2b
- [x] Hugging Face dataset: https://huggingface.co/datasets/dme5245/localezero-dataset
- [x] Kaggle model: https://www.kaggle.com/models/machinet5/localezero-2b
- [x] Kaggle dataset: https://www.kaggle.com/datasets/machinet5/localezero-kaggle-input
- [x] GitHub: https://github.com/dellano54/localezero

## Remaining (manual)
- [ ] Publish Kaggle notebook (public) with visible outputs
- [ ] Submit HackCulture form (use `submission/SUBMISSION_SHORT.md`)
- [ ] Save submission confirmation screenshot/email
- [ ] Verify all links in incognito/logged-out view

## Quality gates
- [ ] No `TBD`/placeholder links in submission/model/dataset cards
- [ ] Benchmark numbers match `reports/ifmtbench/overall.json`
- [ ] Hardware wording states: 1× NVIDIA RTX PRO 6000 Blackwell GPU machine
- [ ] Judge caveat included (local judge, not leaderboard-comparable)
- [ ] License visible on HF/Kaggle/GitHub
