# LocaleZero release checklist — 17 December 2026

Submission deadline: **17 Dec 2026, 23:59 IST**. Everything below is the *publication* step.
The model/dataset/score/report artifacts themselves are ready; what remains is logging in to the
hosting services (I cannot log in for you) and pasting the public links.

## What is already ready

- `submission/SUBMISSION.md` — full write-up (ready to paste in the HackCulture description or link from GitHub)
- `submission/SUBMISSION_SHORT.md` — 330-word submission copy for the HackCulture text box
- `submission/MODEL_CARD.md` — ready-to-upload Hugging Face model card
- `submission/DATASET_CARD.md` — ready-to-upload Hugging Face dataset card
- `submission/official_scores_local.json` — raw official-evaluator scores (local Qwen3.5-35B-A3B judge)
- `scripts/judge_server.py`, `scripts/judge_and_score.py` — the local judge + auto-scoring scripts that produced the scores
- `release/model/localezero-2b/` — staged model repo: V5 adapter at root, `v3.1/`, `v4/`, model card, score file
- `release/dataset/localezero/` — staged dataset repo: training sets V1–V5, held-out suites, lexicons, manifests, dataset card, provenance JSONs
- `LocaleZero-Kaggle-input.zip` — Kaggle input bundle (datasets + adapters + scripts)
- Kaggle model page — public V5/V3.1/V4 PyTorch variations at `https://www.kaggle.com/models/machinet5/localezero-2b`
- `LocaleZero-Kaggle.ipynb` (packaged for Kaggle; benchmark generation/scoring actually ran on a 1× NVIDIA RTX PRO 6000 Blackwell GPU machine)
- `reports/`, `docs/` — run records, judge/output files, design and audit notes

## Step 0 — decide the names (2 minutes)

Pick and write down:

| Thing | Suggested | Yours |
|---|---|---|
| HF username | `<your-hf-username>` | ____________ |
| Model repo id | `<hf-user>/localezero-2b` | ____________ |
| Dataset repo id | `<hf-user>/localezero-dataset` | ____________ |
| GitHub remote | `git@github.com:<gh-user>/localezero.git` | ____________ |
| Kaggle dataset slug | e.g. `<kaggle-user>/localezero-kaggle-input` | ____________ |
| Kaggle notebook title | `LocaleZero — IFMTBench local judge` | ____________ |

Then replace every `TBD` / `<hf-user>` / `REPLACE_WITH_HF_REPO_ID` placeholder in `submission/*.md` and `release/*/README.md`
with the final links. (Search for `TBD`, `<hf-user>` and `REPLACE_WITH_HF_REPO_ID`.)

## Step 1 — publish the model to Hugging Face

```powershell
# 1) log in (or set $env:HF_TOKEN = "hf_..." with write scope)
hf auth login

# 2) create the repo and upload the staged folder
hf upload <hf-user>/localezero-2b release/model/localezero-2b --repo-type model

# 3) sanity check from a logged-out/incognito window:
#    https://huggingface.co/<hf-user>/localezero-2b
#    adapter_config.json, adapter_model.safetensors, v3.1/, v4/, README.md, official_scores_local.json visible
```

Apache-2.0 is declared in the model card front matter; add a `LICENSE` file to the repo root before uploading if you want the full text alongside.

## Step 2 — publish the dataset to Hugging Face

```powershell
hf upload <hf-user>/localezero-dataset release/dataset/localezero --repo-type dataset
# verify: https://huggingface.co/datasets/<hf-user>/localezero-dataset
```

## Step 3 — Kaggle

1. **Dataset:** open `LocaleZero-Kaggle-input.zip` → Kaggle → *Datasets → New Dataset* → upload the zip (or the extracted folder), set title/slug, visibility **Public**, create. If the old `dataset-metadata.json` id (`alvinajimcolins/localezero-kaggle-input`) is not your account, ignore it and create a new dataset under your own account.
2. **Notebook:** publish the Kaggle notebook package used for the workflow, *Share → Publish*, title e.g. `LocaleZero — IFMTBench offline generation + local judge`, add the input dataset and both GPU/model datasets. State clearly that benchmark generation and scoring ran on a **1× NVIDIA RTX PRO 6000 Blackwell GPU machine**; Kaggle is not the hardware description.
3. Copy the public notebook URL and dataset URL into `submission/SUBMISSION.md`.

## Step 4 — GitHub

The repo is on branch `codex/localezero` with **zero commits** and the big zips untracked. Suggested:

```powershell
# create a LICENSE file (Apache-2.0 full text) first, e.g. from https://www.apache.org/licenses/LICENSE-2.0.txt
git add .gitignore README.md LICENSE submission/ scripts/ docs/ reports/ data/lexicon.tsv data/lexicon-v2.tsv \
        data/manifest*.json data/v5-report.json data/adaption/pilot-hindi-v1.jsonl \
        build.py build_v2.py build_v3.py build_v4.py build_kaggle_notebook.py \
        scripts/judge_server.py scripts/judge_and_score.py LocaleZero-Kaggle.ipynb
# (binary .zip files can stay untracked / attached to the HF/Kaggle releases)
git commit -m "LocaleZero-2B: glossary-aware localization adapters, data, and official IFMTBench scores (local judge)"
git remote add origin <github-remote-url>
git push -u origin codex/localezero
```

Verify `README.md` links resolve from a logged-out browser.

## Step 5 — HackCulture submission

1. Open the Adaptive Intelligence Challenge submission form on HackCulture (deadline **17 Dec 2026, 23:59 IST**).
2. Title: `LocaleZero-2B — a 2B model that localizes UI text against a company glossary`
3. Participant name: **Dellano Samuel Fernandez** (solo).
4. Description: paste `submission/SUBMISSION_SHORT.md` (≈330 words; within 200–400). If there is room for links/comments, add the full `submission/SUBMISSION.md` or its GitHub/HF links.
5. Attach/link: model repo, dataset repo, Kaggle notebook, GitHub repo, score file.
6. **Before submitting**, check the Adaption dashboard usage/billing for Invent generation (training runs recorded 0 credits) so you do not misstate cost.
7. Submit and **save the confirmation** (screenshot/email).

## Step 6 — post-submission verification (logged out, incognito)

- [ ] HF model loads and adapter files are downloadable
- [ ] HF dataset files are downloadable
- [ ] Kaggle notebook is public and shows the local-judge scoring output
- [ ] GitHub repo is public and README links work
- [ ] All `TBD` placeholders in `submission/` are replaced
- [ ] HackCulture confirmation saved

## Known caveats to keep in the submission text

- Official scores come from a **local Qwen3.5-35B-A3B judge**, greedy, 256 new tokens — disclosed as internal, **not** comparable to published IFMTBench leaderboard numbers.
- One V4 single-constraint item (of 4,506) was unscored; every other row scored.
- Training data is synthetic and not native-speaker certified.
- `LocaleZero-Kaggle.ipynb` in the repo still carries the earlier online API-judge Part 3 variant; the local-judge flow actually used is `scripts/judge_server.py` + `scripts/judge_and_score.py`.
- The 84-pilot has no Hindi/Spanish target prompts; earlier 4B-judged pilot numbers (§7.5 of `SUBMISSION.md`) are a different run and judge.

## What I need from you to finish the publication myself

- Hugging Face login on this machine (`hf auth login`) **or** a write token, plus your HF username.
- GitHub remote URL (or permission to create one) and a logged-in `gh`/git credential.
- Kaggle username / notebook URL if you want the repo notebooks/links aligned.

With those, Steps 1–4 are scriptable; Step 5 (HackCulture form) stays with you.
