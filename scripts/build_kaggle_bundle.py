"""Build LocaleZero-Kaggle-input.zip: everything the Kaggle notebook needs from this repo.

Layout inside the zip (extracts directly into /kaggle/working/localezero):
  scripts/run_bench_gpu.py, scripts/score_official.py, scripts/fetch_adaption.py
  data/test.jsonl, data/v3-holdout.jsonl, data/spanish.json
  adapters/IFMTBench-adapters.zip   (V3.1 + V4 adapters)
  adapters/LocaleZero-V5.zip        (only when the V5 adapter exists)
  LocaleZero-Kaggle.ipynb           (the two-part notebook itself)
  README-KAGGLE.txt
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    data = ROOT / "data"
    spanish = data / "spanish.json"
    if not spanish.exists():
        with zipfile.ZipFile(ROOT / "V3.1-input.zip") as z:
            spanish.write_bytes(z.read("spanish.json"))
        print("extracted data/spanish.json from V3.1-input.zip")

    out = ROOT / "LocaleZero-Kaggle-input.zip"
    entries: dict[str, bytes | pathlib.Path] = {
        "scripts/run_bench_gpu.py": ROOT / "scripts" / "run_bench_gpu.py",
        "scripts/score_official.py": ROOT / "scripts" / "score_official.py",
        "scripts/fetch_adaption.py": ROOT / "scripts" / "fetch_adaption.py",
        "data/test.jsonl": data / "test.jsonl",
        "data/v3-holdout.jsonl": data / "v3-holdout.jsonl",
        "data/spanish.json": data / "spanish.json",
        "adapters/IFMTBench-adapters.zip": ROOT / "IFMTBench-adapters.zip",
    }
    v5 = ROOT / "LocaleZero-V5.zip"
    if v5.exists():
        entries["adapters/LocaleZero-V5.zip"] = v5
    nb = ROOT / "notebooks" / "LocaleZero-Kaggle.ipynb"
    if nb.exists():
        entries["LocaleZero-Kaggle.ipynb"] = nb

    readme = f"""LocaleZero-2B Kaggle input bundle
=================================
Extract into /kaggle/working/localezero (LocaleZero-Kaggle.ipynb does this).

Checkpoints / adapters included:
  adapters/IFMTBench-adapters.zip
      V3.1/adapter_config.json + V3.1/adapter_model.safetensors
      V4/adapter_config.json   + V4/adapter_model.safetensors
  adapters/LocaleZero-V5.zip  {'INCLUDED' if v5.exists() else 'not included in this build (V5 not finished yet)'}
      adapter_config.json + adapter_model.safetensors at zip root

Also included:
  scripts/run_bench_gpu.py   - loads Qwen3.5-2B once, swaps LoRA adapters with forward hooks
  scripts/score_official.py  - runs Tencent's unmodified run_eval.py with Adaption judge
  scripts/fetch_adaption.py  - helper used by score_official.py
  data/test.jsonl            - 96 Hindi/Spanish regression prompts
  data/v3-holdout.jsonl      - 288 unseen-term / instruction-contrast prompts
  data/spanish.json          - 112 Spanish glossary-only IFMTBench prompts

Downloaded online in Part 1 of LocaleZero-Kaggle.ipynb into /kaggle/working/localezero/cache:
  Qwen/Qwen3.5-2B snapshot @ 15852e8c16360a2fea060d615a32b45270f8a8fc
  wheels: transformers==5.14.1 + safetensors, tokenizers, huggingface_hub, tqdm, requests, python-dotenv
  IFMTBench evaluator + data @ Hy-MT2 commit b3e25e3d3cee691e1ae5e3a52ff2ac9f06d40e0b
"""
    entries["README-KAGGLE.txt"] = readme.encode("utf-8")

    shas = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in entries.items():
            blob = src if isinstance(src, bytes) else src.read_bytes()
            z.writestr(name, blob)
            shas[name] = hashlib.sha256(blob).hexdigest()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(entries)} entries)")
    for name, sha in shas.items():
        print(f"  {sha[:12]}  {name}")
    (ROOT / "docs" / "kaggle-bundle-manifest.json").write_text(
        json.dumps({"zip": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "entries": shas}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
