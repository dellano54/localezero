#!/usr/bin/env python3
"""Stage upload-ready Hugging Face model + dataset folders under runs/release/."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT / "runs" / "release" / "huggingface"
SUB = ROOT / "submission"
DATA = ROOT / "data"

MODEL_EXPECTED = {
    "LocaleZero-V5.zip": "3da1a4e4ec3003ac854ec8c4e6c2b29b88e2e4b366b674d2fdc01876773d1697",
    "LocaleZero-V3.1.zip": "b94dd1b55833e89aced1f2692edb9b831993ea364c04b016a8cf3d9a0339b42f",
    "LocaleZero-V4.zip": "1fc3599be72664d9876bdaa5a0ff0b88aaeaffa0765d6047dadd6816851e87b3",
}

DATASET_FILES = [
    ("LocaleZero-v5-ifmt.jsonl", 8144),
    ("LocaleZero-v4-ifmt.jsonl", 5888),
    ("LocaleZero-v3-candidate.jsonl", 4736),
    ("LocaleZero-v2.jsonl", 4736),
    ("train.jsonl", 1280),
    ("dev.jsonl", 32),
    ("test.jsonl", 96),
    ("v3-holdout.jsonl", 288),
]

DATASET_MISC = [
    "spanish.json",
    "lexicon.tsv",
    "lexicon-v2.tsv",
    "manifest.json",
    "manifest-v2.json",
    "manifest-v3.json",
    "v5-report.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    model_dir = REL / "model" / "localezero-2b"
    dataset_dir = REL / "dataset" / "localezero"
    for name, expected in MODEL_EXPECTED.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"{name} does not match the released archive checksum")
    model_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # --- model repo: V5 at root, V3.1 and V4 in subfolders ---
    for zname, target in [
        ("LocaleZero-V5.zip", model_dir),
        ("LocaleZero-V3.1.zip", model_dir / "v3.1"),
        ("LocaleZero-V4.zip", model_dir / "v4"),
    ]:
        zpath = ROOT / zname
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
        for need in ("adapter_config.json", "adapter_model.safetensors"):
            assert (target / need).exists(), f"missing {need} in {zname}"
    model_card = (SUB / "MODEL_CARD.md").read_text(encoding="utf-8")
    (model_dir / "README.md").write_text(model_card.replace("../docs/assets/", "assets/"), encoding="utf-8")
    shutil.copy2(ROOT / "reports" / "ifmtbench" / "overall.json", model_dir / "official_scores_local.json")
    assets = model_dir / "assets"
    assets.mkdir(exist_ok=True)
    for chart in (ROOT / "docs" / "assets").glob("benchmark-*.png"):
        shutil.copy2(chart, assets / chart.name)

    # --- dataset repo ---
    rows_report = {}
    for name, expected in DATASET_FILES:
        src = DATA / name
        assert src.exists(), f"missing {name}"
        n = count_rows(src)
        assert n == expected, f"{name}: {n} rows != expected {expected}"
        shutil.copy2(src, dataset_dir / name)
        rows_report[name] = {"rows": n, "sha256": sha256(src)}
    for name in DATASET_MISC:
        src = DATA / name
        if not src.exists():
            src = ROOT / name
        assert src.exists(), f"missing {name}"
        shutil.copy2(src, dataset_dir / name)
    shutil.copy2(SUB / "DATASET_CARD.md", dataset_dir / "README.md")

    # --- provenance (run records) ---
    prov = dataset_dir / "provenance"
    prov.mkdir(exist_ok=True)
    for src in [
        ROOT / "reports" / "v31" / "autoscientist.json",
        ROOT / "reports" / "v4" / "autoscientist.json",
        ROOT / "reports" / "v5" / "autoscientist.json",
        ROOT / "reports" / "v5" / "launch.json",
    ]:
        shutil.copy2(src, prov / f"{src.parent.name}-{src.name}")
    (prov / "verification.json").write_text(
        json.dumps(
            {
                "staged_on": "2026-12-17",
                "dataset_rows": rows_report,
                "model_zips": MODEL_EXPECTED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("model ->", model_dir)
    for p in sorted(model_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(model_dir)}  {p.stat().st_size} B")
    print("dataset ->", dataset_dir)
    for p in sorted(dataset_dir.glob("*")):
        if p.is_file():
            print(f"  {p.name}  {p.stat().st_size} B")
    print("provenance ->", [p.name for p in sorted(prov.glob('*'))])


if __name__ == "__main__":
    main()
