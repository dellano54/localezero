"""Unified LocaleZero benchmark runner for a CUDA GPU (e.g. RTX PRO 6000 Blackwell).

Loads Qwen3.5-2B once and switches LoRA adapters with forward hooks (same maths as
the verified Colab notebooks), then generates outputs for:

  local     96 Hindi/Spanish regression prompts           (data/test.jsonl / zip)
  fresh     288 unseen-term / instruction-contrast prompts (data/v3-holdout.jsonl / zip)
  external  112 Spanish glossary-only IFMTBench prompts    (spanish.json / zip)
  pilot     84-prompt IFMTBench single-constraint pilot    (official evaluator input)
  full      full IFMTBench single (4,506) + multi (2,838)  (official evaluator input)

Outputs are written under --out so runs are resumable.  Official scoring is done
afterwards with Tencent's run_eval.py (see README / scripts/score_official.py).

Examples
--------
# Local tests + pilot for base, V3.1, V4, V5
python scripts/run_bench_gpu.py --out runs/blackwell \
  --adapters base= V3.1=IFMTBench-adapters.zip V4=IFMTBench-adapters.zip V5=LocaleZero-V5.zip \
  --tasks local fresh external pilot

# Full official benchmark (single + multi) for every adapter
python scripts/run_bench_gpu.py --out runs/blackwell \
  --adapters base= V3.1=IFMTBench-adapters.zip V4=IFMTBench-adapters.zip V5=LocaleZero-V5.zip \
  --tasks full
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import pathlib
import random
import re
import sys
import time
import unicodedata
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_REPO = "Qwen/Qwen3.5-2B"
DEFAULT_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"


# ----------------------------------------------------------------------------- data
def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_local_data(data_dir: pathlib.Path, zip_path: pathlib.Path) -> dict:
    """Return test/fresh/external rows, preferring loose files in data_dir."""
    def maybe(name, fallback):
        p = data_dir / name
        if p.exists():
            return fallback(p) if callable(fallback) and p.suffix == ".json" else load_jsonl(p)
        return None

    test = maybe("test.jsonl", None)
    fresh = maybe("v3-holdout.jsonl", None)
    spanish = None
    p = data_dir / "spanish.json"
    if p.exists():
        spanish = json.loads(p.read_text(encoding="utf-8"))
    if zip_path.exists() and (test is None or fresh is None or spanish is None):
        z = zipfile.ZipFile(zip_path)
        if test is None:
            test = [json.loads(l) for l in z.read("test.jsonl").decode("utf-8").splitlines() if l.strip()]
        if fresh is None:
            fresh = [json.loads(l) for l in z.read("fresh.jsonl").decode("utf-8").splitlines() if l.strip()]
        if spanish is None:
            spanish = json.loads(z.read("spanish.json"))
    if test is None or fresh is None or spanish is None:
        raise SystemExit(f"Could not locate local eval data (need test.jsonl, v3-holdout.jsonl, spanish.json) in {data_dir} or {zip_path}")
    return {"test": test, "fresh": fresh, "spanish": spanish}


def load_official(official_dir: pathlib.Path | None) -> dict:
    if official_dir is None or not (official_dir / "test_single_constraint.jsonl").exists():
        return {}
    single = load_jsonl(official_dir / "test_single_constraint.jsonl")
    multi = load_jsonl(official_dir / "test_multi_constraint.jsonl")
    return {"single": single, "multi": multi}


def build_pilot(single: list[dict]) -> list[dict]:
    """Reproduce the 84-prompt pilot (12 unique sources per label, seed 20261214)."""
    groups: dict[tuple, dict] = {}
    for row in single:
        groups.setdefault(tuple(row["class"]), {}).setdefault(row["origin_text"], row)
    rng = random.Random(20261214)
    items = [row for group in groups.values() for row in rng.sample(list(group.values()), min(12, len(group)))]
    items = [dict(x, original_md5=x["md5"], md5=hashlib.sha256(x["input"].encode()).hexdigest()) for x in items]
    return items


# ----------------------------------------------------------------------------- adapters
class Adapter:
    def __init__(self, label: str, cfg: dict | None = None, weights: dict | None = None):
        self.label = label
        self.cfg = cfg
        self.weights = weights


def read_adapter(label: str, spec: str) -> Adapter:
    """spec: '' / 'base' for base model; else path to directory or zip.

    A zip may hold adapter_config.json at the root (LocaleZero-V5.zip) or under
    '<label>/' (IFMTBench-adapters.zip, V3.1-input.zip).
    """
    from safetensors.torch import load as load_safetensors

    spec = spec.strip()
    if label == "base" or spec in ("", "base", "none"):
        return Adapter(label)
    path = pathlib.Path(spec)
    if not path.is_absolute():
        cand = ROOT / path
        if cand.exists():
            path = cand
    if not path.exists():
        raise SystemExit(f"adapter path not found for {label}: {spec}")

    def parse(cfg_bytes: bytes, weights_bytes: bytes, where: str):
        cfg = json.loads(cfg_bytes)
        weights = load_safetensors(weights_bytes)
        if len(weights) != 192:
            raise SystemExit(f"{label} ({where}): expected 192 LoRA tensors, got {len(weights)}")
        return Adapter(label, cfg, weights)

    if path.is_dir():
        return parse((path / "adapter_config.json").read_bytes(), (path / "adapter_model.safetensors").read_bytes(), str(path))
    z = zipfile.ZipFile(path)
    names = z.namelist()
    for prefix in (f"{label}/", "adapter/"):
        if f"{prefix}adapter_config.json" in names:
            return parse(z.read(f"{prefix}adapter_config.json"), z.read(f"{prefix}adapter_model.safetensors"), str(path))
    if "adapter_config.json" in names:
        return parse(z.read("adapter_config.json"), z.read("adapter_model.safetensors"), str(path))
    raise SystemExit(f"{label}: no adapter files found inside {path} (entries: {names[:8]}); pass the right zip or '<zip>' per label")


# ----------------------------------------------------------------------------- scoring
def score_local(r: dict, out: str) -> dict:
    norm = lambda s: unicodedata.normalize("NFC", s.strip())
    out = norm(out)
    target = norm(r["target"])
    other = norm(r["other"])
    tag = r["tag"]
    exact = f"<{tag}>{target}</{tag}>"
    tags = re.findall(r"<[^<>]*>", out)
    tokens = re.findall(r"\{[^{}]*\}", out)
    body = out.replace(exact, "").replace(r["var"], "")
    correct = exact in out and other not in out.replace(exact, "") and out.count(exact) == 1
    intact = tags == [f"<{tag}>", f"</{tag}>"] and tokens == [r["var"]] and out.count("{") == out.count("}") == 1 and out.count("<") == out.count(">") == 2
    full = bool(re.search("[ऀ-ॿ]" if r["lang"] == "Hindi" else "[a-zA-Záéíóúñ]", body)) and "\n" not in out
    return dict(term_inside_tag=correct, structure=intact, has_surrounding_text=full, passes=correct and intact and full, reference_exact=out == norm(r["completion"]))


def score_external(r: dict, out: str) -> dict:
    normal = lambda s: unicodedata.normalize("NFC", s).casefold()
    o = normal(out)
    missing = [s for s in r["terms"] if normal(s) not in o]
    return dict(all_terms=not missing, missing=missing, count=len(r["terms"]))


def to_official_records(items: list[dict], outputs: list[str], at_limits: list[bool]) -> list[dict]:
    recs = []
    for r, out, cap in zip(items, outputs, at_limits):
        rec = dict(md5=r["md5"], response=out, at_limit=cap)
        if "instruction_lang" in r:
            rec["instruction_lang"] = r["instruction_lang"]
        recs.append(rec)
    return recs


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/blackwell")
    ap.add_argument("--adapters", nargs="+", default=["base=", "V3.1=IFMTBench-adapters.zip", "V4=IFMTBench-adapters.zip"],
                    help="label=adapter_path (zip or directory), or label= for the base model")
    ap.add_argument("--tasks", nargs="+", default=["local", "fresh", "external", "pilot"],
                    choices=["local", "fresh", "external", "pilot", "full"])
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--v31-zip", default=str(ROOT / "V3.1-input.zip"))
    ap.add_argument("--official-dir", default="",
                    help="Directory containing test_single_constraint.jsonl / test_multi_constraint.jsonl")
    ap.add_argument("--batch-size", type=int, default=8, help="local/fresh/external/pilot batch size")
    ap.add_argument("--full-batch-size", type=int, default=4, help="official full-split batch size")
    ap.add_argument("--full-limit", type=int, default=0, help="debug: cap rows per official split")
    ap.add_argument("--official-dir-default", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out_root = pathlib.Path(args.out)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    gen_dir = out_root / "generation"
    gen_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available on this machine; check nvidia-smi / PyTorch build (Blackwell needs a CUDA 12.8+ build).")
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else device)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} · {props.total_memory / 1024**3:.1f} GiB")

    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    model_path = pathlib.Path(args.model)
    is_local = model_path.exists()
    load_kwargs = dict(local_files_only=is_local)
    if not is_local:
        load_kwargs["revision"] = args.revision
    tok = AutoTokenizer.from_pretrained(str(model_path) if is_local else args.model, padding_side="left", **load_kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path) if is_local else args.model, dtype=dtype, **load_kwargs
    ).eval().to(device)
    print("loaded", "local snapshot " + str(model_path) if is_local else args.model, dtype)

    handles: list = []

    def select(ad: Adapter) -> None:
        while handles:
            handles.pop().remove()
        if ad.weights is None:
            return
        cfg, weights = ad.cfg, dict(ad.weights)
        assert cfg["bias"] == "none" and not cfg.get("use_dora") and not cfg.get("use_rslora")

        def hook(a, b, scale):
            def add(m, inputs, out):
                return out + (((inputs[0].float() @ a.T) @ b.T) * scale).to(out.dtype)
            return add

        for k in list(weights):
            if not k.endswith(".lora_A.weight"):
                continue
            path = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            m = model.get_submodule(path)
            a = weights.pop(k).float().to(device)
            b = weights.pop(k.replace(".lora_A.", ".lora_B.")).float().to(device)
            assert (b.shape[0], a.shape[1]) == tuple(m.weight.shape) and a.shape[0] == b.shape[1] == cfg["r"]
            handles.append(m.register_forward_hook(hook(a, b, cfg["lora_alpha"] / cfg["r"])))
        assert not weights and len(handles) == 96

    @torch.inference_mode()
    def generate(group: list[dict], limit: int):
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for r in group]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**batch, do_sample=False, max_new_tokens=limit, use_cache=True, pad_token_id=tok.pad_token_id)
        seq = gen[:, batch.input_ids.shape[1]:]
        return tok.batch_decode(seq, skip_special_tokens=True), [
            len(s) == limit and tok.eos_token_id not in s.tolist() and tok.pad_token_id not in s.tolist() for s in seq
        ]

    def save_summary():
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Load every adapter eagerly so a wrong path fails before generation starts.
    adapters: dict[str, Adapter] = {}
    for spec in args.adapters:
        if "=" not in spec:
            raise SystemExit(f"--adapters entries must be label=path (got {spec!r})")
        label, path = spec.split("=", 1)
        adapters[label.strip()] = read_adapter(label.strip(), path)
    labels = list(adapters)

    data_dir = pathlib.Path(args.data_dir)
    v31_zip = pathlib.Path(args.v31_zip)
    local = load_local_data(data_dir, v31_zip)
    official_dir = pathlib.Path(args.official_dir) if args.official_dir else None
    official = load_official(official_dir) if args.official_dir else {}
    if ("pilot" in args.tasks or "full" in args.tasks) and not official:
        raise SystemExit("Official tasks need --official-dir pointing at a checkout of IFMTBench/data")

    # ---------------- local 96 / fresh 288 / external 112 / pilot 84
    for task in ["local", "fresh", "external", "pilot"]:
        if task not in args.tasks:
            continue
        if task == "local":
            items = local["test"]
            max_new = 96
        elif task == "fresh":
            items = local["fresh"]
            max_new = 96
        elif task == "external":
            items = sorted(local["spanish"], key=lambda r: len(r["prompt"]))
            max_new = 768
        else:
            if not official:
                continue
            items = build_pilot(official["single"])
            existing = ROOT / "IFMTBench-results.zip"
            if existing.exists():
                try:
                    z = zipfile.ZipFile(existing)
                    old_md5 = {json.loads(l)["md5"] for l in z.read("inputs.jsonl").decode("utf-8").splitlines() if l.strip()}
                    assert old_md5 == {x["md5"] for x in items}, "pilot selection differs from the published 84-prompt pilot"
                except KeyError:
                    pass
            max_new = 4096
            (out_root / "inputs_pilot.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8"
            )
        bs = args.batch_size if task != "external" else min(args.batch_size, 4)
        summary.setdefault(task, {})
        for label in labels:
            ad = adapters[label]
            if task == "pilot":
                d = gen_dir / label
                d.mkdir(parents=True, exist_ok=True)
                path = d / "pilot.jsonl"
                expected = {x["md5"] for x in items}
                done = {}
                if path.exists():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            rec = json.loads(line)
                            done[rec["md5"]] = rec
                pending = [x for x in items if x["md5"] not in done]
                if pending or len(done) < len(items):
                    select(ad)
                    ordered = sorted(pending, key=lambda r: len(r["input"]))
                    with path.open("a", encoding="utf-8") as stream:
                        for i in tqdm(range(0, len(ordered), bs), desc=f"pilot {label}"):
                            group = ordered[i:i + bs]
                            answers, caps = generate([{"prompt": r["input"]} for r in group], max_new)
                            for rec in to_official_records(group, answers, caps):
                                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stream.flush()
                got = {json.loads(l)["md5"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
                assert got == expected, f"{label} pilot response count {len(got)} != {len(expected)}"
                summary["pilot"].setdefault(label, {})["responses"] = len(got)
                summary["pilot"][label]["path"] = str(path)
                print(f"[pilot] {label}: {len(got)} responses -> {path}")
                save_summary()
                continue

            detail_path = gen_dir / f"{task}_{label}.json"
            if detail_path.exists():
                done = {(r["id"], r.get("prompt_sha256")) for r in json.loads(detail_path.read_text(encoding="utf-8"))}
            else:
                done = set()

            def key_of(r):
                return (r["id"] if "id" in r else hashlib.sha256(r["prompt"].encode()).hexdigest(), hashlib.sha256(r["prompt"].encode()).hexdigest())

            pending = [r for r in items if key_of(r) not in done]
            detail = json.loads(detail_path.read_text(encoding="utf-8")) if detail_path.exists() else []
            if pending:
                select(ad)
                for i in tqdm(range(0, len(pending), bs), desc=f"{task} {label}"):
                    group = pending[i:i + bs]
                    answers, caps = generate(group, max_new)
                    for r, out, cap in zip(group, answers, caps):
                        rec = dict(prompt_sha256=hashlib.sha256(r["prompt"].encode()).hexdigest(), id=r["id"], output=out, at_limit=cap)
                        if task == "external":
                            rec.update(score_external(r, out))
                        else:
                            rec.update(score_local(r, out), lang=r["lang"], pair=r["pair"])
                            patterns = ["पसंद", "साइडबार"] if r["lang"] == "Hindi" else ["favorit", "lateral"]
                            rec["action_cue"] = None if task == "fresh" else patterns[int("sidebar" in r["source"])] in out.lower()
                        detail.append(rec)
                    detail_path.write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf-8")
            by_id = {r["id"]: r for r in detail}
            assert all(key_of(r)[0] in by_id for r in items), f"{task} {label}: missing predictions"
            if task == "local":
                preds = [by_id[r["id"]] for r in items]
                groups = collections.defaultdict(list)
                for p in preds:
                    groups[p["pair"]].append(p["passes"])
                assert len(groups) == 48 and all(len(x) == 2 for x in groups.values())
                summary[task][label] = dict(
                    pairs_48=sum(map(all, groups.values())), passed_96=sum(x["passes"] for x in preds),
                    Hindi_48=sum(x["passes"] for x in preds if x["lang"] == "Hindi"),
                    Spanish_48=sum(x["passes"] for x in preds if x["lang"] == "Spanish"),
                    passes_with_action_cue=sum(x["passes"] and x["action_cue"] for x in preds),
                    exact_reference=sum(x["reference_exact"] for x in preds), at_limit=sum(x["at_limit"] for x in preds),
                )
            elif task == "fresh":
                preds = [by_id[r["id"]] for r in items]
                senses, actions = collections.defaultdict(list), collections.defaultdict(list)
                for r, p in zip(items, preds):
                    senses[r["pair"]].append(p["passes"])
                    actions[r["action_pair"]].append(p["output"].strip())
                assert len(actions) == len(senses) == 144 and all(len(g) == 2 for g in [*actions.values(), *senses.values()])
                summary[task][label] = dict(
                    passed_288=sum(x["passes"] for x in preds), pairs_144=sum(map(all, senses.values())),
                    unchanged_despite_action_change=sum(a == b for a, b in actions.values()),
                    exact=sum(x["reference_exact"] for x in preds), at_limit=sum(x["at_limit"] for x in preds),
                )
            else:
                preds = [by_id[r["id"]] for r in items]
                summary[task][label] = dict(
                    all_terms_112=sum(r["all_terms"] for r in preds),
                    terms_found=sum(r["count"] - len(r["missing"]) for r in preds),
                    total_terms=sum(r["count"] for r in preds), at_limit=sum(r["at_limit"] for r in preds),
                )
            print(f"[{task}] {label}: {summary[task][label]}")
            save_summary()

    # ---------------- full official split
    if "full" in args.tasks:
        bs = args.full_batch_size
        for split in ("single", "multi"):
            rows = official.get(split, [])
            if args.full_limit:
                rows = rows[:args.full_limit]
            items = [dict(x, original_md5=x["md5"], md5=hashlib.sha256(x["input"].encode()).hexdigest()) for x in rows]
            for label in labels:
                ad = adapters[label]
                d = gen_dir / label
                d.mkdir(parents=True, exist_ok=True)
                path = d / f"{split}.jsonl"
                done = {}
                if path.exists():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            rec = json.loads(line)
                            done[rec["md5"]] = rec
                pending = [x for x in items if x["md5"] not in done]
                if pending:
                    select(ad)
                    ordered = sorted(pending, key=lambda r: len(r["input"]))
                    with path.open("a", encoding="utf-8") as stream:
                        for i in tqdm(range(0, len(ordered), bs), desc=f"{split} {label}"):
                            group = ordered[i:i + bs]
                            answers, caps = generate([{"prompt": r["input"]} for r in group], 4096)
                            for rec in to_official_records(group, answers, caps):
                                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stream.flush()
                got = {json.loads(l)["md5"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
                missing = len({x["md5"] for x in items} - got)
                summary.setdefault("full", {}).setdefault(label, {})[split] = dict(total=len(items), generated=len(got), missing=missing, path=str(path))
                print(f"[full:{split}] {label}: {len(got)}/{len(items)} responses -> {path}")
                save_summary()

    save_summary()
    print("\nSummary written to", summary_path)


if __name__ == "__main__":
    main()
