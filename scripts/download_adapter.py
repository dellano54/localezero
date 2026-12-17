"""Poll an AutoScientist run, download the best checkpoint and package it as a zip.

Usage:
    python scripts/download_adapter.py EXPERIMENT_ID OUTPUT.zip [REPORT.json] [--interval 30]

The credential is read into memory from ADAPTION_API_KEY or the local OpenCode
config and never printed or stored.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
import tarfile
import tempfile
import time
import zipfile

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fetch_adaption import load_adaption_key  # noqa: E402

API = "https://api.prod.adaptionlabs.ai/api/v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_id")
    ap.add_argument("output_zip")
    ap.add_argument("report", nargs="?", default=None)
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    key = load_adaption_key()
    headers = {"Authorization": f"Bearer {key}"}
    run_url = f"{API}/autoscientist/{args.experiment_id}"

    last_status = None
    while True:
        r = requests.get(run_url, headers=headers, timeout=60)
        r.raise_for_status()
        run = r.json()
        status = run.get("status")
        if status != last_status:
            print(time.strftime("%H:%M:%S"), "status:", status,
                  "iterations:", run.get("iterations_completed"),
                  "download_available:", run.get("download_available"), flush=True)
            last_status = status
        if status == "failed":
            raise SystemExit(f"AutoScientist run failed: {run.get('error')}")
        if status == "succeeded":
            break
        time.sleep(args.interval)

    if not run.get("download_available"):
        raise SystemExit("Run succeeded but download_available is false")

    download_url = f"{run_url}/download"
    print("downloading adapter archive (streaming)...", flush=True)
    with requests.get(download_url, headers=headers, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with tempfile.NamedTemporaryFile(prefix="localezero-adapter-", suffix=".tgz", delete=False) as tmp:
            tmp_path = pathlib.Path(tmp.name)
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    tmp.write(chunk)
    print(f"archive bytes: {tmp_path.stat().st_size}", flush=True)

    # Adaption streams a zstd-compressed tar even though the docs call it .tgz.
    tar_source = tmp_path
    decompressed = None
    try:
        tf = tarfile.open(tmp_path, "r:*")
    except tarfile.ReadError:
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with tmp_path.open("rb") as stream, dctx.stream_reader(stream) as reader:
            decompressed = reader.read()
        tf = tarfile.open(fileobj=io.BytesIO(decompressed), mode="r:*")

    with tf:
        extracted = []
        for member in tf.getmembers():
            if member.isfile():
                name = pathlib.PurePosixPath(member.name).name
                if name in ("adapter_config.json", "adapter_model.safetensors"):
                    extracted.append((member, name))
        names = {name for _, name in extracted}
        if names != {"adapter_config.json", "adapter_model.safetensors"}:
            listing = [m.name for m in tf.getmembers()][:60]
            raise SystemExit(f"Expected root adapter files, found {sorted(names)}; archive listing: {listing}")

        out = pathlib.Path(args.output_zip)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for member, name in extracted:
                data = tf.extractfile(member).read()
                zf.writestr(name, data)

    config = json.loads(zipfile.ZipFile(out).read("adapter_config.json"))
    print("adapter config:", json.dumps({k: config.get(k) for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path")}, ensure_ascii=False), flush=True)
    print("wrote", out, "bytes:", out.stat().st_size, flush=True)

    if args.report:
        rp = pathlib.Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", rp, flush=True)

    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
