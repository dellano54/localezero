"""Run Tencent's official IFMTBench evaluator with Adaption's OpenAI-compatible judge.

The Adaption API key is read into memory from the OpenCode config and passed only
through the subprocess environment; it is never printed or written to disk.

Usage:
    python scripts/score_official.py \
        --official-repo path/to/IFMTBench \
        --input-data path/to/IFMTBench/data/test_single_constraint.jsonl \
        --response runs/blackwell/generation/V5/single.jsonl \
        --output-dir runs/blackwell/scored/V5/single \
        [--judge-model qwen3.5-397b] [--skip-llm] [--workers 8]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_adaption import load_adaption_key  # noqa: E402

ADAPTION_BASE = "https://api.prod.adaptionlabs.ai/api/v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-repo", required=True, help="Path to Tencent IFMTBench checkout (contains run_eval.py)")
    ap.add_argument("--input-data", nargs="+", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--judge-model", default="qwen3.5-397b",
                    help="Adaption-hosted model ID (e.g. qwen3.5-397b, gemma-4-31b-it)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    repo = pathlib.Path(args.official_repo).resolve()
    out = pathlib.Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    input_data = [str(pathlib.Path(p).resolve()) for p in args.input_data]
    response = str(pathlib.Path(args.response).resolve())
    env = os.environ.copy()
    if not args.skip_llm:
        env["LLM_API_BASE"] = ADAPTION_BASE
        env["LLM_API_KEY"] = load_adaption_key()
        env["LLM_MODEL_NAME"] = args.judge_model
        env["EVAL_MAX_WORKERS"] = str(args.workers)
        env.pop("LLM_TEMPERATURE", None)
    cmd = [
        sys.executable, "run_eval.py",
        "--input_data", *input_data,
        "--input_response", response,
        "--output_dir", str(out),
        "--workers", str(args.workers),
    ]
    if args.skip_llm:
        cmd.append("--skip-llm")
    print("running official evaluator:", " ".join(cmd[:-1]), "(llm judge:", "off" if args.skip_llm else args.judge_model, ")")
    subprocess.check_call(cmd, cwd=repo, env=env)


if __name__ == "__main__":
    main()
