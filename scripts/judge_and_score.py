#!/usr/bin/env python3
"""Self-contained: start local Qwen3.5-35B-A3B judge (background) + run official IFMTBench scoring."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


KAGGLE_ROOT = Path("/kaggle/working/localezero")
BASE = KAGGLE_ROOT if KAGGLE_ROOT.is_dir() else Path(__file__).resolve().parents[1]
OFFICIAL = Path(os.environ.get("IFMTBENCH_DIR", BASE / "IFMTBench")).resolve()
RUN_OUT = Path(os.environ.get("LOCALEZERO_RUN_DIR", BASE / "runs" / "kaggle")).resolve()
JUDGE_MODEL = "/kaggle/input/models/qwen-lm/qwen-3-5/transformers/qwen3.5-35b-a3b/1"
JUDGE_PORT = 8877
JUDGE_LOG = RUN_OUT / "judge_server.log"
HEALTH_URL = f"http://127.0.0.1:{JUDGE_PORT}/health"
BASE_URL = f"http://127.0.0.1:{JUDGE_PORT}/v1"


def make_hashed_inputs(src: Path, dst: Path) -> None:
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            r = dict(r)
            r["md5"] = hashlib.sha256(r["input"].encode()).hexdigest()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def server_up() -> bool:
    try:
        return requests.get(HEALTH_URL, timeout=2).status_code == 200
    except Exception:
        return False


def ensure_hashed_inputs() -> None:
    RUN_OUT.mkdir(parents=True, exist_ok=True)
    single_src = OFFICIAL / "data" / "test_single_constraint.jsonl"
    multi_src = OFFICIAL / "data" / "test_multi_constraint.jsonl"
    if not single_src.exists() or not multi_src.exists():
        raise SystemExit(f"Missing official inputs under {OFFICIAL / 'data'}")
    make_hashed_inputs(single_src, RUN_OUT / "inputs_hashed_single.jsonl")
    make_hashed_inputs(multi_src, RUN_OUT / "inputs_hashed_multi.jsonl")
    print("wrote hashed inputs in", RUN_OUT)


def start_judge_server() -> None:
    if server_up():
        print("judge server already running at", BASE_URL)
        return
    judge_py = BASE / "scripts" / "judge_server.py"
    if not judge_py.exists():
        raise SystemExit(
            f"Missing {judge_py}. Create it first (Cell 1a from the Part 3 guide), "
            "or add that script before running this."
        )
    cmd = [
        sys.executable,
        str(judge_py),
        "--model",
        JUDGE_MODEL,
        "--port",
        str(JUDGE_PORT),
        "--batch-size",
        "16",
        "--max-new-tokens",
        "256",
    ]
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    JUDGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    logf = open(JUDGE_LOG, "w", encoding="utf-8")
    p = subprocess.Popen(
        cmd,
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print("started judge server pid", p.pid, "->", JUDGE_LOG)


def wait_for_health(timeout_s: int = 60 * 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if server_up():
            print("judge server ready:", BASE_URL)
            return
        time.sleep(2)
    raise SystemExit(f"Judge server not healthy after {timeout_s}s. Check log: {JUDGE_LOG}")


def md5_set(path: Path) -> set[str]:
    s: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s.add(json.loads(line)["md5"])
    return s


def check_match(input_path: Path, resp_path: Path) -> None:
    a, b = md5_set(input_path), md5_set(resp_path)
    if a != b:
        missing = len(a - b)
        extra = len(b - a)
        raise SystemExit(
            f"md5 mismatch: {input_path} vs {resp_path} (missing={missing}, extra={extra})"
        )


def run_scoring() -> list[dict]:
    env = os.environ.copy()
    env.update(
        {
            "LLM_API_BASE": BASE_URL,
            "LLM_API_KEY": "local",
            "LLM_MODEL_NAME": "Qwen3.5-35B-A3B",
            "LLM_TEMPERATURE": "0.0",
            "LLM_TOP_P": "0.6",
            "LLM_MAX_TOKENS": "256",
            "EVAL_MAX_WORKERS": "16",
            "EVAL_MAX_RETRIES": "3",
            "EVAL_REQUEST_TIMEOUT": "900",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    gen_root = RUN_OUT / "generation"
    if not gen_root.exists():
        raise SystemExit(f"Missing generation dir: {gen_root} (run Part 2 first)")
    labels = [l for l in ("base", "V3.1", "V4", "V5") if (gen_root / l).exists()]
    if not labels:
        raise SystemExit(f"No label dirs found under {gen_root}")
    scored_root = RUN_OUT / "scored_local"
    scored_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for label in labels:
        gen = gen_root / label
        jobs: list[tuple[str, list[str], Path]] = []
        pilot_resp = gen / "pilot.jsonl"
        pilot_in = RUN_OUT / "inputs_pilot.jsonl"
        if pilot_resp.exists() and pilot_in.exists():
            jobs.append(("pilot", [str(pilot_in)], pilot_resp))
        single_resp = gen / "single.jsonl"
        if single_resp.exists():
            jobs.append(("single", [str(RUN_OUT / "inputs_hashed_single.jsonl")], single_resp))
        multi_resp = gen / "multi.jsonl"
        if multi_resp.exists():
            jobs.append(("multi", [str(RUN_OUT / "inputs_hashed_multi.jsonl")], multi_resp))
        for split, inputs, resp in jobs:
            check_match(Path(inputs[0]), resp)
            out = scored_root / label / split
            out.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(OFFICIAL / "run_eval.py"),
                "--input_data",
                *inputs,
                "--input_response",
                str(resp),
                "--output_dir",
                str(out),
                "--workers",
                "16",
            ]
            print(f"\n>>> scoring {label}/{split}")
            subprocess.check_call(cmd, cwd=str(OFFICIAL), env=env)
            summary_path = out / "eval_summary.json"
            if summary_path.exists():
                s = json.loads(summary_path.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "model": label,
                        "split": split,
                        "items": s.get("total_items"),
                        "scored": s.get("scored_items"),
                        "overall_avg": s.get("overall_avg"),
                    }
                )
                print(f"{label}/{split}: {s.get('scored_items')}/{s.get('total_items')} overall={s.get('overall_avg')}")
    out_json = RUN_OUT / "official_scores_local.json"
    out_json.write_text(
        json.dumps({"judge": "Qwen3.5-35B-A3B (local)", "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved", out_json)
    for r in rows:
        print(r)
    return rows


def main() -> None:
    if not (BASE / "scripts" / "judge_server.py").exists():
        raise SystemExit(
            "Missing scripts/judge_server.py\n"
            "Run the Part 3 Cell 1a (write judge_server.py) first, then re-run this script."
        )
    ensure_hashed_inputs()
    start_judge_server()
    wait_for_health(timeout_s=60 * 30)
    run_scoring()
    print("DONE.")


if __name__ == "__main__":
    main()
