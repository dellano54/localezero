# Reproduce the benchmark

Generation and local-judge scoring for the published benchmark ran on one NVIDIA RTX PRO 6000 Blackwell GPU. The 84-item pilot is sampled from the single-constraint split with seed 20261214. We report it separately from the full single- and multi-constraint splits.

Run the commands from the repository root using a Bash-compatible shell. Install a CUDA-compatible PyTorch build for your GPU before installing the Python requirements. The commands download the public model weights and Tencent evaluator.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/Tencent-Hunyuan/Hy-MT2.git vendor/Hy-MT2
git -C vendor/Hy-MT2 checkout b3e25e3d3cee691e1ae5e3a52ff2ac9f06d40e0b
hf download dme5245/localezero-2b --include '*adapter_config.json' '*adapter_model.safetensors' --local-dir runs/adapters
```

## Generate responses

```bash
python scripts/run_bench_gpu.py \
  --adapters base= V3.1=runs/adapters/v3.1 V4=runs/adapters/v4 V5=runs/adapters \
  --tasks pilot full \
  --official-dir vendor/Hy-MT2/IFMTBench/data \
  --out runs/ifmtbench
```

The runner defaults to base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. It resumes from generated response files in the output directory.

## Score responses

Install the dependencies listed by the pinned Tencent evaluator. Start the local judge in its own terminal.

```bash
python scripts/judge_server.py --model Qwen/Qwen3.5-35B-A3B --port 8877 --batch-size 16 --max-new-tokens 256
```

Once the judge is ready, run the scorer in a second terminal.

```bash
IFMTBENCH_DIR=vendor/Hy-MT2/IFMTBench LOCALEZERO_RUN_DIR=runs/ifmtbench python scripts/judge_and_score.py
```

The wrapper verifies response coverage, generates matching input IDs, then runs Tencent's evaluator against a local Qwen3.5-35B-A3B judge using greedy decoding, thinking disabled, and up to 256 new tokens. Results are saved in `runs/ifmtbench/scored_local/` and `runs/ifmtbench/official_scores_local.json`. One V4 single-constraint item was unscored in the published run.

## Rebuild the published charts

```bash
python scripts/make_benchmark_charts.py
```

This path uses the checked-in [evaluation summaries](../reports/ifmtbench/) and requires no model downloads or GPU. It writes the README plots and a square share image.
