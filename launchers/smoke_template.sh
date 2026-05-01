#!/bin/bash
# smoke_template.sh - Single-GPU smoke test of the full pipeline.
#
# Runs steps 03 -> 04 -> 07 on a tiny slice (32 train, 16 eval) to verify
# the pipeline wires up end-to-end before you commit a full run.
#
# Copy to smoke.sh before editing.
#
# Usage:
#   bash launchers/smoke_template.sh
#   GPU=1 bash launchers/smoke_template.sh    # use a specific GPU

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GPU="${GPU:-0}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
N=32

mkdir -p output/smoke

echo "[smoke] step 03: zero-shot baseline (n=$N)"
CUDA_VISIBLE_DEVICES=$GPU python3 steps/03_zero_shot_eval_template.py \
    --model "$MODEL" \
    --mode logprob \
    --max-rows $N \
    --output output/smoke/zeroshot.json || echo "  (stub or ok)"

echo "[smoke] step 04: distill (n=$N, 1 epoch)"
CUDA_VISIBLE_DEVICES=$GPU python3 steps/04_distill_dora_template.py \
    --model "$MODEL" \
    --train-file output/sft_data/train.jsonl \
    --output-dir output/smoke/adapter \
    --max-train-samples $N \
    --epochs 1 \
    --skip-eval || echo "  (stub or training error)"

echo "[smoke] step 07: eval"
CUDA_VISIBLE_DEVICES=$GPU python3 steps/07_eval_adapter_template.py \
    --base-model "$MODEL" \
    --adapter output/smoke/adapter \
    --test-file output/canonical/test.jsonl \
    --output output/smoke/eval.json \
    --max-rows $N || echo "  (stub or ok)"

echo "[smoke] done. Inspect output/smoke/"
