#!/bin/bash
# run_4gpu_template.sh - Fan one student model per GPU across 4 GPUs.
#
# Pattern adapted from labeler_slm/experiments/06f_distill_4gpu.sh.
# Copy to run_4gpu.sh and edit the LANES array for your sweep.
#
# Each lane is "gpu|model|kl_weight|tag".
#
# Modes:
#   SMOKE=1   32 train rows, 1 epoch, ~5-8 min/GPU. Run this FIRST.
#   (full)    full train.jsonl, --epochs $EPOCHS (default 3).
#
# Usage:
#   SMOKE=1 bash launchers/run_4gpu_template.sh   # MUST run first
#   bash launchers/run_4gpu_template.sh           # full grid
#   DRY_RUN=1 bash launchers/run_4gpu_template.sh
#   SKIP_GPU2=1 SKIP_GPU3=1 bash launchers/run_4gpu_template.sh
#   CLEAN_GPU=1 bash launchers/run_4gpu_template.sh    # auto-kill ghost python

set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ----------------------------------------------------------------------------
# EDIT_ME
# ----------------------------------------------------------------------------
LANES=(
    "0|Qwen/Qwen3-4B-Instruct-2507|0.5|qwen3_4b_kl"
    "1|Qwen/Qwen3.5-4B|0.5|qwen35_4b_kl"
    "2|Qwen/Qwen3-8B|0.5|qwen3_8b_kl"
    "3|Qwen/Qwen3.5-9B|0.5|qwen35_9b_kl"
)
TRAIN_FILE="output/sft_data/train.jsonl"
DISTILL_SCRIPT="steps/04_distill_dora_template.py"  # rename after you customize step 04
# ----------------------------------------------------------------------------

SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
EPOCHS="${EPOCHS:-3}"
KL_TEMP="${KL_TEMP:-2.0}"
SKIP_GPU0="${SKIP_GPU0:-0}"
SKIP_GPU1="${SKIP_GPU1:-0}"
SKIP_GPU2="${SKIP_GPU2:-0}"
SKIP_GPU3="${SKIP_GPU3:-0}"

if [ "$SMOKE" = "1" ]; then
    LOG_DIR="output/launch_4gpu/smoke_$(date +%Y%m%d_%H%M%S)"
    EXTRA_FLAGS="--max-train-samples 32 --epochs 1"
else
    LOG_DIR="output/launch_4gpu/full_$(date +%Y%m%d_%H%M%S)"
    EXTRA_FLAGS="--epochs $EPOCHS"
fi
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_DIR/launcher.log"; }

log "================================================================"
log "4-GPU launcher"
log "  mode:    $([ "$SMOKE" = "1" ] && echo SMOKE || echo FULL)"
log "  epochs:  $([ "$SMOKE" = "1" ] && echo 1 || echo $EPOCHS)"
log "  KL temp: $KL_TEMP"
log "  log dir: $LOG_DIR"
log "================================================================"

# Ghost-process check
if command -v nvidia-smi > /dev/null 2>&1; then
    pids_alive=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
                 | sed 's/^[ \t]*//' | grep -v '^$' || true)
    if [ -n "$pids_alive" ]; then
        log "GHOST PROCESSES detected:"
        nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory \
                   --format=csv,noheader 2>/dev/null | sed 's/^/    /'
        if [ "${CLEAN_GPU:-0}" = "1" ]; then
            log "CLEAN_GPU=1: killing $pids_alive"
            for pid in $pids_alive; do kill -9 "$pid" 2>/dev/null || true; done
            sleep 5
        else
            log "ABORT: rerun with  CLEAN_GPU=1 bash launchers/run_4gpu_template.sh"
            exit 1
        fi
    else
        log "All GPUs clean."
    fi
fi

if [ ! -f "$TRAIN_FILE" ]; then
    log "ABORT: $TRAIN_FILE missing."
    exit 1
fi
log "Train file: $TRAIN_FILE  ($(wc -l < "$TRAIN_FILE") rows)"

PIDS=()
for lane in "${LANES[@]}"; do
    IFS='|' read -r gpu model kl tag <<< "$lane"
    skip_var="SKIP_GPU${gpu}"
    if [ "${!skip_var}" = "1" ]; then
        log "GPU $gpu  SKIPPED (SKIP_GPU${gpu}=1)"
        continue
    fi

    out_dir="output/sft_models/${tag}_$(date +%Y%m%d_%H%M%S)"
    log_file="$LOG_DIR/gpu${gpu}_${tag}.log"

    cmd="CUDA_VISIBLE_DEVICES=$gpu python3 $DISTILL_SCRIPT \
        --model $model \
        --train-file $TRAIN_FILE \
        --output-dir $out_dir \
        --distill-kl-weight $kl \
        --distill-kl-temperature $KL_TEMP \
        --adapter dora \
        --skip-eval \
        $EXTRA_FLAGS"

    log "GPU $gpu | $tag"
    log "  model:   $model"
    log "  kl:      $kl  (T=$KL_TEMP)"
    log "  out:     $out_dir"
    log "  log:     $log_file"

    if [ "$DRY_RUN" = "1" ]; then continue; fi

    bash -c "$cmd" > "$log_file" 2>&1 &
    pid=$!
    disown "$pid" 2>/dev/null || true
    PIDS+=("$pid")
    echo "$pid" > "$LOG_DIR/gpu${gpu}_${tag}.pid"
    log "  pid:     $pid"
    sleep 1
done

if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN=1, exiting before launch."
    exit 0
fi

log "================================================================"
log "All ${#PIDS[@]} lanes launched."
log "Monitor:  tail -f $LOG_DIR/gpu*_*.log"
log "          nvidia-smi -l 5"
log "Kill all: for p in $LOG_DIR/gpu*_*.pid; do kill \$(cat \"\$p\"); done"
log "================================================================"

for pid in "${PIDS[@]}"; do
    wait "$pid" || true
done

log "Done. Adapters in: output/sft_models/"
