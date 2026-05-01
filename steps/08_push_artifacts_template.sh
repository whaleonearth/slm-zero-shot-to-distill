#!/bin/bash
# 08_push_artifacts_template.sh - Sync local outputs to S3.
#
# Pushes adapters, eval results, and teacher labels. Skips raw model
# weights (those come from HF). Idempotent.
#
# Copy to 08_push_artifacts.sh before editing.
#
# Usage:
#   bash steps/08_push_artifacts_template.sh
#   DRY_RUN=1 bash steps/08_push_artifacts_template.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f .env ]; then
    echo "ERROR: .env not found"
    exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a

: "${S3_BUCKET:?S3_BUCKET not set in .env}"
S3_PREFIX="${S3_PREFIX:-slm-distill}"
DRY_RUN="${DRY_RUN:-0}"

DRY=""
if [ "$DRY_RUN" = "1" ]; then DRY="--dryrun"; fi

push() {
    local local_dir=$1
    local remote_subpath=$2
    if [ ! -d "$local_dir" ]; then
        echo "  skip (no dir): $local_dir"
        return
    fi
    local s3_uri="s3://${S3_BUCKET}/${S3_PREFIX}/${remote_subpath}/"
    echo "  $local_dir  ->  $s3_uri"
    aws s3 sync $DRY "$local_dir" "$s3_uri" \
        --exclude "*.pyc" --exclude "__pycache__/*" --exclude ".DS_Store"
}

echo "[push] target: s3://${S3_BUCKET}/${S3_PREFIX}/"
push output/sft_models       adapters
push output/eval_results     eval_results
push output/teacher_labels   teacher_labels
push output/zeroshot_results zeroshot_results
push output/sft_data         sft_data
echo "[push] done."
