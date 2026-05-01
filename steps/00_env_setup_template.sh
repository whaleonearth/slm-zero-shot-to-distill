#!/bin/bash
# 00_env_setup_template.sh - Bootstrap a fresh SageMaker / EC2 instance.
#
# Copy to 00_env_setup.sh before editing.
# Idempotent: safe to re-run.
#
# Usage:
#   bash steps/00_env_setup_template.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ----------------------------------------------------------------------------
# 1. Load .env
# ----------------------------------------------------------------------------
if [ ! -f .env ]; then
    echo "ERROR: .env not found. Copy .env.example to .env and fill in values."
    exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a

# ----------------------------------------------------------------------------
# 2. System packages
# ----------------------------------------------------------------------------
echo "[setup] checking system tools..."
for tool in git python3 pip aws nvidia-smi; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "  MISSING: $tool (install before continuing)"
    else
        echo "  OK:      $tool"
    fi
done

# ----------------------------------------------------------------------------
# 3. Python deps
# ----------------------------------------------------------------------------
echo "[setup] installing Python deps..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# ----------------------------------------------------------------------------
# 4. HuggingFace cache
# ----------------------------------------------------------------------------
mkdir -p "${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HOME

# ----------------------------------------------------------------------------
# 5. Output dirs (gitignored)
# ----------------------------------------------------------------------------
mkdir -p output/{zeroshot_results,teacher_labels,sft_data,sft_models,eval_results,launch_4gpu}

# ----------------------------------------------------------------------------
# 6. Sanity prints
# ----------------------------------------------------------------------------
echo "[setup] GPU visibility:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || echo "  (no GPUs visible)"

echo "[setup] S3 access check:"
aws s3 ls "s3://${S3_BUCKET}/" >/dev/null 2>&1 \
    && echo "  OK: s3://${S3_BUCKET}/ readable" \
    || echo "  WARN: cannot read s3://${S3_BUCKET}/ (check IAM role)"

echo "[setup] done."
