"""Step 05: hard-label LoRA SFT baseline TEMPLATE.

Same training script as step 04, but with --distill-kl-weight=0 so the model
sees only the teacher's argmax label (no soft signal). Use this as the
baseline to quote the KL distillation gain against.

This is a thin wrapper that calls the training entry point with the
hard-label config locked in. Copy to `05_hardlabel_sft.py` before editing.

Usage:
    python3 steps/05_hardlabel_sft_template.py \\
        --model Qwen/Qwen3.5-4B \\
        --train-file output/sft_data/train.jsonl \\
        --val-file output/sft_data/val.jsonl \\
        --output-dir output/sft_models/qwen35_4b_lora_hardlabel \\
        --adapter lora \\
        --epochs 3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("DEFAULT_STUDENT_MODEL", "Qwen/Qwen3.5-4B"))
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--val-file", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--adapter", choices=["lora", "dora"], default="lora",
                   help="LoRA is the conventional hard-label baseline; DoRA also fine.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-train-samples", type=int, default=None)
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    distill = here / "04_distill_dora_template.py"
    if not distill.exists():
        # try the un-templated name (after user copy/rename)
        distill = here / "04_distill_dora.py"

    cmd = [
        sys.executable, str(distill),
        "--model", args.model,
        "--train-file", str(args.train_file),
        "--output-dir", str(args.output_dir),
        "--adapter", args.adapter,
        "--epochs", str(args.epochs),
        "--max-seq-length", str(args.max_seq_length),
        "--distill-kl-weight", "0.0",
    ]
    if args.val_file:
        cmd += ["--val-file", str(args.val_file)]
    if args.max_train_samples:
        cmd += ["--max-train-samples", str(args.max_train_samples)]

    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
