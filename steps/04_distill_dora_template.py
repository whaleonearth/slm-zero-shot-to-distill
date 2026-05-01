"""Step 04: DoRA + KL distillation TEMPLATE.

Trains a student adapter on the teacher's soft labels (KL on label position)
plus the standard cross-entropy loss on the rest of the sequence. DoRA
(Weight-Decomposed LoRA) is the default adapter; pass `--adapter lora` for
the LoRA baseline.

Copy to `04_distill_dora.py` before editing.

REQUIREMENTS:
  - Input training file: JSONL where each row has `messages` (chat) AND
    `teacher_probs` (list of length n_classes). Generate this with
    `05_prepare_sft_data.py` (TODO: port from labeler_slm).
  - GPU with >=24 GB VRAM for 4B / 9B at max-seq-length 2048 / 1536.
  - Inside SageMaker: this script auto-detects `indeed.loom` and writes to
    SM_MODEL_DIR. Outside, it uses --output-dir directly.

The full canonical implementation lives at:
    auto-research-indeed/labeler_slm/experiments/06_sft_finetune.py
Port it across (or pip-install your team's training package) and replace the
TODO block below.

Usage:
    python3 steps/04_distill_dora_template.py \\
        --model Qwen/Qwen3.5-4B \\
        --train-file output/sft_data/train.jsonl \\
        --val-file output/sft_data/val.jsonl \\
        --output-dir output/sft_models/qwen35_4b_dora_kl \\
        --adapter dora \\
        --lora-r 16 --lora-alpha 32 \\
        --epochs 3 \\
        --distill-kl-weight 0.5 \\
        --distill-kl-temperature 2.0 \\
        --max-seq-length 2048

Smoke test:
    python3 steps/04_distill_dora_template.py ... --max-train-samples 32 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # data
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--val-file", type=Path, default=None)
    p.add_argument("--max-train-samples", type=int, default=None)
    # model
    p.add_argument("--model", default=os.environ.get("DEFAULT_STUDENT_MODEL", "Qwen/Qwen3.5-4B"))
    p.add_argument("--output-dir", type=Path, required=True)
    # adapter
    p.add_argument("--adapter", choices=["lora", "dora"], default="dora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    # training
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--per-device-batch-size", type=int, default=2)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--max-seq-length", type=int, default=2048)
    # distillation
    p.add_argument("--distill-kl-weight", type=float, default=0.5,
                   help="0.0 = pure hard-label SFT, 0.5 = mixed, 1.0 = pure KL")
    p.add_argument("--distill-kl-temperature", type=float, default=2.0)
    p.add_argument("--n-classes", type=int, default=int(os.environ.get("DEFAULT_N_CLASSES", "4")))
    # behavior
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg_out = args.output_dir / "training_config.json"
    cfg_out.write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"Config: {cfg_out}")

    # ========================================================================
    # TODO: paste the body of
    #   auto-research-indeed/labeler_slm/experiments/06_sft_finetune.py
    # here, OR pip-install the training package and call its `train(args)`.
    #
    # The reference implementation handles:
    #   - PEFT LoRA / DoRA setup (use_dora=True for DoRA)
    #   - SFTTrainer with custom compute_loss adding KL on label position
    #     when --distill-kl-weight > 0
    #   - Adapter save (no full-model checkpoint)
    #   - Validation kappa logging if --val-file is set
    # ========================================================================
    print(
        "[STUB] Training not implemented in this template. "
        "Port the body from labeler_slm/experiments/06_sft_finetune.py.",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
