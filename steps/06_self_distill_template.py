"""Step 06: self-distillation TEMPLATE (round 2).

After step 04 produces a distilled student, this step uses that student as
its OWN teacher on a fresh slice of unlabeled data, then trains a second
adapter. The point is to push the student past the original teacher on
in-distribution examples by amplifying the student's own well-calibrated
confidence.

This is a SCAFFOLD. The full pipeline (E2+) is PLANNED, not implemented.
Copy to `06_self_distill.py` and fill in once the round-1 adapter clears
the deployment bar.

High-level flow:

    1. Load round-1 adapter from step 04.
    2. Run it in logprob mode over an unlabeled JSONL slice
       (use steps/03_zero_shot_eval, mode=logprob, with --adapter loaded).
    3. Filter to high-confidence rows (max_prob >= --confidence-threshold).
    4. Persist as a new teacher JSON (same schema as step 02 output).
    5. Run step 04 on the filtered set with a fresh student init.

Open questions to answer when implementing:

    - Should the round-2 student start from base or from round-1 adapter?
      (cold start = more capacity to move; warm start = faster convergence.
       Test both, report kappa delta.)
    - Confidence threshold: 0.7? 0.8? Higher means cleaner labels but
      smaller training set.
    - KL temperature for round 2: probably lower than round 1 (e.g. 1.5)
      because the teacher distribution is already sharp.

Usage (when implemented):
    python3 steps/06_self_distill_template.py \\
        --round1-adapter output/sft_models/qwen35_4b_dora_kl \\
        --unlabeled output/canonical/unlabeled_pool.jsonl \\
        --confidence-threshold 0.75 \\
        --output-dir output/sft_models/qwen35_4b_self_distill_r2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round1-adapter", type=Path, required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--unlabeled", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--confidence-threshold", type=float, default=0.75)
    p.add_argument("--warm-start", action="store_true",
                   help="initialize round-2 student from round-1 adapter (default: cold start from base)")
    p.add_argument("--kl-temperature", type=float, default=1.5)
    args = p.parse_args()

    print(
        f"[STUB] self-distill scaffold for round-1 adapter={args.round1_adapter}\n"
        f"       not implemented. See module docstring for the planned flow.",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
