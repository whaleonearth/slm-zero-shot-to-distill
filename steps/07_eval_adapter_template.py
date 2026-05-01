"""Step 07: evaluate a fine-tuned adapter on any test JSONL.

Mirrors the zero-shot evaluator (step 03) but loads a PEFT adapter on top
of the base model before generation. Outputs the same per-row JSON schema
plus an aggregate metrics block (linear / quadratic kappa, accuracy,
F1-Good+, F1-Poor-, EV when --mode=logprob).

Copy to `07_eval_adapter.py` before editing.

Usage:
    python3 steps/07_eval_adapter_template.py \\
        --base-model Qwen/Qwen3.5-4B \\
        --adapter output/sft_models/qwen35_4b_dora_kl \\
        --test-file output/canonical/test.jsonl \\
        --output output/eval_results/qwen35_4b_dora_kl_test.json \\
        --mode logprob

Metrics-only re-run on existing eval JSON:
    python3 steps/07_eval_adapter_template.py --metrics-only output/eval_results/...json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.metrics import full_eval, print_eval  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default=os.environ.get("DEFAULT_STUDENT_MODEL", "Qwen/Qwen3.5-4B"))
    p.add_argument("--adapter", type=Path, default=None,
                   help="LoRA/DoRA adapter dir; omit to evaluate the base model directly (= zero-shot)")
    p.add_argument("--test-file", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--mode", choices=["argmax", "logprob"], default="logprob")
    p.add_argument("--n-classes", type=int, default=int(os.environ.get("DEFAULT_N_CLASSES", "4")))
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--metrics-only", type=Path, default=None,
                   help="recompute metrics from an existing eval JSON without re-running inference")
    return p.parse_args()


def metrics_only(path: Path, n_classes: int) -> None:
    payload = json.loads(path.read_text())
    rows = payload["results"]
    y_true = [r["true_label"] for r in rows if r.get("true_label") is not None]
    y_pred = [r["pred_label"] for r in rows if r.get("true_label") is not None]
    print_eval(full_eval(y_true, y_pred, n_classes=n_classes), name=path.name)


def main() -> None:
    args = parse_args()

    if args.metrics_only:
        metrics_only(args.metrics_only, args.n_classes)
        return

    if not args.test_file or not args.output:
        raise SystemExit("--test-file and --output required (or use --metrics-only)")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # ========================================================================
    # TODO: paste the inference body from
    #   auto-research-indeed/labeler_slm/experiments/07_eval_finetuned.py
    # OR import from steps/03_zero_shot_eval and pass `peft_adapter=...`.
    #
    # The implementation pattern:
    #   1. Load base model + tokenizer.
    #   2. If args.adapter: PeftModel.from_pretrained(base, args.adapter).
    #   3. For each row in test_file:
    #        - format prompt (label-only for argmax, label-only for logprob)
    #        - mode=argmax: generate 1 token, parse digit
    #        - mode=logprob: 1 forward pass, take logits at the next-token
    #          position, restrict to digit vocab, softmax -> P(0..n-1)
    #        - record both pred_label (argmax) and ev (sum i*P(i))
    #   4. Aggregate metrics with src.metrics.full_eval and dump JSON.
    # ========================================================================
    print(
        "[STUB] inference not implemented in this template. "
        "Port the body from labeler_slm/experiments/07_eval_finetuned.py.",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
