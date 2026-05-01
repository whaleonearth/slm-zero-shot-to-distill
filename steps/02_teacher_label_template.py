"""Step 02: teacher labeling with GPT-5.1 in label-first format with logprobs.

Produces the soft-label JSON consumed by `04_distill_dora`.

Copy to `02_teacher_label.py` before editing.

REQUIREMENTS for KL distillation downstream:
  - prompt format: label-first JSON ({"label": N, "reasoning": "..."})
  - temperature:   1.0 (NOT 0; needed for soft signal diversity)
  - top_logprobs:  5 (captures the alternative-label distribution)

If the second-best alternative logprob is always < -20, your prompt is
collapsing the distribution and the soft labels are useless. Run a smoke
batch first and inspect with `--inspect`.

Usage:
    python3 steps/02_teacher_label_template.py \\
        --input output/canonical/train.jsonl \\
        --output output/teacher_labels/train.gpt-5.1.json \\
        --model gpt-5.1 \\
        --max-rows 32              # smoke first
    python3 steps/02_teacher_label_template.py \\
        --input output/canonical/train.jsonl \\
        --output output/teacher_labels/train.gpt-5.1.json \\
        --model gpt-5.1            # full run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

# ============================================================================
# EDIT_ME
# ============================================================================
SYSTEM_PROMPT = (
    "You are a relevance judge. Read the query and passage, then output a JSON "
    "object where the LABEL comes FIRST, followed by reasoning.\n"
    'Schema: {"label": <int 0-3>, "reasoning": "<one or two sentences>"}\n'
    "The integer label MUST be the first non-whitespace token after `\"label\":`."
)

N_CLASSES = 4
LABEL_TOKEN_POSITION = 4  # token index of the label digit in the JSON output
# ============================================================================


def call_teacher(client, model: str, system: str, user: str, temperature: float, top_logprobs: int):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=128,
        logprobs=True,
        top_logprobs=top_logprobs,
    )


def extract_soft_labels(logprobs, label_position: int, n_classes: int) -> list[float]:
    """Return P(label=i) for i in [0, n_classes), normalized over digit tokens."""
    if not logprobs or len(logprobs.content) <= label_position:
        return [float("nan")] * n_classes
    tok_info = logprobs.content[label_position]
    probs = {}
    for alt in tok_info.top_logprobs:
        t = alt.token.strip()
        if t.isdigit() and 0 <= int(t) < n_classes:
            probs[int(t)] = math.exp(alt.logprob)
    if tok_info.token.strip().isdigit():
        probs[int(tok_info.token.strip())] = math.exp(tok_info.logprob)
    z = sum(probs.values()) or 1.0
    return [probs.get(i, 0.0) / z for i in range(n_classes)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="canonical JSONL")
    p.add_argument("--output", type=Path, required=True, help="teacher JSON output")
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.1"))
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-logprobs", type=int, default=5)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--inspect", action="store_true", help="print first 3 outputs and exit")
    args = p.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("pip install openai>=1.50.0")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    results = []
    t0 = time.time()
    with open(args.input) as f:
        for i, line in enumerate(f):
            if args.max_rows is not None and i >= args.max_rows:
                break
            rec = json.loads(line)
            try:
                resp = call_teacher(
                    client, args.model, SYSTEM_PROMPT, rec["input_text"],
                    args.temperature, args.top_logprobs,
                )
                content = resp.choices[0].message.content or ""
                lp = resp.choices[0].logprobs
                soft = extract_soft_labels(lp, LABEL_TOKEN_POSITION, N_CLASSES)
                hard = soft.index(max(soft)) if soft else None
                out = {
                    "idx": rec["idx"],
                    "true_label": rec.get("label"),
                    "teacher_label": hard,
                    "teacher_probs": soft,
                    "raw_response": content,
                    "ids": rec.get("ids", {}),
                }
                results.append(out)
                if args.inspect and i < 3:
                    print(json.dumps(out, indent=2))
            except Exception as e:
                print(f"row {i} failed: {e}")

    if args.inspect:
        return

    elapsed = time.time() - t0
    with open(args.output, "w") as f:
        json.dump(
            {
                "meta": {
                    "model": args.model,
                    "temperature": args.temperature,
                    "top_logprobs": args.top_logprobs,
                    "n_classes": N_CLASSES,
                    "label_token_position": LABEL_TOKEN_POSITION,
                    "n_rows": len(results),
                    "elapsed_sec": round(elapsed, 1),
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Wrote {len(results)} rows to {args.output} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
