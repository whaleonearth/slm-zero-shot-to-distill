# Which path should I take?

Before you start training anything, answer these three questions about your
data and goal. The answers tell you which subset of the steps to run and
what numbers to expect.

## Q1. Do you have human-labeled gold?

| Answer | What it means | Where you live |
|---|---|---|
| Yes, with a clear ordinal scale | Kappa is meaningful as agreement-with-humans. This is the strongest setup. | LLMJudge-style |
| Yes, but the labels are noisy | Treat human labels as the gold for kappa, but expect a low ceiling. Distill anyway, then compare. | Mid case |
| No human labels exist | GPT-5.1 itself is the reference. Kappa measures style-match to the teacher, not truth. | resume-jd-match-style |

If the answer is "no human labels," distillation is still useful: you're
producing a small model that mimics the teacher cheaply. Just be honest
in writeups that "K_lin = 0.85" against the teacher means stylistic match,
not human truth.

## Q2. Do you already have teacher labels with logprobs?

| Answer | Path |
|---|---|
| Yes, label-first format with `top_logprobs >= 5` | Skip step 02. Go straight to step 04 distillation. |
| Yes, but reasoning-first or no logprobs | You can only do hard-label SFT (step 05). KL distillation is impossible without logprobs, and reasoning-first prompts collapse the soft distribution. Either accept the SFT-only path, or relabel with step 02 in label-first format. |
| No teacher labels yet | Run step 02 (cost: ~2-4 hr for 6k rows at GPT-5.1 rate limits, ~$30-50 in API spend). |

Why this matters: in our LLMJudge experiments, KL distillation gained
+0.054 K_lin on Qwen3.5-4B over hard-label SFT alone. That gain comes
entirely from the teacher's soft signal on borderline cases. Without
logprobs, you leave that gain on the table.

## Q3. What's your zero-shot K_lin?

Run step 03 first. Look at the K_lin from your best zero-shot model.

| Zero-shot K_lin | What this tells you | Recommended next step |
|---|---|---|
| >= 0.30 | Decent baseline. Distillation gain will be modest (+0.02 to +0.05). | Distill the 4B model. The 9B is probably not worth the inference cost. |
| 0.15 - 0.30 | Typical case. Distillation gain will be substantial (+0.05 to +0.10). | Distill both 4B and 9B and compare. The 9B may justify itself. |
| < 0.15 | Either the task is very hard or the prompt is wrong. | Iterate on the prompt before training anything. Look at your model's output on 10 borderline cases by hand. |
| ~0 (e.g. predicts the same class for everything) | Domain prior collapse. The base model has no notion of your label scale. | Distillation is your only hope — the model has nothing to start from. Expect very large absolute gains (we saw +0.30+ on resume-jd-match Qwen3.5-4B). |

## Q4. 4B or 9B?

In our LLMJudge results:

| | Qwen3.5-4B (DoRA+KL) | Qwen3.5-9B (DoRA+KL) |
|---|---:|---:|
| K_lin | 0.328 | 0.348 |
| Acc | 0.486 | 0.492 |
| Inference cost (relative) | 1x | ~2.3x |

The 9B wins on quality but the 4B is the cost-per-quality winner. Default
to **Qwen3.5-4B** unless your application demands the absolute highest
quality and can absorb 2x the inference cost.

## Q5. Do I need self-distillation (round 2)?

Only after the round-1 distilled adapter is shipped and you have the
unlabeled production traffic to mine. Round 2 (`steps/06_self_distill`)
is for squeezing the last few kappa points out of the model on
in-distribution data after deployment. It is not a substitute for
getting round 1 right.

## Common bad situations and fixes

**Teacher logprobs all look like `(0.99, 0.01, 0.0, 0.0)`.** Your prompt
is reasoning-first, not label-first. Move the `"label":` field to the
front of the JSON output. Re-run step 02 and check again.

**Distillation makes the model worse on F1-Poor-.** Expected. The teacher
predicts fewer "Poor" examples than humans do. If F1-Poor- matters more
than overall K_lin (you care about filtering bad candidates), keep using
the zero-shot 9B for the Poor decision and use the distilled 4B only for
the Good vs Marginal split.

**Distillation gain is the same for 4B and 9B.** You're under-training
the 4B. Try `--epochs 5` or `--learning-rate 3e-4` for the 4B specifically.

**SmokeOK but full run OOMs at epoch 1.** You have a long-tail input.
Drop `--max-seq-length` to 1536 (9B) or 2048 (4B), or filter to the
99th percentile by length in step 01.
