# slm-zero-shot-to-distill

Reproducible templates for distilling a large teacher (e.g. GPT-5.1) into a
4-9B open-weight student for ordinal classification (relevance labeling,
quality scoring, etc.).

Every script in this repo is a **template**. Copy it, rename it (drop the
`_template` suffix), edit the `EDIT_ME` block at the top, then run. Do not
edit the templates in place — keep them clean for the next handoff.

## What you get

Out of the box:

- **Zero-shot baseline** for any open-weight HF model on any JSONL dataset
  (label-only, logprob, or label-first-reasoning mode).
- **Teacher labeling** with GPT-5.1 in label-first format with logprobs
  (the only format that produces usable soft labels for KL distillation).
- **DoRA + KL distillation** fine-tuning, single GPU or 4-GPU fan-out.
- **Hard-label SFT baseline** for ablation against KL.
- **Self-distillation scaffold** (round-2 student-on-student, marked TODO).
- **Evaluation** of any LoRA/DoRA adapter on any test JSONL, with linear /
  quadratic Cohen's kappa, accuracy, F1-Good+, F1-Poor-, and EV scores.

## Reference results

On LLMJudge (TREC 2024 relevance, 4-class, n=4,423 test):

| Model | Zero-shot K_lin | DoRA + KL K_lin | Gain |
|---|---:|---:|---:|
| Qwen3.5-4B | 0.274 | 0.328 | +0.054 (+20%) |
| Qwen3.5-9B | 0.332 | 0.348 | +0.020 (+6%) |
| GPT-5.1 (teacher) | 0.370 | - | - |

The 4B distilled model lands within ~0.04 K_lin of the teacher at a fraction
of the per-call cost.

## Layout

```
slm-zero-shot-to-distill/
  README.md                         # this file
  .env.example                      # copy to .env, fill in secrets
  requirements.txt
  .gitignore

  src/
    metrics.py                      # K_lin, K_quad, Acc, F1 (frozen, do not edit)
    data_loader_template.py         # any JSONL -> standard schema
    prompts/
      label_only_template.txt
      label_first_reasoning_template.txt

  steps/
    00_env_setup_template.sh        # SageMaker / EC2 bootstrap
    01_prepare_dataset_template.py  # split + push to S3
    02_teacher_label_template.py    # GPT-5.1 with logprobs
    03_zero_shot_eval_template.py   # canonical zero-shot template
    04_distill_dora_template.py     # KL + DoRA on teacher logprobs
    05_hardlabel_sft_template.py    # LoRA + hard label baseline
    06_self_distill_template.py     # round-2 student-on-student (scaffold)
    07_eval_adapter_template.py     # eval any adapter on any test JSONL
    08_push_artifacts_template.sh   # adapters + eval JSON -> S3

  launchers/
    run_4gpu_template.sh            # CUDA_VISIBLE_DEVICES fan-out pattern
    smoke_template.sh               # SMOKE=1 lane

  docs/
    pipeline_howto.md               # operator recipe, end-to-end
    decision_tree.md                # which path to take given your data
```

## Quickstart

```bash
git clone <ANONYMIZED_REPO_URL>/slm-zero-shot-to-distill.git
cd slm-zero-shot-to-distill

cp .env.example .env
# edit .env: S3_BUCKET, AWS_REGION, OPENAI_API_KEY, HF_TOKEN

bash steps/00_env_setup_template.sh

cp steps/03_zero_shot_eval_template.py steps/03_zero_shot_eval_mydata.py
# edit the EDIT_ME block, then:
python3 steps/03_zero_shot_eval_mydata.py --model Qwen/Qwen3.5-4B --mode logprob
```

For the full recipe end-to-end (zero-shot to deployed adapter), read
[docs/pipeline_howto.md](docs/pipeline_howto.md).

For the "which path to take" decision tree given your data and goals, read
[docs/decision_tree.md](docs/decision_tree.md).

## Hardware

Designed for AWS SageMaker `ml.g5.12xlarge` (4x A10G, 96 GB VRAM total).
The 4-GPU launcher fans out one model per GPU. Single-GPU works too — the
launchers fall back gracefully.

A single A10G handles up to a 9B model with `max-seq-length=1536` for
training and `2048` for inference.

## Conventions

- **Numbered steps** (`01_`, `02_`, ...) are the canonical order. Skip steps
  you don't need (e.g. skip `02_teacher_label` if you already have teacher
  labels with logprobs).
- **`_template` suffix** means do not edit in place. Copy and rename.
- **All paths via `.env` or CLI flags.** No hardcoded user paths or bucket
  names anywhere in `src/` or `steps/`.
- **No emojis in code or output.**

## Author

Anonymous (NeurIPS 2026 double-blind submission). Apr 2026.
