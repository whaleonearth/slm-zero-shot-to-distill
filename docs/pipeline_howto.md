# Pipeline how-to

Operator recipe for the full zero-shot to distilled-adapter pipeline.

Audience: a teammate who has the repo cloned, an SageMaker `ml.g5.12xlarge`
instance, an S3 bucket, and an OpenAI key. End state: a fine-tuned
DoRA adapter on S3 that beats your zero-shot baseline by a measurable
amount on a held-out test set.

## Step 0: setup

```bash
git clone <ANONYMIZED_REPO_URL>/slm-zero-shot-to-distill.git
cd slm-zero-shot-to-distill
cp .env.example .env
# edit .env: S3_BUCKET, AWS_REGION, OPENAI_API_KEY, HF_TOKEN

bash steps/00_env_setup_template.sh
```

That script installs deps, creates `output/` subdirs, and prints whether
your GPUs and S3 bucket are reachable. Re-run any time.

## Step 1: canonicalize your data

Take whatever JSONL you have and map it into the standard schema this
repo speaks: `{"idx", "input_text", "label", "ids"}`.

```bash
cp src/data_loader_template.py src/data_loader_mydata.py
# edit the EDIT_ME block: field names, prompt template, n_classes

cp steps/01_prepare_dataset_template.py steps/01_prepare_dataset.py
# edit the import to point at src.data_loader_mydata

python3 steps/01_prepare_dataset.py \
    --raw-input data/raw/mydata.jsonl \
    --output-dir output/canonical \
    --train-frac 0.8 --val-frac 0.1 --test-frac 0.1 \
    --seed 42
```

Output: `output/canonical/{train,val,test}.jsonl`.

## Step 2: zero-shot baseline

Always run zero-shot first. Two reasons: it tells you how hard the task
is, and it gives you the number you'll quote distillation gain against.

```bash
cp steps/03_zero_shot_eval_template.py steps/03_zero_shot_eval.py
# edit the EDIT_ME block to match your data

# single GPU, single model
python3 steps/03_zero_shot_eval.py \
    --model Qwen/Qwen3.5-9B \
    --input output/canonical/test.jsonl \
    --output output/zeroshot_results/qwen35_9b_test.json \
    --mode logprob

# 4-GPU model zoo (see launchers/run_4gpu for the fan-out pattern)
SMOKE=1 bash launchers/run_4gpu_template.sh   # smoke first
bash launchers/run_4gpu_template.sh
```

Look at K_lin first. If it's below 0.20, the dataset is hard or the
prompt needs work. Don't move on until you understand why.

## Step 3: teacher labeling

If you already have GPT-5.1 labels in label-first format with logprobs,
skip this step. Otherwise:

```bash
cp steps/02_teacher_label_template.py steps/02_teacher_label.py
# edit SYSTEM_PROMPT and N_CLASSES

# smoke first
python3 steps/02_teacher_label.py \
    --input output/canonical/train.jsonl \
    --output output/teacher_labels/train.gpt-5.1.json \
    --max-rows 32 --inspect

# verify the soft labels look right (second-best alt logprob > -5 on
# borderline cases). If they all look like (1.0, 0.0, 0.0, 0.0) your
# prompt is wrong.

# full run
python3 steps/02_teacher_label.py \
    --input output/canonical/train.jsonl \
    --output output/teacher_labels/train.gpt-5.1.json
```

Two non-negotiables for the teacher call:

- `--temperature 1.0`. T=0 collapses the soft signal to a delta.
- `--top-logprobs 5`. You need the alternative-label distribution.

## Step 4: prepare SFT data

Convert the teacher JSON into the JSONL the trainer expects:
`{"messages": [...], "teacher_probs": [p0, p1, p2, p3]}`. The reference
implementation is `steps/05_prepare_sft_data_template.py` (copy, drop
the `_template` suffix, edit the `EDIT_ME` block to match your dataset
schema, then run).

For a hard-label baseline (no KL), drop the `teacher_probs` field and
the trainer falls back to standard SFT.

## Step 5: distill

```bash
cp steps/04_distill_dora_template.py steps/04_distill_dora.py
# Port the training body from labeler_slm/experiments/06_sft_finetune.py
# (PEFT + DoRA + custom KL-on-label-position compute_loss).

# single GPU
python3 steps/04_distill_dora.py \
    --model Qwen/Qwen3.5-4B \
    --train-file output/sft_data/train.jsonl \
    --val-file output/sft_data/val.jsonl \
    --output-dir output/sft_models/qwen35_4b_dora_kl \
    --adapter dora --epochs 3 \
    --distill-kl-weight 0.5 --distill-kl-temperature 2.0

# 4-GPU sweep
cp launchers/run_4gpu_template.sh launchers/run_4gpu.sh
# edit LANES for your model grid
SMOKE=1 bash launchers/run_4gpu.sh
bash launchers/run_4gpu.sh
```

For the hard-label baseline:

```bash
python3 steps/05_hardlabel_sft_template.py \
    --model Qwen/Qwen3.5-4B \
    --train-file output/sft_data/train.jsonl \
    --output-dir output/sft_models/qwen35_4b_lora_hardlabel \
    --adapter lora
```

## Step 6: evaluate

```bash
cp steps/07_eval_adapter_template.py steps/07_eval_adapter.py
# Port the inference body from labeler_slm/experiments/07_eval_finetuned.py.

python3 steps/07_eval_adapter.py \
    --base-model Qwen/Qwen3.5-4B \
    --adapter output/sft_models/qwen35_4b_dora_kl \
    --test-file output/canonical/test.jsonl \
    --output output/eval_results/qwen35_4b_dora_kl_test.json \
    --mode logprob

# Recompute metrics later without re-running inference:
python3 steps/07_eval_adapter.py --metrics-only output/eval_results/...json
```

## Step 7: push to S3

```bash
bash steps/08_push_artifacts_template.sh
```

Syncs `output/sft_models/`, `output/eval_results/`, `output/teacher_labels/`,
`output/zeroshot_results/`, and `output/sft_data/` to `s3://$S3_BUCKET/$S3_PREFIX/`.
Idempotent and safe to re-run.

## Step 8 (later): self-distill

Once your round-1 adapter clears the deployment bar, see
`steps/06_self_distill_template.py` for the round-2 plan. Not implemented
yet; the docstring describes the open questions to answer first.

## Wall-clock estimates (single A10G, 24 GB)

| Step | Wall-clock | Notes |
|---|---|---|
| 03 zero-shot, n=4,423, 4B | 10-20 min | logprob mode |
| 03 zero-shot, n=4,423, 9B | 30-80 min | OOM fallback may kick in |
| 02 teacher labels, n=6,000 | 2-4 hr | API rate limited |
| 04 distill, 3 epochs, n=5,800, 4B | 2-3 hr | DoRA + KL |
| 04 distill, 3 epochs, n=5,800, 9B | 5-7 hr | DoRA + KL |
| 07 eval, n=4,423, 4B | 10-20 min | logprob mode |
| 4-GPU lane fan-out | wall = max(lane) | usually 9B is the long pole |

## Smoke test the whole thing

```bash
bash launchers/smoke_template.sh
```

Runs steps 03 to 07 on 32 train / 16 eval rows so you can verify the
pipeline wires up end-to-end before committing a full run.
