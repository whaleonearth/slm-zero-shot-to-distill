"""Zero-shot SLM evaluation TEMPLATE for arbitrary internal JSONL data.

This is a standalone copy of `04_slm_zero_shot.py` adapted to read any
user-supplied JSONL file, with ANY field names, ANY number of ordinal
classes (3, 4, 5, ...), and ANY number of pass-through ID fields (zero,
one, two, or more). It does not depend on `data_loader.load_llmjudge`.

Copy this file to a new name (e.g. `04_zero_shot_internal.py`) before
editing. Do NOT edit this template in place; keep it as a clean
starting point for future handoffs.

Three inference modes are supported (`--mode ...`):

    argmax                Generate up to `--max-new-tokens` tokens, parse
                          the first digit as the predicted label. Cheap.
                          Use this for sanity checks.

    logprob               Generate exactly 1 token, capture per-class
                          first-token logits, return EV (= sum_i i * P(i))
                          AND argmax. This is the canonical scoring mode
                          used in the main report (kappa-linear, EV-MAE).

    label-first-reasoning Generate `--max-new-tokens` (default 256) of a
                          JSON object `{"label": N, "reasoning": "..."}`.
                          Records per-sample `gen_time_ms`,
                          `completion_tokens`, and `prompt_tokens` so the
                          cost / latency gap vs `argmax` can be reported
                          in real numbers, not estimates. The JSON schema
                          mirrors the GPT-5.1 teacher schema, so this is
                          the apples-to-apples cost-of-reasoning demo for
                          stakeholders who already understand the teacher
                          format. Important: this mode does NOT compute
                          EV - the per-class first-token logits are not
                          captured here. Run `--mode logprob` separately
                          if you need EV alongside reasoning text.

Usage:
    cp 04_zero_shot_template.py 04_zero_shot_internal.py
    # edit the EDIT_ME block in the new file (incl. the
    # SYSTEM_PROMPT_LABEL_FIRST_REASONING template if you plan to use that mode)
    python3 04_zero_shot_internal.py \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --mode logprob

Reference doc:
    labeler_slm/document/internal_data_zeroshot_howto.md

Metrics (identical to Phase 2 / Phase 2.5 main report):
    labeler_slm/experiments/metrics.py
"""

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import full_eval, print_eval


# ================================= EDIT_ME =================================
# The whole block below is meant to be overridden. Pick the example that
# best matches your data, then adjust. Every field is either a string,
# an int, or a list of strings, so there is nothing structural to rewire.
#
# Required edits:
#   1. INPUT_JSONL  -- path to your data (one JSON object per line)
#   2. N_CLASSES    -- number of ordinal labels. 3, 4, or 5 typically.
#   3. QUERY_FIELD  -- name of the "input A" field in your JSONL
#   4. DOC_FIELD    -- name of the "input B" field in your JSONL
#   5. LABEL_FIELD  -- name of the ground-truth int label field (or None)
#   6. PASSTHROUGH_FIELDS -- list of extra fields to copy into the output
#                            for later joining. Can be empty [], a single
#                            ["id"], or many ["req_id", "applicant_id",
#                            "session_id"]. Order is preserved.
#   7. SYSTEM_PROMPT -- the rater instructions. MUST describe your task
#                       and your N_CLASSES ordinal scale.
#   8. USER_TEMPLATE -- the per-sample user message. Must contain the
#                       literal strings `{query}` and `{document}` which
#                       are formatted with the values of QUERY_FIELD and
#                       DOC_FIELD.
# ---------------------------------------------------------------------------

# ----- Example A: LLMJudge-style search relevance (4 classes, 0..3) -------
# This is the default configuration below; match it if your internal data
# looks like (query string, passage string, int-label).

INPUT_JSONL: Optional[str] = None   # e.g. "/home/user/data/internal_eval.jsonl"
OUTPUT_DIR: str = "output/internal_eval"
N_CLASSES: int = 4

QUERY_FIELD: str = "query"
DOC_FIELD: str = "document"
LABEL_FIELD: Optional[str] = "label"
PASSTHROUGH_FIELDS: list[str] = ["query_id", "doc_id"]

SYSTEM_PROMPT: str = """\
You are a search quality rater evaluating the relevance of passages. Given a \
query and a passage, you must provide a score on an integer scale of 0 to 3 \
with the following meanings:

3 = Perfectly relevant: The passage is dedicated to the query and contains the exact answer.
2 = Highly relevant: The passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information.
1 = Related: The passage seems related to the query but does not answer it.
0 = Irrelevant: The passage has nothing to do with the query.

Output ONLY a single integer (0, 1, 2, or 3). No explanation."""

# SYSTEM_PROMPT_LABEL_FIRST_REASONING is only used when --mode is
# label-first-reasoning. It MUST instruct the model to emit a JSON object
# with `label` first and `reasoning` second, exactly matching the GPT-5.1
# teacher schema. Use JSON (not "Label: N\nReasoning: ...") because
# instruction-tuned SLMs follow JSON specs much more reliably without
# few-shot examples.
SYSTEM_PROMPT_LABEL_FIRST_REASONING: str = """\
You are a search quality rater evaluating the relevance of passages. Given a \
query and a passage, you must provide a score on an integer scale of 0 to 3 \
with the following meanings:

3 = Perfectly relevant: The passage is dedicated to the query and contains the exact answer.
2 = Highly relevant: The passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information.
1 = Related: The passage seems related to the query but does not answer it.
0 = Irrelevant: The passage has nothing to do with the query.

Output valid JSON with exactly two keys, in this order:
- "label": integer (0, 1, 2, or 3)
- "reasoning": string, 1-3 sentences explaining the relevance decision

Example: {"label": 2, "reasoning": "The passage answers most of the query but conflates two adjacent topics."}

Output ONLY the JSON object. No prose before or after."""

USER_TEMPLATE: str = """\
A person has typed [{query}] into a search engine.

Consider the following passage.
---BEGIN Passage CONTENT---
{document}
---END Passage CONTENT---

Score:"""

# ----- Example B: Resume / JD match (5 classes, 0..4, 3 IDs) --------------
# If your internal data is (job description, resume, 5-point match label),
# comment out Example A above and uncomment the block below.
#
# INPUT_JSONL = "/path/to/internal_resume_jd.jsonl"
# OUTPUT_DIR = "output/internal_resume_jd"
# N_CLASSES = 5
#
# QUERY_FIELD = "job_description"     # or whatever key your JSONL uses
# DOC_FIELD   = "resume_text"
# LABEL_FIELD = "match_score"         # int in 0..4, or None
# PASSTHROUGH_FIELDS = ["req_id", "applicant_id", "session_id"]
#
# SYSTEM_PROMPT = """\
# You are a recruiter evaluating how well a candidate resume matches a job \
# description. Provide a score on an integer scale of 0 to 4:
#
# 4 = Excellent match: nearly every key requirement is clearly satisfied.
# 3 = Strong match: most key requirements are satisfied.
# 2 = Moderate match: some key requirements are satisfied.
# 1 = Weak match: few key requirements are satisfied.
# 0 = No match: the resume is unrelated to the job description.
#
# Output ONLY a single integer (0, 1, 2, 3, or 4). No explanation."""
#
# USER_TEMPLATE = """\
# Job description:
# ---BEGIN JD---
# {query}
# ---END JD---
#
# Candidate resume:
# ---BEGIN RESUME---
# {document}
# ---END RESUME---
#
# Score:"""

# ============================== END EDIT_ME ===============================


# Generic label-name fallback for parse_ordinal_label. Only used if the
# model emits prose instead of a digit; first digit wins regardless.
LABEL_NAMES_FALLBACK = [f"class_{i}" for i in range(10)]

MAX_INPUT_TOKENS = 2048


def load_jsonl_dataset(
    path: str,
    query_field: str,
    doc_field: str,
    label_field: Optional[str],
    passthrough_fields: list[str],
    n_classes: int,
) -> list[dict]:
    """Load JSONL with a fully configurable field mapping.

    - `query_field` and `doc_field` are required on every row.
    - `label_field` is optional. If provided and missing on a row, that
      row has no `label` key (metrics will skip it gracefully).
    - `passthrough_fields` is an arbitrary list of additional keys to
      copy verbatim to the output record. Missing fields become empty
      strings so downstream joining is always well-defined.
    """
    samples: list[dict] = []
    with open(path) as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {e}")
            if query_field not in row or doc_field not in row:
                raise KeyError(
                    f"{path}:{line_no} is missing required field "
                    f"'{query_field}' or '{doc_field}'. "
                    f"Got keys: {list(row)}"
                )
            sample: dict = {
                "query": str(row[query_field]),
                "document": str(row[doc_field]),
                "passthrough": {k: row.get(k, "") for k in passthrough_fields},
            }
            if label_field and label_field in row:
                try:
                    y = int(row[label_field])
                except (ValueError, TypeError):
                    raise ValueError(
                        f"{path}:{line_no} label '{row[label_field]}' is not an int"
                    )
                if y < 0 or y >= n_classes:
                    raise ValueError(
                        f"{path}:{line_no} label {y} is out of range [0, {n_classes - 1}]"
                    )
                sample["label"] = y
            samples.append(sample)
    return samples


def verify_tokenizer(tokenizer, model_id: str, n_classes: int) -> dict:
    """Verify that digits 0..n_classes-1 each encode to a single token."""
    label_tokens: dict[int, int] = {}
    all_single = True
    print(f"\nTokenizer verification for {model_id}:", flush=True)

    for digit in [str(d) for d in range(n_classes)]:
        ids = tokenizer.encode(digit, add_special_tokens=False)
        label_tokens[int(digit)] = ids[0]
        is_single = len(ids) == 1
        all_single = all_single and is_single
        status = "OK" if is_single else "MULTI-TOKEN"
        print(f"  '{digit}' -> token_id={ids[0]} ({status})", flush=True)

    print(f"  logprob scoring feasible: {all_single}", flush=True)
    return {"label_token_ids": label_tokens, "all_single": all_single}


def load_model(model_id: str, device: str = "cuda"):
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and device != "cpu" else torch.float32
    print(f"Loading model: {model_id}", flush=True)
    print(f"  dtype: {torch_dtype}, device_map: auto", flush=True)

    load_kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": "auto" if device != "cpu" else None,
    }

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, **load_kwargs,
        )
    except (ImportError, RuntimeError) as e:
        print(f"  trust_remote_code failed ({e.__class__.__name__}), retrying without...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded. Total params: {total_params:,}", flush=True)
    return model, tokenizer


def format_prompt(tokenizer, query: str, document: str,
                  system_prompt: str = SYSTEM_PROMPT) -> str:
    """Render a (system, user) chat into the model's chat template.

    `system_prompt` defaults to the label-only `SYSTEM_PROMPT`. Pass
    `SYSTEM_PROMPT_LABEL_FIRST_REASONING` here when generating the
    label-first-reasoning JSON output.
    """
    user_content = USER_TEMPLATE.format(query=query, document=document)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            # `enable_thinking=False` forces Qwen3 chat templates to skip the
            # internal scratchpad block. We always want a clean answer-only
            # response in zero-shot to keep cost / latency comparable.
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)
    return f"{system_prompt}\n\n{user_content}"


def parse_label_from_json(text: str, n_classes: int) -> tuple[int, str]:
    """Parse `{"label": N, "reasoning": "..."}` from a possibly-truncated string.

    The strategy in priority order:
        1. Try strict JSON parse. Accept `label` if it's an int in range,
           or a digit-string in range.
        2. Fall back to the first digit appearing AFTER the literal
           substring "label" in the lowercased text. Catches truncated
           or trailing-text JSON like `{"label": 2, "reasoning":` (cut off).
        3. Last resort: first digit anywhere in the text. Returns -1
           only if the model emitted no digit at all.

    Returns:
        (label, reasoning). `reasoning` may be empty if the model
        didn't include it or the JSON was truncated mid-string.
    """
    text = text.strip()
    label = -1
    reasoning = ""

    # (1) strict JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            cand = obj.get("label")
            if isinstance(cand, int) and 0 <= cand < n_classes:
                label = cand
            elif isinstance(cand, str) and cand.strip().isdigit():
                v = int(cand.strip())
                if 0 <= v < n_classes:
                    label = v
            r = obj.get("reasoning")
            if isinstance(r, str):
                reasoning = r
    except (json.JSONDecodeError, ValueError):
        pass

    # (2) fallback: first digit after "label"
    if label < 0:
        idx = text.lower().find("label")
        scan_from = idx if idx >= 0 else 0
        for ch in text[scan_from:]:
            if ch.isdigit():
                v = int(ch)
                if 0 <= v < n_classes:
                    label = v
                break

    return label, reasoning


def predict_argmax(model, tokenizer, query, document, device="cuda", max_new_tokens=16):
    prompt = format_prompt(tokenizer, query, document)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                    truncation=True, max_length=MAX_INPUT_TOKENS)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generated_ids = outputs[0, input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    label = parse_ordinal_label(generated_text)
    return {
        "pred_label": label,
        "generated_text": generated_text[:200],
        "mode": "argmax",
    }


def predict_label_first_reasoning(model, tokenizer, query, document, device="cuda",
                                  max_new_tokens=256, n_classes=4):
    """Generate a label-first JSON response with reasoning, plus cost stats.

    Used for the cost / latency demo on datasets where stakeholders care
    about the price of running a "reasoning" output rather than a single
    digit. The output schema mirrors the GPT-5.1 teacher format:

        {"label": N, "reasoning": "..."}

    For each sample we record:
        gen_time_ms        wall-clock for `model.generate(...)`, GPU-synced
        completion_tokens  number of tokens in the generated answer
        prompt_tokens      number of tokens in the rendered prompt

    These three fields drive the `metadata.cost_summary` block in the
    saved JSON. Note we do NOT capture per-class first-token logits in
    this mode - if you want EV alongside reasoning, run `--mode logprob`
    on the same data and join by `idx` post-hoc.
    """
    prompt = format_prompt(tokenizer, query, document,
                           system_prompt=SYSTEM_PROMPT_LABEL_FIRST_REASONING)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                    truncation=True, max_length=MAX_INPUT_TOKENS)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    prompt_tokens = int(input_ids.shape[1])

    # Sync before timing so we don't include any deferred work from the
    # previous sample's empty_cache or kernel launch.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_time_ms = (time.perf_counter() - t0) * 1000.0

    generated_ids = outputs[0, input_ids.shape[1]:]
    completion_tokens = int(generated_ids.shape[0])
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    label, reasoning = parse_label_from_json(generated_text, n_classes=n_classes)

    return {
        "pred_label": label,
        "reasoning": reasoning[:1500],          # cap for storage; full text preserved in generated_text
        "generated_text": generated_text[:2000],
        "mode": "label-first-reasoning",
        "gen_time_ms": round(gen_time_ms, 2),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
    }


def predict_logprob(model, tokenizer, query, document, device="cuda",
                    label_token_ids=None, n_classes=4):
    prompt = format_prompt(tokenizer, query, document)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                    truncation=True, max_length=MAX_INPUT_TOKENS)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    if label_token_ids is None:
        label_token_ids = {}
        for digit in range(n_classes):
            ids = tokenizer.encode(str(digit), add_special_tokens=False)
            label_token_ids[digit] = ids[0]

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    first_token_logits = outputs.scores[0][0]
    tids = [label_token_ids[i] for i in range(n_classes)]
    label_logits = torch.tensor([first_token_logits[t].item() for t in tids])
    label_probs = F.softmax(label_logits, dim=-1).tolist()
    ev_score = sum(i * p for i, p in enumerate(label_probs))
    argmax_label = int(torch.argmax(label_logits).item())

    return {
        "pred_label": argmax_label,
        "ev_score": round(ev_score, 4),
        "label_probs": [round(p, 4) for p in label_probs],
        "generated_text": str(argmax_label),
        "mode": "logprob",
    }


def parse_ordinal_label(text: str) -> int:
    """Return the first digit character found in `text`, else -1.

    Works for any N_CLASSES since we only take the raw digit. Range
    validation against N_CLASSES is handled outside this function.
    """
    text = text.strip()
    for char in text:
        if char.isdigit():
            return int(char)
    return -1


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot SLM evaluation on arbitrary JSONL data")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", default=INPUT_JSONL,
                        help="Override EDIT_ME INPUT_JSONL. Required if template default is None.")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--mode", default="logprob",
                        choices=["argmax", "logprob", "label-first-reasoning"],
                        help=("argmax: parse first generated digit. "
                              "logprob: 1-token generation, EV from per-class first-token logits. "
                              "label-first-reasoning: JSON output {label, reasoning} with "
                              "per-sample latency + token counts."))
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help=("Only used in label-first-reasoning mode. Default 256 "
                              "(covers the GPT-5.1 teacher p99=236 on resume-jd-match)."))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-classes", type=int, default=N_CLASSES)
    args = parser.parse_args()

    if not args.input:
        raise SystemExit(
            "No input file. Set INPUT_JSONL in the EDIT_ME block or pass --input."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_jsonl_dataset(
        args.input,
        query_field=QUERY_FIELD,
        doc_field=DOC_FIELD,
        label_field=LABEL_FIELD,
        passthrough_fields=PASSTHROUGH_FIELDS,
        n_classes=args.n_classes,
    )
    print(f"Loaded {len(samples)} samples from {args.input}", flush=True)
    print(f"  n_classes: {args.n_classes}", flush=True)
    print(f"  query field: {QUERY_FIELD!r}", flush=True)
    print(f"  doc field:   {DOC_FIELD!r}", flush=True)
    print(f"  label field: {LABEL_FIELD!r}", flush=True)
    print(f"  passthrough: {PASSTHROUGH_FIELDS}", flush=True)

    if args.max_samples and args.max_samples < len(samples):
        random.seed(args.seed)
        random.shuffle(samples)
        samples = samples[:args.max_samples]
        print(f"Sampled {len(samples)} (seed={args.seed})", flush=True)

    model, tokenizer = load_model(args.model, args.device)
    tok_info = verify_tokenizer(tokenizer, args.model, args.n_classes)
    if args.mode == "logprob" and not tok_info["all_single"]:
        print("WARNING: not all digits are single tokens. Consider --mode argmax.", flush=True)
    label_token_ids = tok_info["label_token_ids"]
    device = next(model.parameters()).device

    results: list[dict] = []
    errors = 0
    start_time = time.time()

    for i, sample in enumerate(samples):
        try:
            if args.mode == "logprob":
                res = predict_logprob(
                    model=model, tokenizer=tokenizer,
                    query=sample["query"], document=sample["document"],
                    device=str(device), label_token_ids=label_token_ids,
                    n_classes=args.n_classes,
                )
            elif args.mode == "label-first-reasoning":
                res = predict_label_first_reasoning(
                    model=model, tokenizer=tokenizer,
                    query=sample["query"], document=sample["document"],
                    device=str(device),
                    max_new_tokens=args.max_new_tokens,
                    n_classes=args.n_classes,
                )
            else:
                res = predict_argmax(
                    model=model, tokenizer=tokenizer,
                    query=sample["query"], document=sample["document"],
                    device=str(device),
                )
            result: dict = {
                "idx": i,
                "pred_label": res["pred_label"],
                "generated_text": res.get("generated_text", ""),
                "mode": args.mode,
            }
            result.update(sample.get("passthrough", {}))
            if "label" in sample:
                result["true_label"] = sample["label"]
            if args.mode == "logprob":
                result["ev_score"] = res.get("ev_score")
                result["label_probs"] = res.get("label_probs")
            elif args.mode == "label-first-reasoning":
                # cost / latency fields drive metadata.cost_summary at the end
                result["reasoning"] = res.get("reasoning", "")
                result["gen_time_ms"] = res.get("gen_time_ms")
                result["completion_tokens"] = res.get("completion_tokens")
                result["prompt_tokens"] = res.get("prompt_tokens")

        except Exception as e:
            result = {
                "idx": i,
                "pred_label": -1,
                "error": str(e),
                "mode": args.mode,
            }
            result.update(sample.get("passthrough", {}))
            if "label" in sample:
                result["true_label"] = sample["label"]
            errors += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results.append(result)

        if torch.cuda.is_available() and (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

        if i < 5:
            print(f"  [debug {i}] true={result.get('true_label', '-')}, "
                  f"pred={result['pred_label']}, "
                  f"gen='{result.get('generated_text', '')[:40]}'", flush=True)

        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            print(f"  [{i+1}/{len(samples)}] {rate:.2f} samples/s, {errors} errors", flush=True)

    elapsed = time.time() - start_time

    y_true = [r["true_label"] for r in results
              if r.get("pred_label", -1) >= 0 and "true_label" in r]
    y_pred = [r["pred_label"] for r in results
              if r.get("pred_label", -1) >= 0 and "true_label" in r]
    metrics = None
    if y_true:
        metrics = full_eval(y_true, y_pred, n_classes=args.n_classes)
        model_short = args.model.split("/")[-1]
        print_eval(metrics, f"{model_short} zero-shot ({args.mode}) on {Path(args.input).name}")

    # Cost / latency aggregation - only meaningful for label-first-reasoning
    # because the other two modes don't capture per-sample timing.
    cost_summary = None
    if args.mode == "label-first-reasoning":
        gens   = [r.get("gen_time_ms")       for r in results if r.get("gen_time_ms")       is not None]
        comps  = [r.get("completion_tokens") for r in results if r.get("completion_tokens") is not None]
        prompts = [r.get("prompt_tokens")    for r in results if r.get("prompt_tokens")     is not None]

        def _stats(xs: list[float]) -> dict:
            if not xs:
                return {}
            xs_sorted = sorted(xs)
            n = len(xs_sorted)
            return {
                "n":    n,
                "mean": round(sum(xs_sorted) / n, 2),
                "p50":  xs_sorted[n // 2],
                "p90":  xs_sorted[min(n - 1, int(n * 0.9))],
                "p99":  xs_sorted[min(n - 1, int(n * 0.99))],
                "max":  xs_sorted[-1],
            }

        cost_summary = {
            "gen_time_ms":              _stats(gens),
            "completion_tokens":        _stats(comps),
            "prompt_tokens":            _stats(prompts),
            "total_gen_time_s":         round(sum(gens) / 1000.0, 1) if gens else None,
            "throughput_samples_per_s": round(len(gens) / (sum(gens) / 1000.0), 3) if gens else None,
        }
        print(f"\n=== Cost / latency summary (label-first-reasoning) ===", flush=True)
        if cost_summary["gen_time_ms"]:
            g = cost_summary["gen_time_ms"]
            c = cost_summary["completion_tokens"]
            print(f"  per-sample latency (ms): mean={g['mean']} p50={g['p50']} p90={g['p90']} p99={g['p99']} max={g['max']}", flush=True)
            print(f"  completion_tokens:       mean={c['mean']} p50={c['p50']} p90={c['p90']} p99={c['p99']} max={c['max']}", flush=True)
            print(f"  throughput:              {cost_summary['throughput_samples_per_s']} samples/s", flush=True)

    stem = Path(args.input).stem
    model_short = args.model.replace("/", "_")
    output_path = output_dir / f"zeroshot_{model_short}_{args.mode}_{stem}.json"
    payload = {
        "metadata": {
            "model":              args.model,
            "mode":               args.mode,
            "input_file":         args.input,
            "output_dir":         str(output_dir),
            "max_samples":        args.max_samples,
            "seed":               args.seed,
            "timestamp":          datetime.now(timezone.utc).isoformat(),
            "errors":             errors,
            "n_samples":          len(results),
            "n_classes":          args.n_classes,
            "query_field":        QUERY_FIELD,
            "doc_field":          DOC_FIELD,
            "label_field":        LABEL_FIELD,
            "passthrough_fields": PASSTHROUGH_FIELDS,
            "fine_tuned":         False,
            "cost_summary":       cost_summary,
            "max_new_tokens":     args.max_new_tokens if args.mode == "label-first-reasoning" else None,
        },
        "results": results,
        "metrics": metrics,
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print(f"\nDone in {elapsed:.1f}s ({len(results)} samples)", flush=True)
    print(f"Errors: {errors}", flush=True)
    print(f"Saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
