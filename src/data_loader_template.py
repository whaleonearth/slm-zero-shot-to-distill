"""Standard JSONL loader TEMPLATE.

Maps any user-supplied JSONL into the canonical schema used by every step
in this repo. Copy this file to a new name (e.g. `data_loader_mydata.py`)
before editing. Do NOT edit this template in place.

Canonical schema (one record per line):

    {
        "idx":         int,             # row index, stable across splits
        "input_text":  str,             # the full prompt context (query + doc / resume + jd / etc.)
        "label":       int | None,      # ordinal gold label, or None if unlabeled
        "ids":         dict[str, str],  # optional pass-through fields (query_id, doc_id, ...)
    }

Every other script in this repo (`steps/03_zero_shot_eval`, `steps/04_distill_dora`,
`steps/07_eval_adapter`) reads JSONL in this schema. Keep it stable.

Usage:
    cp src/data_loader_template.py src/data_loader_mydata.py
    # edit the EDIT_ME block in the new file
    python3 src/data_loader_mydata.py --input raw.jsonl --output canonical.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator


# ============================================================================
# EDIT_ME: map your raw JSONL fields to the canonical schema
# ============================================================================

# Field names in your raw JSONL.
RAW_QUERY_FIELD = "query"
RAW_DOC_FIELD = "passage"
RAW_LABEL_FIELD = "relevance"
RAW_ID_FIELDS = ["query_id", "doc_id"]  # passed through as `ids`

# How many ordinal classes (3, 4, 5).
N_CLASSES = 4

# Prompt template — edit to match your domain.
INPUT_TEMPLATE = (
    "Query: {query}\n"
    "Passage: {passage}\n"
    "Rate the relevance of the passage to the query on a 0-3 scale "
    "(0=irrelevant, 1=marginal, 2=relevant, 3=perfectly relevant)."
)

# ============================================================================
# Loader implementation (usually no need to edit below this line)
# ============================================================================


def load_raw(path: Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def to_canonical(raw: dict, idx: int) -> dict:
    input_text = INPUT_TEMPLATE.format(
        query=raw[RAW_QUERY_FIELD],
        passage=raw[RAW_DOC_FIELD],
    )
    label = raw.get(RAW_LABEL_FIELD)
    if label is not None:
        label = int(label)
        if not (0 <= label < N_CLASSES):
            raise ValueError(
                f"Row {idx}: label {label} out of range for N_CLASSES={N_CLASSES}"
            )
    ids = {k: raw[k] for k in RAW_ID_FIELDS if k in raw}
    return {"idx": idx, "input_text": input_text, "label": label, "ids": ids}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="raw JSONL file")
    p.add_argument("--output", type=Path, required=True, help="canonical JSONL")
    p.add_argument("--limit", type=int, default=None, help="limit N rows for smoke testing")
    args = p.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_unlabeled = 0
    label_counts: dict[int, int] = {}
    with open(args.output, "w") as out:
        for idx, raw in enumerate(load_raw(args.input)):
            if args.limit is not None and idx >= args.limit:
                break
            rec = to_canonical(raw, idx)
            out.write(json.dumps(rec) + "\n")
            n_written += 1
            if rec["label"] is None:
                n_unlabeled += 1
            else:
                label_counts[rec["label"]] = label_counts.get(rec["label"], 0) + 1

    print(f"Wrote {n_written} rows to {args.output}")
    print(f"Unlabeled: {n_unlabeled}")
    print(f"Label distribution: {dict(sorted(label_counts.items()))}")


if __name__ == "__main__":
    main()
