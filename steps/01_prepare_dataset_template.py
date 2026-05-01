"""Step 01: prepare a dataset TEMPLATE.

Takes a raw JSONL, runs it through the canonical loader, optionally splits
into train/val/test, and pushes to S3 for downstream steps.

Copy to `01_prepare_dataset.py` before editing.

Usage:
    python3 steps/01_prepare_dataset_template.py \\
        --raw-input data/raw/mydata.jsonl \\
        --output-dir output/canonical \\
        --train-frac 0.8 \\
        --val-frac 0.1 \\
        --test-frac 0.1 \\
        --seed 42 \\
        --push-s3
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

# TODO: import your customized loader (after copying data_loader_template.py)
# from src.data_loader_mydata import to_canonical, load_raw
from src.data_loader_template import load_raw, to_canonical


def split(records: list[dict], train_f: float, val_f: float, test_f: float, seed: int):
    assert abs(train_f + val_f + test_f - 1.0) < 1e-6, "fractions must sum to 1"
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    n = len(records)
    n_train = int(n * train_f)
    n_val = int(n * val_f)
    train_ids = set(indices[:n_train])
    val_ids = set(indices[n_train : n_train + n_val])
    train, val, test = [], [], []
    for i, rec in enumerate(records):
        if i in train_ids:
            train.append(rec)
        elif i in val_ids:
            val.append(rec)
        else:
            test.append(rec)
    return train, val, test


def push_to_s3(local_path: Path, bucket: str, prefix: str) -> None:
    s3_uri = f"s3://{bucket}/{prefix}/{local_path.name}"
    print(f"  -> {s3_uri}")
    subprocess.check_call(["aws", "s3", "cp", str(local_path), s3_uri])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--push-s3", action="store_true")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = [to_canonical(r, i) for i, r in enumerate(load_raw(args.raw_input))]
    print(f"Loaded {len(records)} records from {args.raw_input}")

    train, val, test = split(
        records, args.train_frac, args.val_frac, args.test_frac, args.seed
    )
    print(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")

    for name, rows in [("train", train), ("val", val), ("test", test)]:
        out = args.output_dir / f"{name}.jsonl"
        with open(out, "w") as f:
            for rec in rows:
                f.write(json.dumps(rec) + "\n")
        print(f"Wrote {out}")

    if args.push_s3:
        bucket = os.environ.get("S3_BUCKET")
        prefix = os.environ.get("S3_PREFIX", "slm-distill") + "/canonical"
        if not bucket:
            raise RuntimeError("S3_BUCKET not set in environment (.env)")
        for name in ["train", "val", "test"]:
            push_to_s3(args.output_dir / f"{name}.jsonl", bucket, prefix)


if __name__ == "__main__":
    main()
