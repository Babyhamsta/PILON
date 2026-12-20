"""
Pre-tokenize a local Arrow save_to_disk dataset (or HF dataset) into flat
memory-mapped binary token files (`train.bin`, `val.bin`, `meta.json`).

Example:
    python scripts/pretokenize.py --dataset data/fineweb-edu-1mil --output-dir data/fineweb-edu-bin
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pilon_r.core.data import get_tokenizer


def _extract_text(ex) -> str:
    return ex.get("text", ex.get("story", ex.get("content", ""))) or ""


def _encode_batch(tokenizer, texts):
    try:
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)
        input_ids = encoded.get("input_ids") if isinstance(encoded, dict) else encoded["input_ids"]
        if input_ids is not None:
            if input_ids and isinstance(input_ids[0], int):
                return [input_ids]
            return input_ids
    except Exception:
        pass
    return [tokenizer.encode(t, add_special_tokens=False) for t in texts]


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize dataset to flat uint16/uint32 .bin memmap files")
    parser.add_argument("--dataset", type=str, default="data/fineweb-edu-1mil", help="Local save_to_disk path or HF dataset name")
    parser.add_argument("--output-dir", type=str, default="data/fineweb-edu-bin", help="Output directory for train.bin/val.bin/meta.json")
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Optional custom tokenizer path")
    parser.add_argument("--val-docs", type=int, default=10_000, help="Number of leading documents reserved for val.bin")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap on total documents processed")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional cap on total train tokens written")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for fast tokenizer encoding")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = get_tokenizer(args.tokenizer_path)
    vocab_size = len(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    np_dtype = np.uint16 if vocab_size < 65536 else np.uint32
    dtype_str = "uint16" if np_dtype == np.uint16 else "uint32"

    print(f"Tokenizer vocab_size={vocab_size}, eos_id={eos_id}, dtype={dtype_str}")

    if os.path.isdir(args.dataset):
        from datasets import load_from_disk
        ds_obj = load_from_disk(args.dataset)
        if hasattr(ds_obj, "keys"):
            val_ds = ds_obj["validation"] if "validation" in ds_obj else None
            train_ds = ds_obj["train"]
        else:
            val_ds = None
            train_ds = ds_obj
        print(f"Loaded local dataset from {args.dataset} (examples={len(train_ds):,})")
    else:
        from datasets import load_dataset
        train_ds = load_dataset(args.dataset, split="train", streaming=True)
        val_ds = None
        print(f"Streaming dataset {args.dataset} (split=train)")

    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"

    val_tokens = 0
    train_tokens = 0
    val_docs_written = 0
    train_docs_written = 0
    total_docs_seen = 0
    t0 = time.perf_counter()

    def flush(texts, fh):
        if not texts:
            return 0
        batches = _encode_batch(tokenizer, texts)
        flat = []
        for toks in batches:
            if not toks:
                continue
            flat.extend(toks)
            if eos_id is not None and toks[-1] != eos_id:
                flat.append(eos_id)
        if not flat:
            return 0
        arr = np.asarray(flat, dtype=np_dtype)
        arr.tofile(fh)
        return len(arr)

    with open(val_path, "wb") as f_val, open(train_path, "wb") as f_train:
        val_buf = []
        train_buf = []

        if val_ds is not None:
            for ex in val_ds:
                if args.max_docs is not None and total_docs_seen >= args.max_docs:
                    break
                txt = _extract_text(ex)
                if not txt:
                    continue
                val_buf.append(txt)
                val_docs_written += 1
                total_docs_seen += 1
                if len(val_buf) >= args.batch_size:
                    val_tokens += flush(val_buf, f_val)
                    val_buf.clear()
            val_tokens += flush(val_buf, f_val)
            val_buf.clear()

        for ex in train_ds:
            if args.max_docs is not None and total_docs_seen >= args.max_docs:
                break
            if args.max_tokens is not None and train_tokens >= args.max_tokens:
                break
            txt = _extract_text(ex)
            if not txt:
                continue
            total_docs_seen += 1
            if val_ds is None and val_docs_written < args.val_docs:
                val_buf.append(txt)
                val_docs_written += 1
                if len(val_buf) >= args.batch_size:
                    val_tokens += flush(val_buf, f_val)
                    val_buf.clear()
            else:
                train_buf.append(txt)
                train_docs_written += 1
                if len(train_buf) >= args.batch_size:
                    train_tokens += flush(train_buf, f_train)
                    train_buf.clear()
                    if (train_docs_written // args.batch_size) % 20 == 0:
                        dt = max(1e-6, time.perf_counter() - t0)
                        print(
                            f"  docs={total_docs_seen:,} | val_tok={val_tokens:,} | "
                            f"train_tok={train_tokens:,} | {(val_tokens + train_tokens) / dt:,.0f} tok/s",
                            flush=True,
                        )

        val_tokens += flush(val_buf, f_val)
        train_tokens += flush(train_buf, f_train)

    elapsed = time.perf_counter() - t0
    meta = {
        "source_dataset": args.dataset,
        "tokenizer_path": args.tokenizer_path,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "dtype": dtype_str,
        "val_docs": val_docs_written,
        "train_docs": train_docs_written,
        "val_tokens": val_tokens,
        "train_tokens": train_tokens,
    }
    meta_path = out_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"\nDone in {elapsed:.1f}s: "
        f"val={val_tokens:,} tokens ({val_docs_written:,} docs), "
        f"train={train_tokens:,} tokens ({train_docs_written:,} docs) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
