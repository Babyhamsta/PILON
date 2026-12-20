"""
Zero-training reference benchmark for pretrained GPT-2 on the exact same
validation split used by PILON-R (supports both pre-tokenized .bin memmap dirs
and local Arrow save_to_disk / HF datasets).

Example:
    python scripts/benchmark_gpt2.py --dataset data/fineweb-edu-bin --seq-len 512 --max-batches 100
"""

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pilon_r.core.data import create_dataloader, get_tokenizer, load_text_dataset


def main():
    parser = argparse.ArgumentParser(description="Evaluate pretrained GPT-2 as PILON-R reference baseline")
    parser.add_argument("--model", type=str, default="gpt2", help="HuggingFace model id (e.g. gpt2, gpt2-medium)")
    parser.add_argument("--dataset", type=str, default="data/fineweb-edu-1mil", help="Validation dataset path or HF name")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    parser.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size")
    parser.add_argument("--max-batches", type=int, default=100, help="Maximum validation batches")
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="outputs/gpt2_reference.json")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    amp_dtype = None
    if device.startswith("cuda"):
        if args.precision == "bf16":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif args.precision == "fp16":
            amp_dtype = torch.float16

    print(f"Loading tokenizer & validation dataset: {args.dataset}")
    tokenizer = get_tokenizer(None)
    val_ds = load_text_dataset(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        max_seq_len=args.seq_len,
        max_tokens=args.max_batches * args.batch_size * args.seq_len + args.seq_len,
        split="validation",
        streaming=True,
    )
    val_loader = create_dataloader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Loading reference model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    total_nll = 0.0
    total_tokens = 0
    n_batches = 0
    t0 = time.perf_counter()

    ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    with torch.inference_mode(), ctx:
        for batch in val_loader:
            if n_batches >= args.max_batches:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            out = model(input_ids=input_ids, labels=labels)
            n_valid = int((labels[:, 1:] != -100).sum().item())
            if n_valid > 0:
                total_nll += float(out.loss.item()) * n_valid
                total_tokens += n_valid
            n_batches += 1

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 100.0))
    tok_s = total_tokens / elapsed
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0

    results = {
        "model": args.model,
        "params": n_params,
        "dataset": args.dataset,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "batches": n_batches,
        "tokens_evaluated": total_tokens,
        "val_loss": avg_loss,
        "val_ppl": ppl,
        "eval_tok_s": tok_s,
        "peak_vram_gb": peak_vram_gb,
        "precision": args.precision,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"GPT-2 Reference Benchmark ({args.model}, {n_params:,} params)")
    print("=" * 60)
    print(f"  Dataset:   {args.dataset} (validation, {total_tokens:,} tokens)")
    print(f"  Val Loss:  {avg_loss:.4f}")
    print(f"  Val PPL:   {ppl:.2f}")
    print(f"  Speed:     {tok_s:,.0f} tok/s")
    print(f"  Peak VRAM: {peak_vram_gb:.2f} GB")
    print(f"  Saved to:  {out_path}")


if __name__ == "__main__":
    main()
