"""
Zero-shot downstream benchmark & inference micro-benchmark suite for PILON-R
and reference HuggingFace causal LMs (e.g., GPT-2).

Supports:
- Multiple-choice log-likelihood tasks: HellaSwag, ARC-Easy, PIQA
- Next-word completion task: LAMBADA OpenAI (exact-match accuracy & word PPL)
- Inference speed benchmark (--bench-infer): prefill tok/s, autoregressive decode
  tok/s & ms/tok, peak VRAM
- Offline folded vs unfolded PILON comparison (--compare-fold)

Example:
    python scripts/benchmark_zeroshot.py \
        --pilon-ckpt outputs/48m_pilon_native/final_model.pt \
        --hf-model gpt2 \
        --fold low_rank --compare-fold --bench-infer \
        --limit 200 --output outputs/h1_zeroshot_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pilon_r.core.model import PILONTransformer, create_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_amp_dtype(precision: str, device: str) -> Optional[torch.dtype]:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    if precision == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if precision == "fp16":
        return torch.float16
    return None


def autocast_ctx(amp_dtype: Optional[torch.dtype], device: str):
    if amp_dtype is None or not device.startswith("cuda"):
        return nullcontext()
    return torch.autocast("cuda", dtype=amp_dtype)


def sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def get_logits(model, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    if isinstance(out, dict):
        return out["logits"]
    return out.logits


def get_tokenizer(tokenizer_path: Optional[str] = None):
    from transformers import AutoTokenizer

    src = tokenizer_path if tokenizer_path else "gpt2"
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_pilon_model(ckpt_path: str, device: str) -> Tuple[PILONTransformer, int, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    model = create_model(config)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "attention_type": config.attention_type,
        "ffn_type": config.ffn_type,
        "max_seq_len": config.max_seq_len,
        "step": ckpt.get("step"),
    }
    return model, n_params, meta


def load_hf_model(model_id: str, device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "model_id": model_id,
        "max_seq_len": getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 1024)),
    }
    return model, n_params, meta


# ---------------------------------------------------------------------------
# Scoring routines
# ---------------------------------------------------------------------------

def _tokenize_pair(tokenizer, prefix: str, continuation: str, max_seq_len: int) -> Tuple[List[int], List[int]]:
    """Tokenize (prefix, continuation) preserving exact BPE boundary spacing."""
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix + continuation, add_special_tokens=False)
    if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        cont_ids = full_ids[len(prefix_ids) :]
    else:
        # Fallback if BPE merges across boundary
        cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
        full_ids = prefix_ids + cont_ids

    if not cont_ids:
        cont_ids = [tokenizer.eos_token_id]
        full_ids = prefix_ids + cont_ids

    if len(full_ids) > max_seq_len:
        # Left-truncate prefix, always keep the continuation intact
        keep_cont = cont_ids[-max_seq_len + 1 :] if len(cont_ids) >= max_seq_len else cont_ids
        keep_prefix = prefix_ids[-(max_seq_len - len(keep_cont)) :]
        full_ids = keep_prefix + keep_cont
        cont_ids = keep_cont
    return full_ids, cont_ids


@torch.inference_mode()
def score_continuations(
    model,
    tokenizer,
    pairs: List[Tuple[str, str]],
    batch_size: int,
    max_seq_len: int,
    device: str,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[List[float], List[int]]:
    """Compute exact sum log-prob and token count for each (prefix, continuation) pair."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    encoded: List[Tuple[int, List[int], int]] = []
    for idx, (prefix, cont) in enumerate(pairs):
        full_ids, cont_ids = _tokenize_pair(tokenizer, prefix, cont, max_seq_len)
        encoded.append((idx, full_ids, len(cont_ids)))

    # Sort by length descending to minimize padding waste
    encoded.sort(key=lambda x: len(x[1]), reverse=True)
    sum_logprobs = [0.0] * len(pairs)
    cont_lens = [0] * len(pairs)

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(len(x[1]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for bi, (_, seq, _) in enumerate(chunk):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)

        with autocast_ctx(amp_dtype, device):
            logits = get_logits(model, input_ids, attention_mask=attn_mask)
            log_probs = F.log_softmax(logits.float(), dim=-1)

        for bi, (orig_idx, seq, c_len) in enumerate(chunk):
            seq_len = len(seq)
            c_start = seq_len - c_len
            # Position p's logit predicts token p+1
            pred_start = max(0, c_start - 1)
            pred_end = seq_len - 1
            if pred_end <= pred_start:
                sum_logprobs[orig_idx] = 0.0
                cont_lens[orig_idx] = 0
                continue
            target_ids = input_ids[bi, pred_start + 1 : pred_end + 1]
            lp = log_probs[bi, pred_start:pred_end, :].gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
            sum_logprobs[orig_idx] = float(lp.sum().item())
            cont_lens[orig_idx] = int(target_ids.numel())

    return sum_logprobs, cont_lens


def eval_mc_task(
    model,
    tokenizer,
    examples: List[Dict[str, Any]],
    batch_size: int,
    max_seq_len: int,
    device: str,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    """Evaluate a multiple-choice task with raw `acc` and length-normalized `acc_norm`."""
    pairs: List[Tuple[str, str]] = []
    char_lens: List[int] = []
    offsets: List[Tuple[int, int, int]] = []
    for ex in examples:
        start = len(pairs)
        ctx = ex["ctx"]
        choices = ex["choices"]
        for ch in choices:
            pairs.append((ctx, ch))
            char_lens.append(max(1, len(ch.strip())))
        offsets.append((start, len(choices), ex["label"]))

    scores, tok_lens = score_continuations(model, tokenizer, pairs, batch_size, max_seq_len, device, amp_dtype)
    correct_raw = 0
    correct_norm = 0
    for start, n_ch, label in offsets:
        raw_s = scores[start : start + n_ch]
        norm_s = [scores[start + j] / char_lens[start + j] for j in range(n_ch)]
        if max(range(n_ch), key=lambda j: raw_s[j]) == label:
            correct_raw += 1
        if max(range(n_ch), key=lambda j: norm_s[j]) == label:
            correct_norm += 1

    n = max(1, len(offsets))
    return {
        "n": len(offsets),
        "acc": correct_raw / n,
        "acc_norm": correct_norm / n,
    }


@torch.inference_mode()
def eval_lambada(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int,
    max_seq_len: int,
    device: str,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    """Evaluate LAMBADA OpenAI last-word exact-match accuracy and perplexity."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    encoded: List[Tuple[int, List[int], int]] = []
    for idx, text in enumerate(texts):
        stripped = text.rstrip()
        split_at = stripped.rfind(" ")
        if split_at <= 0:
            continue
        prefix = stripped[:split_at]
        target = stripped[split_at:]  # includes leading space
        full_ids, cont_ids = _tokenize_pair(tokenizer, prefix, target, max_seq_len)
        encoded.append((idx, full_ids, len(cont_ids)))

    encoded.sort(key=lambda x: len(x[1]), reverse=True)
    exact_matches = 0
    total_nll = 0.0
    total_words = 0

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(len(x[1]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for bi, (_, seq, _) in enumerate(chunk):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)

        with autocast_ctx(amp_dtype, device):
            logits = get_logits(model, input_ids, attention_mask=attn_mask)
            log_probs = F.log_softmax(logits.float(), dim=-1)

        for bi, (_, seq, c_len) in enumerate(chunk):
            seq_len = len(seq)
            c_start = seq_len - c_len
            pred_start = max(0, c_start - 1)
            pred_end = seq_len - 1
            if pred_end <= pred_start:
                continue
            target_ids = input_ids[bi, pred_start + 1 : pred_end + 1]
            pred_ids = log_probs[bi, pred_start:pred_end, :].argmax(dim=-1)
            if bool((pred_ids == target_ids).all().item()):
                exact_matches += 1
            lp = log_probs[bi, pred_start:pred_end, :].gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
            total_nll -= float(lp.sum().item())
            total_words += 1

    n = max(1, total_words)
    mean_nll = total_nll / n
    return {
        "n": total_words,
        "acc": exact_matches / n,
        "ppl": math.exp(min(mean_nll, 100.0)),
    }


# ---------------------------------------------------------------------------
# Dataset loaders (streaming so benchmarks start fast)
# ---------------------------------------------------------------------------

def load_task_examples(task: str, limit: int):
    from datasets import load_dataset

    def _take(ds):
        items = []
        for ex in ds:
            items.append(ex)
            if limit > 0 and len(items) >= limit:
                break
        return items

    if task == "hellaswag":
        raw = _take(load_dataset("Rowan/hellaswag", split="validation", streaming=True))
        return [
            {
                "ctx": (ex["ctx_a"] + " " + ex["ctx_b"].capitalize()).strip(),
                "choices": [" " + end.strip() for end in ex["endings"]],
                "label": int(ex["label"]),
            }
            for ex in raw
        ]
    if task == "arc_easy":
        raw = _take(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test", streaming=True))
        examples = []
        for ex in raw:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            key = ex["answerKey"]
            if key not in labels:
                continue
            examples.append({
                "ctx": f"Question: {ex['question'].strip()}\nAnswer:",
                "choices": [" " + t.strip() for t in texts],
                "label": labels.index(key),
            })
        return examples
    if task == "piqa":
        raw = _take(load_dataset("baber/piqa", split="validation", streaming=True))
        return [
            {
                "ctx": f"Question: {ex['goal'].strip()}\nAnswer:",
                "choices": [" " + ex["sol1"].strip(), " " + ex["sol2"].strip()],
                "label": int(ex["label"]),
            }
            for ex in raw
        ]
    if task == "lambada":
        raw = _take(load_dataset("EleutherAI/lambada_openai", "en", split="test", streaming=True))
        return [ex["text"] for ex in raw]
    raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------------
# Inference micro-benchmark
# ---------------------------------------------------------------------------

@torch.inference_mode()
def bench_inference(
    model,
    device: str,
    amp_dtype: Optional[torch.dtype],
    prefill_bs: int = 4,
    prefill_seq: int = 512,
    prefill_iters: int = 10,
    decode_prompt_len: int = 32,
    decode_new_tokens: int = 128,
    decode_runs: int = 3,
    is_pilon: bool = False,
    use_cuda_graph: bool = True,
) -> Dict[str, float]:
    model.eval()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Derive vocab_size and pad token from model config (supports non-GPT-2 models like SmolLM2)
    m_cfg = getattr(model, "config", None)
    vocab_size = int(getattr(m_cfg, "vocab_size", 50257))
    raw_eos = getattr(m_cfg, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        pad_id = int(raw_eos[0]) if raw_eos else vocab_size - 1
    elif raw_eos is not None:
        pad_id = int(raw_eos)
    else:
        pad_id = vocab_size - 1

    # 1. Prefill benchmark
    x_pre = torch.randint(0, vocab_size, (prefill_bs, prefill_seq), device=device)
    for _ in range(3):
        with autocast_ctx(amp_dtype, device):
            _ = get_logits(model, x_pre)
    sync_cuda(device)
    t0 = time.perf_counter()
    for _ in range(prefill_iters):
        with autocast_ctx(amp_dtype, device):
            _ = get_logits(model, x_pre)
    sync_cuda(device)
    pre_dt = max(1e-6, time.perf_counter() - t0)
    prefill_tok_s = (prefill_iters * prefill_bs * prefill_seq) / pre_dt

    # 2. Autoregressive decode benchmark (B=1, greedy, KV/recurrent cache)
    prompt = torch.randint(0, vocab_size, (1, decode_prompt_len), device=device)
    prec_str = "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")

    def _run_gen():
        if is_pilon:
            _ = model.generate(
                prompt,
                max_new_tokens=decode_new_tokens,
                do_sample=False,
                precision=prec_str,
                use_cuda_graph=use_cuda_graph,
            )
        else:
            with autocast_ctx(amp_dtype, device):
                _ = model.generate(
                    prompt,
                    max_new_tokens=decode_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )

    # Warmup
    _run_gen()
    sync_cuda(device)
    t0 = time.perf_counter()
    for _ in range(decode_runs):
        _run_gen()
    sync_cuda(device)
    dec_dt = max(1e-6, time.perf_counter() - t0)
    decode_tok_s = (decode_runs * decode_new_tokens) / dec_dt
    ms_per_tok = 1000.0 / max(1e-6, decode_tok_s)
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0

    return {
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "decode_ms_per_tok": ms_per_tok,
        "peak_vram_gb": peak_vram_gb,
    }


def _check_fold_parity(
    model: PILONTransformer,
    device: str,
    amp_dtype: Optional[torch.dtype],
    fold_mode: str,
) -> Tuple[float, float]:
    model.eval()
    model.unfold_for_inference()
    vocab_n = int(getattr(model.config, "vocab_size", 50257))
    x = torch.randint(0, vocab_n, (2, 128), device=device)
    with torch.inference_mode(), autocast_ctx(amp_dtype, device):
        ref = get_logits(model, x).float()
    model.fold_for_inference(mode=fold_mode)
    with torch.inference_mode(), autocast_ctx(amp_dtype, device):
        folded = get_logits(model, x).float()
    diff = (ref - folded).abs()
    return float(diff.max().item()), float(diff.mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot & inference benchmark suite for PILON-R vs HF models")
    parser.add_argument("--pilon-ckpt", type=str, default=None, help="Path to PILON checkpoint (.pt)")
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Optional custom tokenizer path")
    parser.add_argument("--hf-model", type=str, default=None, help="HuggingFace model id (e.g. gpt2)")
    parser.add_argument("--tasks", type=str, default="hellaswag,arc_easy,piqa,lambada")
    parser.add_argument("--limit", type=int, default=200, help="Max examples per task (0 = full split)")
    parser.add_argument("--fold", type=str, default="low_rank", choices=["none", "low_rank", "auto", "dense"])
    parser.add_argument("--compare-fold", action="store_true", help="Benchmark both unfolded and folded PILON")
    parser.add_argument("--bench-infer", action="store_true", help="Run prefill & autoregressive decode speed benchmarks")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA-graph decode for PILON")
    parser.add_argument("--output", type=str, default="outputs/h1_zeroshot_benchmark.json")
    args = parser.parse_args()

    if not args.pilon_ckpt and not args.hf_model:
        raise ValueError("Provide at least one of --pilon-ckpt or --hf-model")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    amp_dtype = resolve_amp_dtype(args.precision, device)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    tokenizer = get_tokenizer(args.tokenizer_path)

    # Pre-load datasets once so both models are scored on identical examples
    loaded_tasks: Dict[str, Any] = {}
    for task in tasks:
        print(f"Loading task dataset: {task} (limit={args.limit})...")
        loaded_tasks[task] = load_task_examples(task, args.limit)

    report: Dict[str, Any] = {
        "tasks": tasks,
        "limit": args.limit,
        "precision": args.precision,
        "models": {},
    }

    # --- Evaluate PILON checkpoint ---
    if args.pilon_ckpt:
        print(f"\nLoading PILON checkpoint: {args.pilon_ckpt}")
        pilon_model, pilon_params, pilon_meta = load_pilon_model(args.pilon_ckpt, device)
        max_len = min(args.max_seq_len, pilon_meta["max_seq_len"])
        pilon_entry: Dict[str, Any] = {
            "source": args.pilon_ckpt,
            "params": pilon_params,
            "meta": pilon_meta,
            "fold_mode": args.fold,
            "benchmarks": {},
        }

        if args.bench_infer and args.compare_fold:
            print("Benchmarking PILON (unfolded)...")
            pilon_model.unfold_for_inference()
            pilon_entry["inference_unfolded"] = bench_inference(
                pilon_model, device, amp_dtype, is_pilon=True, use_cuda_graph=not args.no_cuda_graph
            )

        if args.fold != "none":
            max_diff, mean_diff = _check_fold_parity(pilon_model, device, amp_dtype, args.fold)
            pilon_entry["fold_parity"] = {"max_abs_diff": max_diff, "mean_abs_diff": mean_diff}
            print(f"Folded PILON (mode={args.fold}) parity: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        if args.bench_infer:
            label = f"folded:{args.fold}" if args.fold != "none" else "unfolded"
            print(f"Benchmarking PILON ({label})...")
            inf = bench_inference(
                pilon_model, device, amp_dtype, is_pilon=True, use_cuda_graph=not args.no_cuda_graph
            )
            pilon_entry["inference"] = inf
            if args.compare_fold and "inference_unfolded" in pilon_entry:
                u = pilon_entry["inference_unfolded"]
                pilon_entry["fold_speedup"] = {
                    "prefill_x": inf["prefill_tok_s"] / max(1e-6, u["prefill_tok_s"]),
                    "decode_x": inf["decode_tok_s"] / max(1e-6, u["decode_tok_s"]),
                }

        for task in tasks:
            print(f"Scoring PILON on {task}...")
            if task == "lambada":
                pilon_entry["benchmarks"][task] = eval_lambada(
                    pilon_model, tokenizer, loaded_tasks[task], args.batch_size, max_len, device, amp_dtype
                )
            else:
                pilon_entry["benchmarks"][task] = eval_mc_task(
                    pilon_model, tokenizer, loaded_tasks[task], args.batch_size, max_len, device, amp_dtype
                )

        report["models"]["pilon"] = pilon_entry
        del pilon_model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # --- Evaluate HF reference model ---
    if args.hf_model:
        print(f"\nLoading HF reference model: {args.hf_model}")
        hf_tok = get_tokenizer(args.hf_model)
        hf_model, hf_params, hf_meta = load_hf_model(args.hf_model, device)
        max_len = min(args.max_seq_len, hf_meta["max_seq_len"])
        hf_entry: Dict[str, Any] = {
            "source": args.hf_model,
            "params": hf_params,
            "meta": hf_meta,
            "benchmarks": {},
        }

        if args.bench_infer:
            print(f"Benchmarking {args.hf_model}...")
            hf_entry["inference"] = bench_inference(hf_model, device, amp_dtype, is_pilon=False)

        for task in tasks:
            print(f"Scoring {args.hf_model} on {task}...")
            if task == "lambada":
                hf_entry["benchmarks"][task] = eval_lambada(
                    hf_model, hf_tok, loaded_tasks[task], args.batch_size, max_len, device, amp_dtype
                )
            else:
                hf_entry["benchmarks"][task] = eval_mc_task(
                    hf_model, hf_tok, loaded_tasks[task], args.batch_size, max_len, device, amp_dtype
                )

        report["models"][args.hf_model] = hf_entry
        del hf_model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # --- Save JSON ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # --- Print Summary Table ---
    print("\n" + "=" * 80)
    print(f"Zero-Shot & Inference Benchmark Summary (limit={args.limit}, precision={args.precision})")
    print("=" * 80)
    header = "| Model | Params | " + " | ".join(tasks) + " |"
    sep = "|---|---:|" + "|".join(["---:"] * len(tasks)) + "|"
    print(header)
    print(sep)
    for name, entry in report["models"].items():
        cells = []
        for task in tasks:
            res = entry["benchmarks"].get(task, {})
            if task == "lambada":
                cells.append(f"{res.get('acc', 0.0)*100:.1f}% (ppl {res.get('ppl', 0.0):.1f})")
            else:
                cells.append(f"{res.get('acc_norm', 0.0)*100:.1f}% (raw {res.get('acc', 0.0)*100:.1f}%)")
        print(f"| {name} | {entry['params']:,} | " + " | ".join(cells) + " |")

    if args.bench_infer:
        print("\nInference Micro-Benchmark (Prefill B=4x512, Decode B=1 32->+128):")
        print("| Variant | Prefill tok/s | Decode tok/s | Decode ms/tok | Peak VRAM (GB) |")
        print("|---|---:|---:|---:|---:|")
        for name, entry in report["models"].items():
            if "inference_unfolded" in entry:
                u = entry["inference_unfolded"]
                print(
                    f"| {name} (unfolded) | {u['prefill_tok_s']:,.0f} | {u['decode_tok_s']:.1f} | "
                    f"{u['decode_ms_per_tok']:.2f} | {u['peak_vram_gb']:.2f} |"
                )
            if "inference" in entry:
                inf = entry["inference"]
                lbl = f"{name} (folded:{entry.get('fold_mode')})" if name == "pilon" and entry.get("fold_mode") != "none" else name
                print(
                    f"| {lbl} | {inf['prefill_tok_s']:,.0f} | {inf['decode_tok_s']:.1f} | "
                    f"{inf['decode_ms_per_tok']:.2f} | {inf['peak_vram_gb']:.2f} |"
                )
            if "fold_speedup" in entry:
                sp = entry["fold_speedup"]
                print(f"  -> Fold speedup vs unfolded: prefill={sp['prefill_x']:.2f}x, decode={sp['decode_x']:.2f}x")
    print(f"\nSaved full results to: {out_path}")


if __name__ == "__main__":
    main()
