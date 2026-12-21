"""
One-command Dense -> PILON 3-Stage Distillation CLI (H14).

Example:
    python scripts/distill_hf_to_pilon.py \
        --teacher gpt2 \
        --data-dir data/fineweb-edu-bin \
        --tokens 25000000 \
        --n-primitives 48 --rank 32 --global-bank \
        --composition-type hyper_gate \
        --hybrid-mha-layers 5,11 \
        --cache-dir outputs/h14_cache \
        --output-dir outputs/h14_gpt2_pilon_hyper
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pilon_r.core.data import MemmapTokenDataset
from pilon_r.core.distill import (
    align_attention_layers,
    build_student_config,
    cache_topk_teacher_logits,
    evaluate_student_val_loss,
    svd_transplant_primitive_banks,
    train_distill_stage3,
)
from pilon_r.core.model import create_model
from pilon_r.train import ensure_msvc_env, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description="3-Stage Dense -> PILON Fast Distillation CLI (H14)")
    p.add_argument("--teacher", type=str, required=True, help="HF model ID or local path (e.g. gpt2, HuggingFaceTB/SmolLM2-135M)")
    p.add_argument("--data-dir", type=str, default="data/fineweb-edu-bin", help="Directory containing train.bin and val.bin")
    p.add_argument("--tokens", type=int, default=25_000_000, help="Token budget for Stage 3 distillation")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-primitives", type=int, default=48)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--global-bank", action="store_true")
    p.add_argument("--composition-type", type=str, choices=["static_per_layer", "hyper_gate"], default="hyper_gate")
    p.add_argument("--hybrid-mha-layers", type=str, default=None, help="Comma-separated layer indices using global MHA")
    p.add_argument("--ternary", action="store_true")
    p.add_argument("--activation-bits", type=int, default=8)
    p.add_argument("--stage2-steps", type=int, default=200)
    p.add_argument("--stage2-lr", type=float, default=3e-3)
    p.add_argument("--top-k-logits", type=int, default=32)
    p.add_argument("--cache-dir", type=str, default="outputs/h14_cache")
    p.add_argument("--reuse-cache", action="store_true", help="Reuse existing top-K logit memmap in --cache-dir")
    p.add_argument("--cache-batch-size", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--muon-lr", type=float, default=0.01)
    p.add_argument("--base-lr", type=float, default=3e-4)
    p.add_argument("--kl-weight", type=float, default=0.7)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    set_seed(args.seed)
    ensure_msvc_env()
    t_all = time.perf_counter()

    from transformers import AutoModelForCausalLM

    print(f"=== Loading teacher: {args.teacher} ===", flush=True)
    hf_model = AutoModelForCausalLM.from_pretrained(args.teacher)
    if args.device.startswith("cuda") and torch.cuda.is_bf16_supported():
        hf_model = hf_model.to(dtype=torch.bfloat16)
    hf_model = hf_model.to(args.device).eval()

    mha_layers = None
    if args.hybrid_mha_layers:
        mha_layers = [int(s.strip()) for s in args.hybrid_mha_layers.split(",") if s.strip()]

    student_cfg = build_student_config(
        hf_model,
        max_seq_len=args.seq_len,
        n_primitives=args.n_primitives,
        rank=args.rank,
        top_k=args.top_k,
        global_bank=args.global_bank,
        composition_type=args.composition_type,
        hybrid_mha_layers=mha_layers,
        ternary=args.ternary,
        activation_bits=args.activation_bits,
    )
    student = create_model(student_cfg).to(args.device)
    t_params = sum(param.numel() for param in hf_model.parameters())
    s_params = sum(param.numel() for param in student.parameters())
    print(
        f"Teacher params: {t_params:,} | Student params: {s_params:,} "
        f"({100.0 * (s_params - t_params) / t_params:+.1f}%) | "
        f"MHA layers: {student_cfg.hybrid_mha_layers} | "
        f"comp={student_cfg.primitive_config.composition_type}, "
        f"P={args.n_primitives}, r={args.rank}, global={args.global_bank}",
        flush=True,
    )

    data_dir = Path(args.data_dir)
    train_ds = MemmapTokenDataset(str(data_dir / "train.bin"), max_seq_len=student_cfg.max_seq_len, dtype="uint16")
    val_bin = data_dir / "val.bin"
    val_ds = MemmapTokenDataset(str(val_bin), max_seq_len=student_cfg.max_seq_len, dtype="uint16") if val_bin.exists() else None

    # Stage 1: SVD transplant
    print("\n=== Stage 1: Joint SVD Primitive Bank Transplant ===", flush=True)
    s1 = svd_transplant_primitive_banks(student, hf_model, device=args.device)
    print(f"[Stage 1] done in {s1['elapsed_s']}s | {json.dumps(s1['svd_bands'])}", flush=True)
    if val_ds is not None:
        v1, p1 = evaluate_student_val_loss(student, val_ds, batch_size=args.batch_size, device=args.device)
        print(f"[Stage 1] post-SVD val_loss={v1:.4f} | val_ppl={p1:.2f}", flush=True)
        s1["post_svd_val_loss"] = round(v1, 4)
        s1["post_svd_val_ppl"] = round(p1, 2)

    # Stage 2: Layer-wise GLA attention alignment
    print(f"\n=== Stage 2: Layer-Wise GLA Attention Transfer ({args.stage2_steps} steps) ===", flush=True)
    s2 = align_attention_layers(
        student,
        hf_model,
        train_ds,
        steps=args.stage2_steps,
        batch_size=args.batch_size,
        lr=args.stage2_lr,
        device=args.device,
    )
    print(f"[Stage 2] done: {json.dumps(s2)}", flush=True)
    if val_ds is not None:
        v2, p2 = evaluate_student_val_loss(student, val_ds, batch_size=args.batch_size, device=args.device)
        print(f"[Stage 2] post-align val_loss={v2:.4f} | val_ppl={p2:.2f}", flush=True)
        s2["post_align_val_loss"] = round(v2, 4)
        s2["post_align_val_ppl"] = round(p2, 2)

    # Stage 3a: Cache top-K teacher logits (or reuse existing cache)
    cdir = Path(args.cache_dir)
    if args.reuse_cache and (cdir / "meta.json").exists():
        print(f"\n=== Stage 3a: Reusing existing teacher logit cache at {cdir} ===", flush=True)
        s3a = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        s3a["reused"] = True
    else:
        print(f"\n=== Stage 3a: Caching top-{args.top_k_logits} teacher logits ({args.tokens:,} tok) ===", flush=True)
        s3a = cache_topk_teacher_logits(
            hf_model,
            train_ds,
            cache_dir=args.cache_dir,
            max_tokens=args.tokens,
            top_k_logits=args.top_k_logits,
            batch_size=args.cache_batch_size,
            device=args.device,
            teacher_name=args.teacher,
        )
        print(f"[Stage 3a] done: {json.dumps(s3a)}", flush=True)

    # Drop teacher from VRAM completely before Stage 3b
    del hf_model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Stage 3b: Compiled full-speed KL + CE training
    print("\n=== Stage 3b: Full-Speed Top-K KL + CE Distillation ===", flush=True)
    s3b = train_distill_stage3(
        student,
        train_ds,
        val_ds,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        muon_lr=args.muon_lr,
        base_lr=args.base_lr,
        kl_weight=args.kl_weight,
        temperature=args.temperature,
        compile_model=not args.no_compile,
        device=args.device,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "final_model.pt"
    summary = {
        "teacher": args.teacher,
        "teacher_params": t_params,
        "student_params": s_params,
        "param_delta_pct": round(100.0 * (s_params - t_params) / t_params, 2),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "stage1": s1,
        "stage2": s2,
        "stage3a": s3a,
        "stage3b": s3b,
    }
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "config": student_cfg,
            "step": s3b["steps"],
            "distill_meta": summary,
        },
        str(ckpt_path),
    )
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Distillation complete in {summary['total_wall_s']}s -> {ckpt_path} ===", flush=True)


if __name__ == "__main__":
    main()
