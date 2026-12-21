"""
One-command Dense -> PILON 3-Stage Distillation CLI (H14 + H14 v2).

Default (`--mode fast_hidden`, H14 v2 — zero lm_head, zero disk cache, 20x–50x faster!):
    python scripts/distill_hf_to_pilon.py \
        --teacher gpt2 \
        --data-dir data/fineweb-edu-bin \
        --tokens 3000000 --polish-tokens 500000 \
        --n-primitives 48 --rank 48 --top-k 12 --global-bank \
        --hybrid-mha-layers 5,11 \
        --output-dir outputs/h14v2_gpt2_fast

Disk-cache mode (H14 v1 — for giant 3B–7B teachers):
    python scripts/distill_hf_to_pilon.py --mode disk_cache --teacher Qwen/Qwen2.5-1.5B ...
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
    cache_topk_teacher_logits_ram,
    evaluate_student_val_loss,
    svd_transplant_primitive_banks,
    train_distill_fast_hidden,
    train_distill_fast_kl,
    train_distill_online_kl_polish,
    train_distill_stage3,
)
from pilon_r.core.model import create_model
from pilon_r.train import ensure_msvc_env, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description="Ultra-Fast 3-Stage Dense -> PILON Distillation CLI (H14 v2)")
    p.add_argument("--teacher", type=str, required=True, help="HF model ID or local path")
    p.add_argument("--mode", type=str, choices=["fast_kl", "fast_hidden", "disk_cache"], default="fast_kl",
                   help="'fast_kl' (100%%-lossless exact top-K gather lm_head KL, default), 'fast_hidden', or 'disk_cache'")
    p.add_argument("--freeze-bank-frac", type=float, default=0.0,
                   help="Optional initial fraction of Stage 3 steps with frozen bank (fast_kl)")
    p.add_argument("--data-dir", type=str, default="data/fineweb-edu-bin")
    p.add_argument("--tokens", type=int, default=3_000_000, help="Stage 3 token budget")
    p.add_argument("--polish-tokens", type=int, default=500_000, help="Stage 3c online KL polish tokens (fast_hidden)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-primitives", type=int, default=48)
    p.add_argument("--rank", type=int, default=48)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--global-bank", action="store_true")
    p.add_argument("--composition-type", type=str, choices=["static_per_layer", "hyper_gate"], default="static_per_layer")
    p.add_argument("--no-linear-comp", action="store_true", help="Disable signed linear composition weights")
    p.add_argument("--no-bias", action="store_true", help="Disable teacher projection bias copying")
    p.add_argument("--no-ridge", action="store_true", help="Disable closed-form Stage 1 Ridge solve")
    p.add_argument("--no-qkv-gla", action="store_true", help="Do not copy teacher QKV/O into GLA layers")
    p.add_argument("--calib-batches", type=int, default=32, help="Activation covariance calibration batches (0=unweighted)")
    p.add_argument("--hybrid-mha-layers", type=str, default=None, help="Comma-separated layer indices using global MHA")
    p.add_argument("--ternary", action="store_true")
    p.add_argument("--activation-bits", type=int, default=8)
    p.add_argument("--stage2-steps", type=int, default=100)
    p.add_argument("--stage2-lr", type=float, default=3e-3)
    p.add_argument("--layer-mse-weight", type=float, default=0.5)
    p.add_argument("--top-k-logits", type=int, default=32)
    p.add_argument("--cache-dir", type=str, default="outputs/h14_cache")
    p.add_argument("--reuse-cache", action="store_true")
    p.add_argument("--cache-batch-size", type=int, default=0,
                   help="Teacher caching batch size (0=auto: 16)")
    p.add_argument("--no-ram-cache", action="store_true",
                   help="Disable in-RAM top-K teacher cache in fast_kl mode")
    p.add_argument("--topk-cache-steps", type=int, default=10,
                   help="Cache primitive top-K indices for N optimizer steps during Stage 3 (0=disabled)")
    p.add_argument("--lm-chunk-tokens", type=int, default=1024,
                   help="Chunk size for single-pass ChunkedKLCEFunction")
    p.add_argument("--optimizer", type=str, choices=["muon_fast", "adamw", "muon"], default="muon_fast",
                   help="Optimizer for Stage 3 fast_kl ('muon_fast': 3D-bank Muon ns=3 + fused AdamW)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--polish-batch-size", type=int, default=4)
    p.add_argument("--polish-grad-accum", type=int, default=8)
    p.add_argument("--muon-lr", type=float, default=0.01)
    p.add_argument("--base-lr", type=float, default=5e-4)
    p.add_argument("--kl-weight", type=float, default=0.7)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--no-freeze-emb", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    set_seed(args.seed)
    ensure_msvc_env()
    t_all = time.perf_counter()

    from transformers import AutoModelForCausalLM

    print(f"=== Loading teacher: {args.teacher} (mode={args.mode}) ===", flush=True)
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
        use_bias=False if args.no_bias else None,
        linear_composition=False if args.no_linear_comp else None,
    )
    student = create_model(student_cfg).to(args.device)
    t_params = sum(param.numel() for param in hf_model.parameters())
    s_params = sum(param.numel() for param in student.parameters())
    print(
        f"Teacher params: {t_params:,} | Student params: {s_params:,} "
        f"({100.0 * (s_params - t_params) / t_params:+.1f}%) | "
        f"MHA layers: {student_cfg.hybrid_mha_layers} | "
        f"comp={student_cfg.primitive_config.composition_type} "
        f"(linear={student_cfg.primitive_config.linear_composition}, bias={student_cfg.use_bias}), "
        f"P={args.n_primitives}, r={args.rank}, k={args.top_k}, global={args.global_bank}",
        flush=True,
    )

    data_dir = Path(args.data_dir)
    train_ds = MemmapTokenDataset(str(data_dir / "train.bin"), max_seq_len=student_cfg.max_seq_len, dtype="uint16")
    val_bin = data_dir / "val.bin"
    val_ds = MemmapTokenDataset(str(val_bin), max_seq_len=student_cfg.max_seq_len, dtype="uint16") if val_bin.exists() else None

    # Stage 1: Data-aware SVD + Ridge + Bias/QKV transplant
    print(f"\n=== Stage 1: Activation-Weighted SVD + Ridge + QKV Transplant (calib={args.calib_batches}) ===", flush=True)
    s1 = svd_transplant_primitive_banks(
        student, hf_model, device=args.device,
        calib_dataset=train_ds if args.calib_batches > 0 else None,
        calib_batches=args.calib_batches,
        calib_bs=4,
        ridge_fit=not args.no_ridge,
        copy_qkv_to_gla=not args.no_qkv_gla,
    )
    print(f"[Stage 1] done in {s1['elapsed_s']}s | mha={len(s1['mha_copied_layers'])} gla={len(s1['gla_copied_layers'])} | {json.dumps(s1['svd_bands'])}", flush=True)
    if val_ds is not None:
        v1, p1 = evaluate_student_val_loss(student, val_ds, batch_size=4, device=args.device)
        print(f"[Stage 1] post-SVD val_loss={v1:.4f} | val_ppl={p1:.2f}", flush=True)
        s1["post_svd_val_loss"] = round(v1, 4)
        s1["post_svd_val_ppl"] = round(p1, 2)

    # Stage 2: Parallel layer-wise GLA attention alignment
    print(f"\n=== Stage 2: Layer-Wise GLA Attention Transfer ({args.stage2_steps} steps) ===", flush=True)
    s2 = align_attention_layers(
        student, hf_model, train_ds,
        steps=args.stage2_steps,
        batch_size=min(args.batch_size, 8),
        lr=args.stage2_lr,
        device=args.device,
    )
    print(f"[Stage 2] done: {json.dumps(s2)}", flush=True)
    if val_ds is not None:
        v2, p2 = evaluate_student_val_loss(student, val_ds, batch_size=4, device=args.device)
        print(f"[Stage 2] post-align val_loss={v2:.4f} | val_ppl={p2:.2f}", flush=True)
        s2["post_align_val_loss"] = round(v2, 4)
        s2["post_align_val_ppl"] = round(p2, 2)

    s3a = None
    s3c = None
    if args.mode == "fast_kl":
        ram_cache = None
        if not args.no_ram_cache:
            auto_cbs = 16
            cbs = args.cache_batch_size if args.cache_batch_size > 0 else auto_cbs
            print(f"\n=== Stage 3a: In-RAM Top-{args.top_k_logits} Teacher Cache ({args.tokens:,} tok, bs={cbs}) ===", flush=True)
            ram_cache = cache_topk_teacher_logits_ram(
                hf_model,
                train_ds,
                max_tokens=args.tokens,
                top_k_logits=args.top_k_logits,
                batch_size=cbs,
                device=args.device,
                teacher_name=args.teacher,
            )
            s3a = {k: v for k, v in ram_cache.items() if not isinstance(v, torch.Tensor)}
            print(f"[Stage 3a-RAM] done in {s3a['elapsed_s']}s | {s3a['tok_s']:,.0f} tok/s | {s3a['ram_gb']:.3f} GB RAM | unloading teacher", flush=True)
            del hf_model
            hf_model = None
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

        print(f"\n=== Stage 3b: Lossless True-Mashup KL+CE ({args.tokens:,} tok, kl_w={args.kl_weight}, ram={ram_cache is not None}, topk_cache={args.topk_cache_steps}) ===", flush=True)
        s3 = train_distill_fast_kl(
            student,
            hf_model,
            train_ds,
            val_ds,
            tokens=args.tokens,
            top_k_logits=args.top_k_logits,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            muon_lr=args.muon_lr,
            base_lr=args.base_lr,
            kl_weight=args.kl_weight,
            temperature=args.temperature,
            freeze_embeddings=not args.no_freeze_emb,
            freeze_bank_frac=args.freeze_bank_frac,
            compile_model=not args.no_compile,
            device=args.device,
            log_every=args.log_every,
            eval_every=args.eval_every,
            ram_cache=ram_cache,
            topk_cache_steps=args.topk_cache_steps,
            chunk_tokens=args.lm_chunk_tokens,
            optimizer_type=args.optimizer,
        )
        del ram_cache
    elif args.mode == "fast_hidden":
        print(f"\n=== Stage 3: Zero-lm_head Trunk-Only Hidden Distillation ({args.tokens:,} tok) ===", flush=True)
        s3 = train_distill_fast_hidden(
            student, hf_model, train_ds, val_ds,
            tokens=args.tokens,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            muon_lr=args.muon_lr,
            base_lr=args.base_lr,
            layer_mse_weight=args.layer_mse_weight,
            freeze_embeddings=not args.no_freeze_emb,
            compile_model=not args.no_compile,
            device=args.device,
            log_every=args.log_every,
            eval_every=args.eval_every,
        )
        if args.polish_tokens > 0:
            print(f"\n=== Stage 3c: Online Top-{args.top_k_logits} KL + CE Polish ({args.polish_tokens:,} tok) ===", flush=True)
            s3c = train_distill_online_kl_polish(
                student, hf_model, train_ds, val_ds,
                tokens=args.polish_tokens,
                top_k_logits=args.top_k_logits,
                batch_size=args.polish_batch_size,
                grad_accum=args.polish_grad_accum,
                muon_lr=args.muon_lr * 0.4,
                base_lr=args.base_lr * 0.4,
                kl_weight=args.kl_weight,
                temperature=args.temperature,
                freeze_embeddings=not args.no_freeze_emb,
                compile_model=not args.no_compile,
                device=args.device,
            )
    else:
        cdir = Path(args.cache_dir)
        if args.reuse_cache and (cdir / "meta.json").exists():
            print(f"\n=== Stage 3a: Reusing existing teacher logit cache at {cdir} ===", flush=True)
            s3a = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            s3a["reused"] = True
        else:
            print(f"\n=== Stage 3a: Caching top-{args.top_k_logits} teacher logits ({args.tokens:,} tok) ===", flush=True)
            cbs = args.cache_batch_size if args.cache_batch_size > 0 else 8
            s3a = cache_topk_teacher_logits(
                hf_model, train_ds, cache_dir=args.cache_dir,
                max_tokens=args.tokens, top_k_logits=args.top_k_logits,
                batch_size=cbs, device=args.device, teacher_name=args.teacher,
            )
        del hf_model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        print("\n=== Stage 3b: Full-Speed Top-K KL + CE Distillation ===", flush=True)
        s3 = train_distill_stage3(
            student, train_ds, val_ds, cache_dir=args.cache_dir,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
            muon_lr=args.muon_lr, base_lr=args.base_lr,
            kl_weight=args.kl_weight, temperature=args.temperature,
            compile_model=not args.no_compile, device=args.device,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "final_model.pt"
    summary = {
        "mode": args.mode,
        "teacher": args.teacher,
        "teacher_params": t_params,
        "student_params": s_params,
        "param_delta_pct": round(100.0 * (s_params - t_params) / t_params, 2),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "stage1": s1,
        "stage2": s2,
        "stage3a": s3a,
        "stage3": s3,
        "stage3c_polish": s3c,
    }
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "config": student_cfg,
            "step": s3["steps"] + (s3c["steps"] if s3c and not s3c.get("skipped") else 0),
            "distill_meta": summary,
        },
        str(ckpt_path),
    )
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Distillation complete in {summary['total_wall_s']}s -> {ckpt_path} ===", flush=True)


if __name__ == "__main__":
    main()
