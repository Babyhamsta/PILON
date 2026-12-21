"""
PILON-R 3-Stage Dense -> PILON Fast Distillation (H14)

Turns a pretrained HuggingFace causal LM (GPT-2 or Llama/Qwen/SmolLM2 family)
into a compact, fast Hybrid GLA + PILON model in three stages on a single GPU:

1. Stage 1 — Joint SVD Primitive Bank Transplant + Embedding/Norm/MHA copy.
2. Stage 2 — Layer-wise Attention Transfer (MOHAWK/LoLCATs MSE aligning GLA
   layers to teacher attention outputs; all non-GLA params frozen).
3. Stage 3 — Offline Top-K teacher logit memmap (uint16 + fp16) followed by
   compiled full-speed top-K KL + CE training with zero teacher VRAM.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BandConfig, ModelConfig, PrimitiveConfig
from .data import MemmapTokenDataset
from .model import MultiHeadAttention, PILONTransformer, create_model
from .muon import build_pilon_muon_optimizer


# ---------------------------------------------------------------------------
# Teacher inspection helpers (GPT-2 & Llama/Qwen/SmolLM2)
# ---------------------------------------------------------------------------

def detect_teacher_family(hf_model: nn.Module) -> str:
    """Detect supported HuggingFace teacher architecture family."""
    if hasattr(hf_model, "transformer") and hasattr(hf_model.transformer, "h"):
        return "gpt2"
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
        return "llama"
    raise ValueError(
        f"Unsupported teacher architecture: {type(hf_model).__name__}. "
        "Supported families: GPT-2 (`transformer.h`) and Llama/Qwen/SmolLM2 (`model.layers`)."
    )


def get_teacher_dims(hf_model: nn.Module) -> Dict[str, Any]:
    """Extract core architectural dimensions from a supported HF teacher."""
    cfg = hf_model.config
    family = detect_teacher_family(hf_model)
    if family == "gpt2":
        return {
            "family": "gpt2",
            "d_model": int(cfg.n_embd),
            "n_layers": int(cfg.n_layer),
            "n_heads": int(cfg.n_head),
            "d_head": int(cfg.n_embd // cfg.n_head),
            "d_ff": int(cfg.n_inner if getattr(cfg, "n_inner", None) else 4 * cfg.n_embd),
            "vocab_size": int(cfg.vocab_size),
            "max_pos": int(getattr(cfg, "n_positions", 1024)),
        }
    return {
        "family": "llama",
        "d_model": int(cfg.hidden_size),
        "n_layers": int(cfg.num_hidden_layers),
        "n_heads": int(cfg.num_attention_heads),
        "d_head": int(cfg.hidden_size // cfg.num_attention_heads),
        "d_ff": int(cfg.intermediate_size),
        "vocab_size": int(cfg.vocab_size),
        "max_pos": int(getattr(cfg, "max_position_embeddings", 2048)),
    }


def _get_teacher_blocks(hf_model: nn.Module, family: str):
    return hf_model.transformer.h if family == "gpt2" else hf_model.model.layers


def _get_teacher_ffn_mats(block: nn.Module, family: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (W_fc1, W_fc2) in PILON orientation: (d_model, d_ff) and (d_ff, d_model)."""
    if family == "gpt2":
        # HF Conv1D stores (nx, nf) matching x @ W directly
        w1 = block.mlp.c_fc.weight.detach()
        w2 = block.mlp.c_proj.weight.detach()
        return w1, w2
    # Llama/Qwen/SmolLM2 nn.Linear stores (out, in); transpose to (in, out)
    w1 = block.mlp.up_proj.weight.detach().t()
    w2 = block.mlp.down_proj.weight.detach().t()
    return w1, w2


def build_student_config(
    hf_model: nn.Module,
    max_seq_len: int = 512,
    n_primitives: int = 48,
    rank: int = 32,
    top_k: int = 8,
    global_bank: bool = True,
    composition_type: str = "hyper_gate",
    hybrid_mha_layers: Optional[List[int]] = None,
    ternary: bool = False,
    activation_bits: int = 8,
    use_subln: Optional[bool] = None,
    norm_type: Optional[str] = None,
    activation: Optional[str] = None,
    pos_encoding: Optional[str] = None,
) -> ModelConfig:
    """Build a compatible PILON student config tailored to the teacher family."""
    td = get_teacher_dims(hf_model)
    family = td["family"]
    n_layers = td["n_layers"]

    if hybrid_mha_layers is None:
        # Default: keep ~1/6–1/8 layers (last + middle) as global MHA
        if n_layers >= 8:
            hybrid_mha_layers = sorted({n_layers // 2 - 1, n_layers - 1})
        else:
            hybrid_mha_layers = [n_layers - 1]

    if global_bank:
        bands = [BandConfig(name="global", layers=list(range(n_layers)))]
    else:
        t1 = max(1, n_layers // 3)
        t2 = max(t1 + 1, (2 * n_layers) // 3)
        bands = [
            BandConfig(name="early", layers=list(range(0, t1))),
            BandConfig(name="middle", layers=list(range(t1, t2))),
            BandConfig(name="late", layers=list(range(t2, n_layers))),
        ]

    if norm_type is None:
        norm_type = "layernorm" if family == "gpt2" else "rmsnorm"
    if activation is None:
        activation = "gelu" if family == "gpt2" else "silu"
    if pos_encoding is None:
        pos_encoding = "learned" if family == "gpt2" else "rope"
    if use_subln is None:
        use_subln = bool(ternary)

    pc = PrimitiveConfig(
        n_primitives=int(n_primitives),
        rank=int(rank),
        top_k=min(int(top_k), int(n_primitives)),
        bands=bands,
        composition_type=composition_type,
        activation=activation,
        ternary_primitives=bool(ternary),
        activation_bits=int(activation_bits) if ternary else 0,
        use_subln=bool(use_subln),
        use_squared_relu=False,
    )
    return ModelConfig(
        d_model=td["d_model"],
        n_layers=n_layers,
        n_heads=td["n_heads"],
        d_head=td["d_head"],
        d_ff=td["d_ff"],
        vocab_size=td["vocab_size"],
        max_seq_len=min(int(max_seq_len), td["max_pos"]),
        attention_type="hybrid",
        hybrid_mha_layers=hybrid_mha_layers,
        pos_encoding=pos_encoding,
        use_qk_norm=(family != "gpt2"),
        dropout=0.0,
        norm_type=norm_type,
        ffn_type="compositional",
        primitive_config=pc,
    )


# ---------------------------------------------------------------------------
# Stage 1: Joint SVD Primitive Bank Transplant
# ---------------------------------------------------------------------------

def _copy_norm(dst: nn.Module, src: nn.Module) -> None:
    if hasattr(dst, "weight") and hasattr(src, "weight") and dst.weight.shape == src.weight.shape:
        dst.weight.copy_(src.weight.to(dtype=dst.weight.dtype, device=dst.weight.device))
    if hasattr(dst, "bias") and hasattr(src, "bias") and dst.bias is not None and src.bias is not None:
        if dst.bias.shape == src.bias.shape:
            dst.bias.copy_(src.bias.to(dtype=dst.bias.dtype, device=dst.bias.device))


@torch.no_grad()
def svd_transplant_primitive_banks(
    student: PILONTransformer,
    hf_model: nn.Module,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Stage 1: Copy embeddings/norms/MHA and SVD-factorize teacher FFNs into primitive banks."""
    t0 = time.perf_counter()
    family = detect_teacher_family(hf_model)
    blocks = _get_teacher_blocks(hf_model, family)
    n_layers = min(student.config.n_layers, len(blocks))

    # 1. Embeddings & final norm (keep lm_head tied)
    if family == "gpt2":
        t_wte = hf_model.transformer.wte.weight
        t_wpe = hf_model.transformer.wpe.weight
        t_ln_f = hf_model.transformer.ln_f
    else:
        t_wte = hf_model.model.embed_tokens.weight
        t_wpe = None
        t_ln_f = hf_model.model.norm

    copied_items: List[str] = []
    if student.token_embedding.weight.shape == t_wte.shape:
        student.token_embedding.weight.copy_(t_wte.to(student.token_embedding.weight))
        student.lm_head.weight = student.token_embedding.weight
        copied_items.append("token_embedding")
    if student.position_embedding is not None and t_wpe is not None:
        s_len = student.position_embedding.weight.size(0)
        if t_wpe.size(0) >= s_len and t_wpe.size(1) == student.position_embedding.weight.size(1):
            student.position_embedding.weight.copy_(t_wpe[:s_len].to(student.position_embedding.weight))
            copied_items.append("position_embedding")
    _copy_norm(student.final_norm, t_ln_f)
    copied_items.append("final_norm")

    # 2. Layer norms & H12 global MHA weights
    mha_copied: List[int] = []
    for li in range(n_layers):
        sb = student.layers[li]
        tb = blocks[li]
        if family == "gpt2":
            _copy_norm(sb.norm1, tb.ln_1)
            _copy_norm(sb.norm2, tb.ln_2)
        else:
            _copy_norm(sb.norm1, tb.input_layernorm)
            _copy_norm(sb.norm2, tb.post_attention_layernorm)

        inner = getattr(sb.attention, "inner", sb.attention)
        if isinstance(inner, MultiHeadAttention):
            if family == "gpt2" and hasattr(tb.attn, "c_attn"):
                c_w = tb.attn.c_attn.weight.detach()
                qw, kw, vw = c_w.chunk(3, dim=1)
                ow = tb.attn.c_proj.weight.detach()
                if inner.q_proj.weight.shape == qw.t().shape:
                    inner.q_proj.weight.copy_(qw.t().contiguous().to(inner.q_proj.weight))
                    inner.k_proj.weight.copy_(kw.t().contiguous().to(inner.k_proj.weight))
                    inner.v_proj.weight.copy_(vw.t().contiguous().to(inner.v_proj.weight))
                    inner.out_proj.weight.copy_(ow.t().contiguous().to(inner.out_proj.weight))
                    mha_copied.append(li)
            elif family == "llama" and hasattr(tb.self_attn, "q_proj"):
                sa = tb.self_attn
                if inner.q_proj.weight.shape == sa.q_proj.weight.shape:
                    inner.q_proj.weight.copy_(sa.q_proj.weight.to(inner.q_proj.weight))
                    inner.k_proj.weight.copy_(sa.k_proj.weight.to(inner.k_proj.weight))
                    inner.v_proj.weight.copy_(sa.v_proj.weight.to(inner.v_proj.weight))
                    inner.out_proj.weight.copy_(sa.o_proj.weight.to(inner.out_proj.weight))
                    mha_copied.append(li)

    # 3. SVD transplant into PrimitiveBanks (per band or global)
    svd_stats: Dict[str, Any] = {}
    if student.primitive_banks is not None:
        is_static = student.config.primitive_config.composition_type == "static_per_layer"
        top_k_cfg = int(student.config.primitive_config.top_k)

        for band in student.config.primitive_config.bands:
            bname = band.name
            band_layers = [li for li in band.layers if li < n_layers]
            if not band_layers:
                continue
            fc1_bank = student.primitive_banks.fc1_banks[bname]
            fc2_bank = student.primitive_banks.fc2_banks[bname]
            n_prims = fc1_bank.n_primitives
            rank = fc1_bank.rank
            slices_per_layer = max(1, n_prims // len(band_layers))
            # Scale factor so averaging m slices approximates the summed truncated SVD
            scale_static = math.sqrt(float(min(slices_per_layer, top_k_cfg))) if is_static else 1.0

            energies_fc1, energies_fc2 = [], []
            for local_idx, li in enumerate(band_layers):
                w1, w2 = _get_teacher_ffn_mats(blocks[li], family)
                for bank, w, e_list, is_fc1 in [
                    (fc1_bank, w1, energies_fc1, True),
                    (fc2_bank, w2, energies_fc2, False),
                ]:
                    w_gpu = w.to(device=device, dtype=torch.float32)
                    U, S, Vh = torch.linalg.svd(w_gpu, full_matrices=False)
                    total_e = S.square().sum().item() + 1e-12
                    max_r_avail = S.numel()
                    kept_e = 0.0
                    slot_ids: List[int] = []
                    for s_idx in range(slices_per_layer):
                        p_idx = local_idx * slices_per_layer + s_idx
                        if p_idx >= n_prims:
                            break
                        k0 = s_idx * rank
                        k1 = min(k0 + rank, max_r_avail)
                        if k0 >= k1:
                            break
                        r_take = k1 - k0
                        sqrt_s = S[k0:k1].sqrt() * scale_static
                        A_sl = (U[:, k0:k1] * sqrt_s.unsqueeze(0)).to(dtype=bank.A.dtype)
                        B_sl = (sqrt_s.unsqueeze(1) * Vh[k0:k1, :]).to(dtype=bank.B.dtype)
                        bank.A[p_idx].zero_()
                        bank.B[p_idx].zero_()
                        bank.A[p_idx, :, :r_take].copy_(A_sl.to(device=bank.A.device))
                        bank.B[p_idx, :r_take, :].copy_(B_sl.to(device=bank.B.device))
                        kept_e += S[k0:k1].square().sum().item()
                        slot_ids.append(p_idx)
                    e_list.append(kept_e / total_e)

                    # Bias static composition logits toward each layer's own SVD slices
                    if is_static and slot_ids:
                        comp = getattr(student.layers[li].ffn, "composition_weights", None)
                        if comp is not None:
                            logits = comp.fc1_logits if is_fc1 else comp.fc2_logits
                            logits.data.fill_(-1.0)
                            for pid in slot_ids:
                                logits.data[pid] = 2.0

            # Reset latent affine to identity
            for bank in (fc1_bank, fc2_bank):
                bank.latent_scale.data.fill_(1.0)
                bank.latent_bias.data.zero_()
                if hasattr(bank, "invalidate_q_cache"):
                    bank.invalidate_q_cache()

            svd_stats[bname] = {
                "n_layers": len(band_layers),
                "slices_per_layer": slices_per_layer,
                "mean_energy_fc1": float(sum(energies_fc1) / max(1, len(energies_fc1))),
                "mean_energy_fc2": float(sum(energies_fc2) / max(1, len(energies_fc2))),
            }

    return {
        "family": family,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "copied": copied_items,
        "mha_copied_layers": mha_copied,
        "svd_bands": svd_stats,
    }


# ---------------------------------------------------------------------------
# Stage 2: Layer-Wise GLA Attention Transfer (MOHAWK/LoLCATs MSE)
# ---------------------------------------------------------------------------

def align_attention_layers(
    student: PILONTransformer,
    hf_model: nn.Module,
    dataset: MemmapTokenDataset,
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 3e-3,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Stage 2: Align student GLA layers to teacher attention outputs via local MSE."""
    t0 = time.perf_counter()
    family = detect_teacher_family(hf_model)
    blocks = _get_teacher_blocks(hf_model, family)
    mha_set = set(student.config.hybrid_mha_layers or [])
    gla_layers = [li for li in range(student.config.n_layers) if li not in mha_set and li < len(blocks)]
    if not gla_layers or steps <= 0:
        return {"skipped": True, "gla_layers": gla_layers}

    hf_model.eval()
    student.train()

    # Freeze everything except GLA attention modules
    saved_req = {n: p.requires_grad for n, p in student.named_parameters()}
    gla_params: List[nn.Parameter] = []
    for p in student.parameters():
        p.requires_grad = False
    for li in gla_layers:
        for p in student.layers[li].attention.parameters():
            p.requires_grad = True
            gla_params.append(p)

    opt = torch.optim.AdamW(gla_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    captured_in: Dict[int, torch.Tensor] = {}
    captured_out: Dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(li: int):
        def _hook(_mod, args, out):
            captured_in[li] = args[0].detach()
            captured_out[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return _hook

    for li in gla_layers:
        t_attn = blocks[li].attn if family == "gpt2" else blocks[li].self_attn
        hooks.append(t_attn.register_forward_hook(_make_hook(li)))

    n_chunks = len(dataset)
    mse_start = None
    mse_end = None
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.autocast("cuda", enabled=False)
    )
    try:
        for step in range(steps):
            idxs = [(step * batch_size + b) % n_chunks for b in range(batch_size)]
            input_ids = torch.stack([dataset[i]["input_ids"] for i in idxs], dim=0).to(device)
            captured_in.clear()
            captured_out.clear()
            with torch.no_grad(), amp_ctx:
                hf_model(input_ids=input_ids, use_cache=False)

            opt.zero_grad(set_to_none=True)
            total_mse = torch.zeros((), device=device, dtype=torch.float32)
            with amp_ctx:
                for li in gla_layers:
                    h_in = captured_in[li].to(device=device)
                    t_out = captured_out[li].to(device=device, dtype=torch.float32)
                    s_out = student.layers[li].attention(h_in).float()
                    total_mse = total_mse + F.mse_loss(s_out, t_out)
                mean_mse = total_mse / float(len(gla_layers))
            mean_mse.backward()
            torch.nn.utils.clip_grad_norm_(gla_params, 1.0)
            opt.step()
            sched.step()

            v = float(mean_mse.item())
            if step == 0:
                mse_start = v
            mse_end = v
            if step % max(1, steps // 5) == 0 or step == steps - 1:
                print(f"[Stage 2] step {step + 1}/{steps} | attn_mse={v:.5f}", flush=True)
    finally:
        for h in hooks:
            h.remove()
        for n, p in student.named_parameters():
            p.requires_grad = saved_req[n]

    return {
        "gla_layers": gla_layers,
        "steps": steps,
        "mse_start": round(mse_start or 0.0, 6),
        "mse_end": round(mse_end or 0.0, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 3a: Offline Top-K Teacher Logit Memmap Cache
# ---------------------------------------------------------------------------

@torch.no_grad()
def cache_topk_teacher_logits(
    hf_model: nn.Module,
    dataset: MemmapTokenDataset,
    cache_dir: str,
    max_tokens: int,
    top_k_logits: int = 32,
    batch_size: int = 8,
    device: str = "cuda",
    teacher_name: str = "unknown",
) -> Dict[str, Any]:
    """One offline bf16 pass saving top-K teacher IDs (uint16) + logits (fp16) to disk."""
    t0 = time.perf_counter()
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    seq_len = int(dataset.max_seq_len)
    n_chunks = min(len(dataset), max(1, int(max_tokens) // seq_len))
    vocab_size = int(get_teacher_dims(hf_model)["vocab_size"])
    if vocab_size > 65535:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 range for topk_ids cache.")

    ids_path = cdir / "topk_ids.bin"
    vals_path = cdir / "topk_vals.bin"
    meta_path = cdir / "meta.json"

    ids_mm = np.memmap(str(ids_path), dtype=np.uint16, mode="w+", shape=(n_chunks, seq_len, top_k_logits))
    vals_mm = np.memmap(str(vals_path), dtype=np.float16, mode="w+", shape=(n_chunks, seq_len, top_k_logits))

    hf_model.eval()
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.autocast("cuda", enabled=False)
    )
    for start in range(0, n_chunks, batch_size):
        end = min(n_chunks, start + batch_size)
        x = torch.stack([dataset[i]["input_ids"] for i in range(start, end)], dim=0).to(device)
        with amp_ctx:
            logits = hf_model(input_ids=x, use_cache=False).logits
            vals, ids = torch.topk(logits, k=top_k_logits, dim=-1, sorted=False)
        ids_mm[start:end] = ids.to(torch.uint16).cpu().numpy()
        vals_mm[start:end] = vals.to(torch.float16).cpu().numpy()
        if start == 0 or (start // batch_size) % 200 == 0 or end == n_chunks:
            elapsed = time.perf_counter() - t0
            toks_done = end * seq_len
            print(
                f"[Stage 3a] cached {end}/{n_chunks} chunks ({toks_done:,} tok) "
                f"at {toks_done / max(elapsed, 1e-6):,.0f} tok/s",
                flush=True,
            )

    ids_mm.flush()
    vals_mm.flush()
    meta = {
        "teacher": teacher_name,
        "n_chunks": n_chunks,
        "seq_len": seq_len,
        "top_k_logits": int(top_k_logits),
        "tokens": int(n_chunks * seq_len),
        "vocab_size": vocab_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "size_gb": round((ids_path.stat().st_size + vals_path.stat().st_size) / (1024 ** 3), 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Stage 3b: Full-Speed Compiled Top-K KL + CE Distillation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_student_val_loss(
    student: PILONTransformer,
    val_dataset: MemmapTokenDataset,
    batch_size: int = 4,
    max_chunks: int = 200,
    device: str = "cuda",
) -> Tuple[float, float]:
    """Compute validation CE loss and perplexity on val_dataset."""
    was_train = student.training
    student.eval()
    n_eval = min(len(val_dataset), max_chunks)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.autocast("cuda", enabled=False)
    )
    total_loss = 0.0
    total_n = 0
    for start in range(0, n_eval, batch_size):
        end = min(n_eval, start + batch_size)
        x = torch.stack([val_dataset[i]["input_ids"] for i in range(start, end)], dim=0).to(device)
        with amp_ctx:
            out = student(input_ids=x, labels=x, return_logits=False)
        bs = end - start
        total_loss += float(out["loss"].item()) * bs
        total_n += bs
    if was_train:
        student.train()
    mean_loss = total_loss / max(1, total_n)
    return mean_loss, math.exp(min(mean_loss, 20.0))


def train_distill_stage3(
    student: PILONTransformer,
    train_dataset: MemmapTokenDataset,
    val_dataset: Optional[MemmapTokenDataset],
    cache_dir: str,
    batch_size: int = 4,
    grad_accum: int = 16,
    muon_lr: float = 0.01,
    base_lr: float = 3e-4,
    kl_weight: float = 0.7,
    temperature: float = 2.0,
    compile_model: bool = True,
    max_steps: Optional[int] = None,
    device: str = "cuda",
    log_every: int = 50,
    eval_every: int = 250,
) -> Dict[str, Any]:
    """Stage 3b: Train student with cached top-K teacher logits + CE (0 teacher VRAM)."""
    t0 = time.perf_counter()
    cdir = Path(cache_dir)
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    n_chunks = int(meta["n_chunks"])
    seq_len = int(meta["seq_len"])
    k_logits = int(meta["top_k_logits"])

    ids_mm = np.memmap(str(cdir / "topk_ids.bin"), dtype=np.uint16, mode="r", shape=(n_chunks, seq_len, k_logits))
    vals_mm = np.memmap(str(cdir / "topk_vals.bin"), dtype=np.float16, mode="r", shape=(n_chunks, seq_len, k_logits))

    eff_bs = batch_size * grad_accum
    total_steps = max(1, n_chunks // eff_bs)
    if max_steps is not None:
        total_steps = min(total_steps, int(max_steps))
    warmup_steps = max(1, int(0.05 * total_steps))

    student.train()
    model_run: nn.Module = student
    if compile_model and device.startswith("cuda"):
        torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
        model_run = torch.compile(student)

    opt = build_pilon_muon_optimizer(student, base_lr=base_lr, muon_lr=muon_lr)
    init_lrs = [float(g["lr"]) for g in opt.param_groups]
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.autocast("cuda", enabled=False)
    )
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    T = float(temperature)
    kl_w = float(kl_weight)
    ce_w = 1.0 - kl_w
    tokens_per_step = eff_bs * seq_len
    history: List[Dict[str, Any]] = []

    step_t0 = time.perf_counter()
    for step in range(total_steps):
        if step < warmup_steps:
            lr_mult = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, init_lr in zip(opt.param_groups, init_lrs):
            g["lr"] = init_lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        kl_sum = 0.0
        ce_sum = 0.0

        for m_idx in range(grad_accum):
            if hasattr(student, "primitive_banks") and student.primitive_banks is not None:
                for b in student.primitive_banks.fc1_banks.values():
                    b.prepare_q_cache()
                for b in student.primitive_banks.fc2_banks.values():
                    b.prepare_q_cache()

            base_i = (step * eff_bs + m_idx * batch_size) % n_chunks
            idxs = [(base_i + b) % n_chunks for b in range(batch_size)]
            x = torch.stack([train_dataset[i]["input_ids"] for i in idxs], dim=0).to(device, non_blocking=True)
            t_ids = torch.from_numpy(np.array(ids_mm[idxs], copy=True)).to(device, dtype=torch.long, non_blocking=True)
            t_vals = torch.from_numpy(np.array(vals_mm[idxs], copy=True)).to(device, non_blocking=True)

            with amp_ctx:
                out = model_run(input_ids=x, return_logits=True)
                shift_logits = out["logits"][:, :-1, :]
                shift_labels = x[:, 1:]
                ce_loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                s_top = shift_logits.gather(-1, t_ids[:, :-1, :]).float()
                t_top = t_vals[:, :-1, :].float()
                log_p_t = F.log_softmax(t_top / T, dim=-1)
                p_t = log_p_t.exp()
                log_p_s = F.log_softmax(s_top / T, dim=-1)
                kl_loss = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean() * (T * T)
                loss = (kl_w * kl_loss + ce_w * ce_loss) / float(grad_accum)

            loss.backward()
            if hasattr(student, "primitive_banks") and student.primitive_banks is not None:
                for b in student.primitive_banks.fc1_banks.values():
                    b.invalidate_q_cache()
                for b in student.primitive_banks.fc2_banks.values():
                    b.invalidate_q_cache()

            loss_sum += float(loss.item())
            kl_sum += float(kl_loss.item()) / float(grad_accum)
            ce_sum += float(ce_loss.item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        opt.step()

        if step == 0 or step % log_every == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - step_t0)
            steps_in_win = 1 if step == 0 else (log_every if step % log_every == 0 else (step % log_every))
            tok_s = (steps_in_win * tokens_per_step) / dt
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.startswith("cuda") else 0.0
            rec = {
                "step": step,
                "loss": round(loss_sum, 4),
                "kl": round(kl_sum, 4),
                "ce": round(ce_sum, 4),
                "grad_norm": round(grad_norm, 4),
                "tok_s": round(tok_s, 1),
                "vram_gb": round(vram_gb, 3),
            }
            history.append(rec)
            print(
                f"[Stage 3b] step {step}/{total_steps} | loss={loss_sum:.4f} (kl={kl_sum:.4f}, ce={ce_sum:.4f}) "
                f"| tok/s={tok_s:,.0f} | vram={vram_gb:.2f}GB | gnorm={grad_norm:.3f}",
                flush=True,
            )
            step_t0 = time.perf_counter()

        if val_dataset is not None and (step == 0 or (step + 1) % eval_every == 0 or step == total_steps - 1):
            v_loss, v_ppl = evaluate_student_val_loss(student, val_dataset, batch_size=batch_size, device=device)
            history.append({"step": step, "val_loss": round(v_loss, 4), "val_ppl": round(v_ppl, 2)})
            print(f"[Stage 3b] step {step} VAL | val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f}", flush=True)

    # Free memmap readers
    del ids_mm, vals_mm
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.startswith("cuda") else 0.0
    return {
        "steps": total_steps,
        "tokens": total_steps * tokens_per_step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "history": history,
    }
