"""
PILON-R Pretrained Primitive Bank Upcycling (H5)

Expands a trained smaller PILON model (e.g., 8 layers -> 16 or 24 layers) while
reusing its learned shared primitive banks (`early`, `middle`, `late`) and
applying exact identity-preserving zero-init on newly inserted residual blocks
so step 0 matches the source model's output and loss identically.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from .config import BandConfig
from .model import PILONTransformer, create_model


def build_proportional_bands(n_layers: int, source_bands: List[BandConfig]) -> List[BandConfig]:
    """Scale primitive band layer assignments cleanly to `n_layers`.

    For exact integer depth expansion (e.g., 8 -> 16 layers with factor 2),
    maps each source layer `i` to `[i*factor, ..., (i+1)*factor - 1]` so both
    original and interleaved inserted layers share the exact source band bank.
    For non-integer ratios, partitions `range(n_layers)` proportionally by
    source band sizes.
    """
    if n_layers <= 0:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if not source_bands:
        return [BandConfig(name="all", layers=list(range(n_layers)))]

    src_layers = sum(len(b.layers) for b in source_bands)
    if src_layers <= 0:
        return [BandConfig(name="all", layers=list(range(n_layers)))]

    # Exact integer multiple -> preserve interleaved mapping verbatim
    if n_layers >= src_layers and n_layers % src_layers == 0:
        factor = n_layers // src_layers
        new_bands: List[BandConfig] = []
        for b in source_bands:
            expanded: List[int] = []
            for src_i in sorted(b.layers):
                expanded.extend(range(src_i * factor, (src_i + 1) * factor))
            new_bands.append(BandConfig(name=b.name, layers=expanded))
        return new_bands

    # General proportional partition across band names
    new_bands = []
    start = 0
    total_assigned = 0
    n_bands = len(source_bands)
    for bi, b in enumerate(source_bands):
        if bi == n_bands - 1:
            count = n_layers - total_assigned
        else:
            count = max(1, round(n_layers * (len(b.layers) / float(src_layers))))
            # Reserve at least 1 layer for each remaining band
            remaining_bands = n_bands - bi - 1
            count = min(count, n_layers - total_assigned - remaining_bands)
        layers = list(range(start, start + max(0, count)))
        new_bands.append(BandConfig(name=b.name, layers=layers))
        start += len(layers)
        total_assigned += len(layers)
    return [b for b in new_bands if b.layers]


@torch.no_grad()
def upcycle_model_from_checkpoint(
    target_model: PILONTransformer,
    ckpt_path: str,
) -> Dict[str, Any]:
    """Upcycle a smaller pretrained PILON checkpoint into `target_model` in place.

    Reuses embeddings, final_norm, shared primitive banks (FFN + optional attention),
    and copies each source transformer block into its primary target slot.
    Interleaved inserted slots copy the source block weights so projections and
    composition logits start on-manifold, then zero-initialize residual outputs
    (`attention.out_proj.weight` and `ffn.subln.weight` / `ffn.fc2.weight`) for
    exact step-0 identity preservation.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_cfg = ckpt.get("config")
    if src_cfg is None:
        raise ValueError(f"Checkpoint {ckpt_path} does not contain a saved ModelConfig ('config').")
    src_state = ckpt.get("model_state_dict", ckpt)

    tgt_cfg = target_model.config
    # Validate structural compatibility
    checks = [
        ("d_model", src_cfg.d_model, tgt_cfg.d_model),
        ("d_ff", src_cfg.d_ff, tgt_cfg.d_ff),
        ("n_heads", src_cfg.n_heads, tgt_cfg.n_heads),
        ("vocab_size", src_cfg.vocab_size, tgt_cfg.vocab_size),
        ("attention_type", src_cfg.attention_type, tgt_cfg.attention_type),
        ("ffn_type", src_cfg.ffn_type, tgt_cfg.ffn_type),
    ]
    if src_cfg.ffn_type == "compositional":
        checks.append(("n_primitives", src_cfg.primitive_config.n_primitives, tgt_cfg.primitive_config.n_primitives))
        checks.append(("rank", src_cfg.primitive_config.rank, tgt_cfg.primitive_config.rank))
        checks.append((
            "primitive_ranks",
            getattr(src_cfg.primitive_config, "primitive_ranks", None),
            getattr(tgt_cfg.primitive_config, "primitive_ranks", None),
        ))
    for field_name, sv, tv in checks:
        if sv != tv:
            raise ValueError(
                f"Cannot upcycle: mismatched {field_name} (source={sv}, target={tv})."
            )
    if tgt_cfg.n_layers < src_cfg.n_layers:
        raise ValueError(
            f"Target n_layers ({tgt_cfg.n_layers}) must be >= source n_layers ({src_cfg.n_layers})."
        )

    src_model = create_model(src_cfg)
    src_model.load_state_dict(src_state, strict=True)
    src_params = sum(p.numel() for p in src_model.parameters())
    tgt_params = sum(p.numel() for p in target_model.parameters())

    # Copy shared global components verbatim
    target_model.token_embedding.load_state_dict(src_model.token_embedding.state_dict())
    if target_model.position_embedding is not None and src_model.position_embedding is not None:
        target_model.position_embedding.load_state_dict(src_model.position_embedding.state_dict())
    target_model.final_norm.load_state_dict(src_model.final_norm.state_dict())
    # Re-tie lm_head safely (already tied to token_embedding.weight)
    target_model.lm_head.weight = target_model.token_embedding.weight

    banks_reused: List[str] = []
    if target_model.primitive_banks is not None and src_model.primitive_banks is not None:
        target_model.primitive_banks.load_state_dict(src_model.primitive_banks.state_dict())
        banks_reused.extend(f"fc1_{k}" for k in target_model.primitive_banks.fc1_banks.keys())
        banks_reused.extend(f"fc2_{k}" for k in target_model.primitive_banks.fc2_banks.keys())

    if target_model.attn_primitive_banks is not None and src_model.attn_primitive_banks is not None:
        target_model.attn_primitive_banks.load_state_dict(src_model.attn_primitive_banks.state_dict())
        banks_reused.append("attn_primitive_banks")

    # Map source layers to target layer slots (interleaved integer factor when divisible)
    src_n = src_cfg.n_layers
    tgt_n = tgt_cfg.n_layers
    inserted_layers: List[int] = []

    def _copy_block_identity(dst_layer, src_layer) -> None:
        # Copy matching parameters/buffers (ignore shared primitive_banks keys already copied)
        src_sd = src_layer.state_dict()
        dst_sd = dst_layer.state_dict()
        filtered = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        dst_layer.load_state_dict(filtered, strict=False)
        # Zero residual outputs for exact identity preservation at step 0
        inner_attn = getattr(dst_layer.attention, "inner", dst_layer.attention)
        if hasattr(inner_attn, "out_proj") and hasattr(inner_attn.out_proj, "weight"):
            inner_attn.out_proj.weight.zero_()
        elif hasattr(dst_layer.attention, "out_proj") and hasattr(dst_layer.attention.out_proj, "weight"):
            dst_layer.attention.out_proj.weight.zero_()
        ffn = dst_layer.ffn
        if getattr(ffn, "subln", None) is not None and hasattr(ffn.subln, "weight"):
            ffn.subln.weight.zero_()
        elif hasattr(ffn, "fc2") and hasattr(ffn.fc2, "weight"):
            ffn.fc2.weight.zero_()
        else:
            raise ValueError(
                "Identity-preserving upcycling for CompositionalFFN requires use_subln=True."
            )

    def _copy_block_exact(dst_layer, src_layer) -> None:
        src_sd = src_layer.state_dict()
        dst_sd = dst_layer.state_dict()
        filtered = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        dst_layer.load_state_dict(filtered, strict=False)

    if tgt_n % src_n == 0:
        factor = tgt_n // src_n
        for src_i in range(src_n):
            primary_dst = src_i * factor
            _copy_block_exact(target_model.layers[primary_dst], src_model.layers[src_i])
            for off in range(1, factor):
                ins_dst = src_i * factor + off
                _copy_block_identity(target_model.layers[ins_dst], src_model.layers[src_i])
                inserted_layers.append(ins_dst)
    else:
        # Place each source layer monotonically, fill remaining slots with identity copies
        primary_positions = {
            int(round(i * (tgt_n - 1) / max(1, src_n - 1))): i for i in range(src_n)
        }
        last_src = 0
        for dst_i in range(tgt_n):
            if dst_i in primary_positions:
                last_src = primary_positions[dst_i]
                _copy_block_exact(target_model.layers[dst_i], src_model.layers[last_src])
            else:
                _copy_block_identity(target_model.layers[dst_i], src_model.layers[last_src])
                inserted_layers.append(dst_i)

    # Restore exact device placement of primitive banks if needed
    del src_model
    return {
        "source_checkpoint": ckpt_path,
        "src_layers": src_n,
        "dst_layers": tgt_n,
        "src_params": src_params,
        "dst_params": tgt_params,
        "param_growth_pct": 100.0 * (tgt_params - src_params) / max(1, src_params),
        "banks_reused": banks_reused,
        "inserted_layers": inserted_layers,
    }
