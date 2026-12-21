"""
PILON-R Transformer Model

Full transformer implementation with compositional FFN.
This is the main model for Phase A experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Any
import math
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig, PrimitiveConfig, MoEConfig
from .primitives import BandPrimitiveBanks, LayerCompositionWeights
from .ffn import create_ffn, CompositionalFFN, HyperCompositionalFFN, MoECompositionalFFN
from .early_exit import ExitGate
from .attention import (
    create_attention,
    AttentionPrimitiveBanks,
    RotaryEmbedding,
    GatedLinearRecurrence,
    CompositionalGatedRecurrence,
    HybridAttention,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to fp32 for reduction to prevent fp16 overflow (|x| > 256 -> inf -> NaN).
        x_f32 = x.float()
        rms_inv = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms_inv).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention.

    Using standard attention (not compositional) for Phase A
    to isolate the FFN experiment.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        pos_encoding: str = "learned",
        use_qk_norm: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.scale = d_head ** -0.5
        self.pos_encoding = pos_encoding
        self.use_qk_norm = use_qk_norm

        # QKV projections
        self.q_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * d_head, d_model, bias=False)

        self.q_norm = RMSNorm(d_head) if use_qk_norm else None
        self.k_norm = RMSNorm(d_head) if use_qk_norm else None
        self.rope = RotaryEmbedding(d_head, max_seq_len=max_seq_len) if pos_encoding == "rope" else None

        self.dropout = nn.Dropout(dropout)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch, seq, d_model)
            attention_mask: Optional attention mask

        Returns:
            Output tensor (batch, seq, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            if self.rope is not None:
                q, k = self.rope.apply(q, k, offset=past_len, seq_dim=2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        elif self.rope is not None:
            q, k = self.rope.apply(q, k, offset=0, seq_dim=2)

        present = (k, v) if use_cache else None

        total_k = k.size(2)
        q_len = q.size(2)

        def _build_causal_mask() -> torch.Tensor:
            # Mask keys that are in the "future" relative to query positions
            q_pos = past_len + torch.arange(q_len, device=x.device)
            k_pos = torch.arange(total_k, device=x.device)
            mask = k_pos[None, :] > q_pos[:, None]
            return mask  # (q_len, total_k) bool

        def _prepare_attention_mask() -> Optional[torch.Tensor]:
            if attention_mask is None:
                return None
            if attention_mask.dim() == 4:
                # (B, 1, 1, K) -> (B, 1, Q, K)
                return attention_mask.expand(-1, -1, q_len, -1)
            if attention_mask.dim() == 3:
                # (B, Q, K) -> (B, 1, Q, K)
                return attention_mask.unsqueeze(1)
            if attention_mask.dim() == 2:
                # (B, K) -> (B, 1, Q, K)
                return attention_mask[:, None, None, :].expand(-1, -1, q_len, -1)
            return attention_mask

        # Fast path: SDPA when available
        use_sdpa = hasattr(F, "scaled_dot_product_attention")
        if use_sdpa:
            attn_mask = None
            is_causal = False

            if attention_mask is None and past_len == 0:
                # Let SDPA handle causality directly
                is_causal = True
            else:
                # Build additive mask: causal + optional padding
                causal_mask = _build_causal_mask()
                min_val = torch.finfo(q.dtype).min
                causal_mask = causal_mask.to(dtype=q.dtype)
                causal_mask = causal_mask * min_val  # 0 for allowed, min_val for masked
                attn_mask = causal_mask[None, None, :, :]  # (1,1,Q,K)

                pad_mask = _prepare_attention_mask()
                if pad_mask is not None:
                    if pad_mask.dtype != attn_mask.dtype:
                        pad_mask = pad_mask.to(dtype=attn_mask.dtype)
                    # Clamp before minimum so fp32 mask_fill (-1.7e38) never casts to -inf in fp16.
                    pad_mask = pad_mask.clamp(min=min_val)
                    # Use minimum instead of addition so doubly-masked entries never overflow in fp16.
                    attn_mask = torch.minimum(attn_mask, pad_mask)

            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=is_causal
            )
        else:
            # Manual attention (fallback)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

            # Apply causal mask
            if past_len == 0 and q_len == total_k and q_len <= self.causal_mask.size(0):
                causal_mask = self.causal_mask[:q_len, :q_len]
            else:
                causal_mask = _build_causal_mask()
            attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))

            # Apply optional attention mask
            attn_mask = _prepare_attention_mask()
            if attn_mask is not None:
                if attn_mask.dtype != attn_scores.dtype:
                    attn_mask = attn_mask.to(dtype=attn_scores.dtype)
                attn_scores = attn_scores + attn_mask

            # Softmax and dropout
            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_probs = self.dropout(attn_probs)

            # Apply attention to values
            out = torch.matmul(attn_probs, v)

        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.out_proj(out)

        if use_cache:
            return out, present
        return out

    def forward_decode_static(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_buf: torch.Tensor,
        k_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-PyTorch T=1 MHA decode using static KV cache buffers (CUDA-Graph safe)."""
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope.apply(q, k, offset=pos_buf, seq_dim=2)
        k_cache.index_copy_(2, pos_buf, k.to(dtype=k_cache.dtype))
        v_cache.index_copy_(2, pos_buf, v.to(dtype=v_cache.dtype))
        min_val = torch.finfo(q.dtype).min
        attn_mask = (k_positions > pos_buf).to(dtype=q.dtype).view(1, 1, 1, -1) * min_val
        out = F.scaled_dot_product_attention(
            q,
            k_cache.to(dtype=q.dtype),
            v_cache.to(dtype=q.dtype),
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.out_proj(out)


class CompositionMTPHead(nn.Module):
    """Lightweight composition-only Multi-Token Prediction head (H4).

    Reuses the model's late shared primitive bank and adds only per-head
    normalization + composition weights (~1k params/head).
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        layer_idx: int,
        primitive_banks: BandPrimitiveBanks,
        n_primitives: int,
        top_k: int = 4,
        dropout: float = 0.0,
        activation: str = "gelu",
        norm_type: str = "rmsnorm",
        temperature: float = 1.0,
        forward_fast_mode: str = "auto",
        forward_fast_min_topk: Optional[int] = None,
        use_subln: bool = False,
    ):
        super().__init__()
        self.norm = RMSNorm(d_model) if norm_type == "rmsnorm" else nn.LayerNorm(d_model)
        self.ffn = CompositionalFFN(
            d_model=d_model,
            d_ff=d_ff,
            layer_idx=layer_idx,
            primitive_banks=primitive_banks,
            n_primitives=n_primitives,
            top_k=top_k,
            dropout=dropout,
            activation=activation,
            temperature=temperature,
            forward_fast_mode=forward_fast_mode,
            forward_fast_min_topk=forward_fast_min_topk,
            use_subln=use_subln,
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.ffn(self.norm(h))

    def fold_for_inference(self, mode: str = "auto") -> bool:
        return self.ffn.fold_for_inference(mode=mode)

    def unfold_for_inference(self) -> None:
        self.ffn.unfold_for_inference()


class TransformerBlock(nn.Module):
    """
    Single transformer block with attention and FFN.

    Pre-norm architecture:
    x = x + Attention(Norm(x))
    x = x + FFN(Norm(x))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        layer_idx: int,
        ffn_type: str = "compositional",
        dropout: float = 0.1,
        norm_type: str = "rmsnorm",
        checkpoint_ffn: bool = False,
        # Compositional FFN params
        primitive_banks: Optional[BandPrimitiveBanks] = None,
        n_primitives: int = 32,
        top_k: int = 8,
        top_k_fc1: Optional[int] = None,
        top_k_fc2: Optional[int] = None,
        activation: str = "gelu",
        max_seq_len: int = 512,
        temperature: float = 1.0,
        forward_fast_mode: str = "auto",
        forward_fast_min_topk: Optional[int] = None,
        # MoE params (Phase B)
        moe_config: Optional[MoEConfig] = None,
        # Early exit params (Phase B.5c)
        enable_early_exit: bool = False,
        exit_threshold: float = 0.5,
        # Ternary stability
        use_subln: bool = False,
        composition_type: str = "static_per_layer",
        # Phase C: Attention variant
        attention_type: str = "standard_mha",
        attn_primitive_banks: Optional[AttentionPrimitiveBanks] = None,
        n_attn_primitives: int = 16,
        attn_top_k: int = 4,
        n_layers: int = 8,
        bands: Optional[List[Dict]] = None,
        pos_encoding: str = "learned",
        use_qk_norm: bool = False,
        hybrid_config: Optional[Dict] = None,
        # H8: Recipe-looped FFN depth
        ffn_loop_ticks: int = 1,
        ffn_loop_adaptive: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self._last_aux_loss = 0.0  # Store aux_loss from last forward pass
        self.checkpoint_ffn = checkpoint_ffn
        self.enable_early_exit = enable_early_exit
        self.exit_threshold = exit_threshold
        self._last_skip_count = 0
        self._last_total_count = 0
        self._last_exit_confidence: Optional[torch.Tensor] = None

        # Normalization
        if norm_type == "rmsnorm":
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
        else:
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

        # Attention (Phase C: use factory for variant selection)
        self.attention = create_attention(
            attention_type=attention_type,
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            attn_primitive_banks=attn_primitive_banks,
            n_attn_primitives=n_attn_primitives,
            attn_top_k=attn_top_k,
            layer_idx=layer_idx,
            n_layers=n_layers,
            bands=bands,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
            hybrid_config=hybrid_config,
        )

        # FFN (compositional, MoE compositional, or standard)
        self.ffn = create_ffn(
            ffn_type=ffn_type,
            d_model=d_model,
            d_ff=d_ff,
            layer_idx=layer_idx,
            dropout=dropout,
            activation=activation,
            primitive_banks=primitive_banks,
            n_primitives=n_primitives,
            top_k=top_k,
            top_k_fc1=top_k_fc1,
            top_k_fc2=top_k_fc2,
            moe_config=moe_config,
            temperature=temperature,
            forward_fast_mode=forward_fast_mode,
            forward_fast_min_topk=forward_fast_min_topk,
            use_subln=use_subln,
            composition_type=composition_type,
        )

        self.dropout = nn.Dropout(dropout)

        # H8: Optional extra recipe-looped FFN ticks sharing the same primitive bank
        self.ffn_loop_ticks = max(1, int(ffn_loop_ticks))
        self.ffn_loop_adaptive = bool(ffn_loop_adaptive)
        self.ffn_extra_norms: Optional[nn.ModuleList] = None
        self.ffn_extra_ticks: Optional[nn.ModuleList] = None
        self.ffn_loop_gates: Optional[nn.ModuleList] = None
        self.ffn_loop_scales: Optional[nn.Parameter] = None
        if self.ffn_loop_ticks > 1:
            n_extra = self.ffn_loop_ticks - 1
            norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
            self.ffn_extra_norms = nn.ModuleList([norm_cls(d_model) for _ in range(n_extra)])
            self.ffn_extra_ticks = nn.ModuleList([
                create_ffn(
                    ffn_type=ffn_type,
                    d_model=d_model,
                    d_ff=d_ff,
                    layer_idx=layer_idx,
                    dropout=dropout,
                    activation=activation,
                    primitive_banks=primitive_banks,
                    n_primitives=n_primitives,
                    top_k=top_k,
                    top_k_fc1=top_k_fc1,
                    top_k_fc2=top_k_fc2,
                    moe_config=moe_config,
                    temperature=temperature,
                    forward_fast_mode=forward_fast_mode,
                    forward_fast_min_topk=forward_fast_min_topk,
                    use_subln=use_subln,
                    composition_type=composition_type,
                )
                for _ in range(n_extra)
            ])
            if self.ffn_loop_adaptive:
                gates = nn.ModuleList([nn.Linear(d_model, 1, bias=True) for _ in range(n_extra)])
                for g in gates:
                    nn.init.normal_(g.weight, mean=0.0, std=0.02)
                    nn.init.zeros_(g.bias)
                self.ffn_loop_gates = gates
            else:
                self.ffn_loop_scales = nn.Parameter(
                    torch.full((n_extra,), 1.0 / float(self.ffn_loop_ticks))
                )

        # Early exit gate (Phase B.5c)
        self.exit_gate = ExitGate(d_model) if enable_early_exit else None
        self._last_skip_count = 0
        self._last_total_count = 0
        self._cum_skip_count = 0
        self._cum_total_count = 0

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch, seq, d_model)
            attention_mask: Optional attention mask

        Returns:
            Output tensor (batch, seq, d_model)
        """
        # Attention with residual
        h = self.norm1(x)
        if isinstance(self.attention, (GatedLinearRecurrence, CompositionalGatedRecurrence, HybridAttention)):
            attn_out = self.attention(h, attention_mask, past_kv=past_kv, use_cache=use_cache, past_len=past_len)
        else:
            attn_out = self.attention(h, attention_mask, past_kv=past_kv, use_cache=use_cache)
        if use_cache:
            h, present_kv = attn_out
        else:
            h = attn_out
            present_kv = None
        x = x + self.dropout(h)

        # Early-exit confidence (always computed if gate exists so gates can be trained jointly).
        skip_all = False
        skip_mask = None
        if self.enable_early_exit and self.exit_gate is not None:
            confidence = self.exit_gate(x)  # (B, S, 1)
            self._last_exit_confidence = confidence
            if not self.training:
                skip_mask = (confidence > self.exit_threshold)  # (B, S, 1)
                n_total = skip_mask.numel()
                n_skip = skip_mask.sum().item()
                self._last_skip_count = int(n_skip)
                self._last_total_count = int(n_total)
                self._cum_skip_count += int(n_skip)
                self._cum_total_count += int(n_total)
                if skip_mask.all():
                    skip_all = True
            else:
                self._last_skip_count = 0
                self._last_total_count = 0
        else:
            self._last_skip_count = 0
            self._last_total_count = 0
            self._last_exit_confidence = None

        if skip_all:
            # All tokens skip FFN (clear stale aux loss from prior step)
            self._last_aux_loss = 0.0
            if use_cache:
                return x, present_kv
            return x

        # FFN with residual
        h = self.norm2(x)

        if skip_mask is not None and skip_mask.any() and not skip_mask.all():
            # Mixed skip: only run FFN on non-skip tokens
            B, S, D = x.shape
            flat_mask = (~skip_mask.squeeze(-1)).reshape(-1)  # (B*S,) True = compute
            compute_indices = flat_mask.nonzero(as_tuple=False).squeeze(-1)

            h_flat = h.reshape(-1, D)
            h_compute = h_flat.index_select(0, compute_indices)  # (N_compute, D)
            h_compute = h_compute.unsqueeze(0)  # (1, N_compute, D) for FFN

            ffn_result = self.ffn(h_compute)
            if isinstance(ffn_result, dict):
                ffn_out = ffn_result["output"]
                self._last_aux_loss = ffn_result.get("aux_loss", 0.0)
            else:
                ffn_out = ffn_result
                self._last_aux_loss = 0.0

            ffn_out = ffn_out.squeeze(0)  # (N_compute, D)

            # Scatter back (match dtype under autocast where RMSNorm may return fp32)
            full_ffn = torch.zeros_like(h_flat)
            full_ffn.index_copy_(0, compute_indices, ffn_out.to(dtype=full_ffn.dtype))
            h = full_ffn.view(B, S, D)
        else:
            if self.checkpoint_ffn and self.training:
                def ffn_forward(t: torch.Tensor):
                    out = self.ffn(t)
                    if isinstance(out, dict):
                        aux = out.get("aux_loss", t.new_zeros(()))
                        if not torch.is_tensor(aux):
                            aux = t.new_tensor(aux)
                        return out["output"], aux
                    return out, t.new_zeros(())

                ffn_out, aux_loss = checkpoint(ffn_forward, h, use_reentrant=False)
                h = ffn_out
                self._last_aux_loss = aux_loss
            else:
                ffn_result = self.ffn(h)

                # Handle MoE dict return or standard tensor return
                if isinstance(ffn_result, dict):
                    h = ffn_result["output"]
                    self._last_aux_loss = ffn_result.get("aux_loss", 0.0)
                else:
                    h = ffn_result
                    self._last_aux_loss = 0.0

        x = x + self.dropout(h)

        # H8: Recipe-looped extra FFN ticks over the same shared primitive bank
        if self.ffn_extra_ticks is not None:
            for t_idx in range(len(self.ffn_extra_ticks)):
                tick_in = self.ffn_extra_norms[t_idx](x)
                tick_res = self.ffn_extra_ticks[t_idx](tick_in)
                if isinstance(tick_res, dict):
                    tick_out = tick_res["output"]
                    self._last_aux_loss = self._last_aux_loss + tick_res.get("aux_loss", 0.0)
                else:
                    tick_out = tick_res
                if self.ffn_loop_gates is not None:
                    gate = torch.sigmoid(self.ffn_loop_gates[t_idx](x))
                    x = x + self.dropout(gate * tick_out)
                else:
                    x = x + self.dropout(self.ffn_loop_scales[t_idx] * tick_out)

        if use_cache:
            return x, present_kv
        return x

    def get_aux_loss(self) -> float:
        """Get auxiliary loss from last forward pass (MoE only)."""
        return self._last_aux_loss

    def get_exit_confidence(self) -> Optional[torch.Tensor]:
        """Get latest exit-gate confidence tensor for this block."""
        return self._last_exit_confidence

    def get_ffn_entropy(self) -> Optional[Dict[str, float]]:
        """Get FFN entropy if compositional."""
        if isinstance(self.ffn, CompositionalFFN):
            return self.ffn.get_entropy()
        elif isinstance(self.ffn, MoECompositionalFFN):
            return self.ffn.get_entropy()
        return None

    def get_moe_metrics(self) -> Optional[Dict[str, Any]]:
        """Get MoE-specific metrics if MoE FFN."""
        if isinstance(self.ffn, MoECompositionalFFN):
            return {
                "router_entropy": self.ffn.get_router_entropy(),
                "expert_similarity": self.ffn.get_expert_similarity(),
                "primitive_entropy": self.ffn.get_entropy(),
            }
        return None


class PILONTransformer(nn.Module):
    """
    Full PILON Transformer for language modeling.

    Architecture:
    - Token embedding + position embedding
    - N transformer blocks
    - Final norm
    - LM head (tied with embedding)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token and position embeddings (RoPE skips learned position table)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "rope":
            self.position_embedding = None
        else:
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)

        self.dropout = nn.Dropout(config.dropout)

        # Create primitive banks if compositional
        self.primitive_banks = None
        if config.ffn_type == "compositional":
            pc = config.primitive_config
            bands = [{"name": b.name, "layers": b.layers} for b in pc.bands]
            self.primitive_banks = BandPrimitiveBanks(
                d_model=config.d_model,
                d_ff=config.d_ff,
                n_primitives=pc.n_primitives,
                rank=pc.rank,
                bands=bands,
                share_fc1_fc2=pc.share_fc1_fc2,
                n_hot=pc.n_hot,
                swap_interval=pc.swap_interval,
                ternary=pc.ternary_primitives,
                activation_bits=pc.activation_bits,
                primitive_ranks=getattr(pc, "primitive_ranks", None),
            )

        # Track whether attention uses recurrence (affects cache format)
        self._attn_uses_recurrence = config.attention_type in (
            "gated_recurrence", "compositional_recurrence", "hybrid"
        )

        # Create attention primitive banks if using compositional attention
        self.attn_primitive_banks = None
        needs_attn_banks = config.attention_type in ("compositional_mha", "compositional_recurrence")
        if needs_attn_banks:
            pc = config.primitive_config
            bands = [{"name": b.name, "layers": b.layers} for b in pc.bands]
            self.attn_primitive_banks = AttentionPrimitiveBanks(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_head=config.d_head,
                n_primitives=config.n_attn_primitives,
                rank=config.attn_rank,
                bands=bands,
                ternary=pc.ternary_primitives,
                activation_bits=pc.activation_bits,
            )

        # Band config dicts for attention factory (always compute from primitive_config)
        attn_bands = [{"name": b.name, "layers": b.layers} for b in config.primitive_config.bands]

        # Get MoE config if present
        moe_config = None
        if config.ffn_type == "compositional" and config.primitive_config.moe_config is not None:
            moe_config = config.primitive_config.moe_config

        # Resolve activation string (handle use_squared_relu override)
        if config.ffn_type == "compositional":
            pc = config.primitive_config
            activation_str = pc.activation
            if pc.use_squared_relu:
                activation_str = "squared_relu"
            use_subln = pc.use_subln
        else:
            activation_str = "gelu"
            use_subln = False

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_head=config.d_head,
                d_ff=config.d_ff,
                layer_idx=i,
                ffn_type=config.ffn_type,
                dropout=config.dropout,
                norm_type=config.norm_type,
                checkpoint_ffn=config.checkpoint_ffn,
                primitive_banks=self.primitive_banks,
                n_primitives=config.primitive_config.n_primitives if config.ffn_type == "compositional" else 0,
                top_k=config.primitive_config.top_k if config.ffn_type == "compositional" else 0,
                top_k_fc1=config.primitive_config.top_k_fc1 if config.ffn_type == "compositional" else None,
                top_k_fc2=config.primitive_config.top_k_fc2 if config.ffn_type == "compositional" else None,
                activation=activation_str,
                max_seq_len=config.max_seq_len,
                temperature=config.primitive_config.temperature if config.ffn_type == "compositional" else 1.0,
                forward_fast_mode=config.primitive_config.forward_fast_mode if config.ffn_type == "compositional" else "auto",
                forward_fast_min_topk=config.primitive_config.forward_fast_min_topk if config.ffn_type == "compositional" else None,
                moe_config=moe_config,
                enable_early_exit=config.enable_early_exit,
                exit_threshold=config.exit_threshold,
                use_subln=use_subln,
                composition_type=config.primitive_config.composition_type if config.ffn_type == "compositional" else "static_per_layer",
                # Phase C attention params
                attention_type=config.attention_type,
                attn_primitive_banks=self.attn_primitive_banks,
                n_attn_primitives=config.n_attn_primitives,
                attn_top_k=config.attn_top_k,
                n_layers=config.n_layers,
                bands=attn_bands,
                pos_encoding=config.pos_encoding,
                use_qk_norm=config.use_qk_norm,
                hybrid_config=(
                    {"mha_layers": list(config.hybrid_mha_layers)}
                    if getattr(config, "hybrid_mha_layers", None) is not None
                    else None
                ),
                ffn_loop_ticks=int(getattr(config, "ffn_loop_ticks", 1)),
                ffn_loop_adaptive=bool(getattr(config, "ffn_loop_adaptive", False)),
            )
            for i in range(config.n_layers)
        ])

        # Final norm
        if config.norm_type == "rmsnorm":
            self.final_norm = RMSNorm(config.d_model)
        else:
            self.final_norm = nn.LayerNorm(config.d_model)

        # LM head (tied with token embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # Weight tying

        # H4: Optional composition-only Multi-Token Prediction heads sharing the late bank
        self.mtp_heads: Optional[nn.ModuleList] = None
        if (
            getattr(config, "mtp_n_heads", 0) > 0
            and config.ffn_type == "compositional"
            and self.primitive_banks is not None
        ):
            pc_m = config.primitive_config
            mtp_k = max(1, min(pc_m.n_primitives, int(getattr(config, "mtp_top_k", 4))))
            self.mtp_heads = nn.ModuleList([
                CompositionMTPHead(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    layer_idx=config.n_layers - 1,
                    primitive_banks=self.primitive_banks,
                    n_primitives=pc_m.n_primitives,
                    top_k=mtp_k,
                    dropout=config.dropout,
                    activation=activation_str,
                    norm_type=config.norm_type,
                    temperature=pc_m.temperature,
                    forward_fast_mode=pc_m.forward_fast_mode,
                    forward_fast_min_topk=pc_m.forward_fast_min_topk,
                    use_subln=use_subln,
                )
                for _ in range(int(config.mtp_n_heads))
            ])

        self._init_weights()
        # H10: CUDA-graph caches for pure-PyTorch GLA decode & speculative verify
        self._cg_decode_cache: Dict[Tuple, Dict[str, Any]] = {}
        self._cg_verify_cache: Dict[Tuple, Dict[str, Any]] = {}

    def clear_cuda_graph_cache(self) -> None:
        """Drop captured decode/verify CUDA graphs (call on weight/mode changes)."""
        self._cg_decode_cache.clear()
        self._cg_verify_cache.clear()

    def train(self, mode: bool = True):
        if mode or mode != self.training:
            self.clear_cuda_graph_cache()
        return super().train(mode)

    @staticmethod
    def _unwrap_attn(attn: nn.Module) -> nn.Module:
        return attn.inner if isinstance(attn, HybridAttention) else attn

    def _can_use_cuda_graph_decode(
        self,
        device: torch.device,
        attention_mask: Optional[torch.Tensor],
    ) -> bool:
        if device.type != "cuda" or attention_mask is not None or self.config.enable_early_exit:
            return False
        if len(self.layers) == 0:
            return False
        for layer in self.layers:
            inner = self._unwrap_attn(layer.attention)
            if not isinstance(inner, (GatedLinearRecurrence, MultiHeadAttention)):
                return False
            if isinstance(layer.ffn, MoECompositionalFFN) and getattr(layer.ffn, "dispatch_mode", "legacy") != "recipe_merge":
                return False
        return True

    def _ensure_rope_caches(self, min_len: int, device: torch.device) -> int:
        max_len = int(min_len)
        for layer in self.layers:
            inner = self._unwrap_attn(layer.attention)
            rope = getattr(inner, "rope", None)
            if rope is not None:
                rope.ensure_cache(max_len, device)
                max_len = max(max_len, int(rope.cos_cached.size(0)))
        return max_len

    def _get_or_capture_decode_graph(
        self,
        batch_size: int,
        amp_dtype: Optional[torch.dtype],
        device: torch.device,
        min_rope_len: int,
    ) -> Dict[str, Any]:
        target_rope_len = max(self.config.max_seq_len + 16, int(min_rope_len))
        key = (batch_size, amp_dtype, str(device))
        cached = self._cg_decode_cache.get(key)
        if cached is not None and cached["rope_len"] >= target_rope_len:
            return cached

        rope_len = self._ensure_rope_caches(target_rope_len, device)
        kv_dtype = amp_dtype if amp_dtype is not None else torch.float32
        tok_buf = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        pos_buf = torch.zeros((1,), dtype=torch.long, device=device)
        k_positions = torch.arange(rope_len, dtype=torch.long, device=device)
        states_buf: List[Any] = []
        is_mha_layer: List[bool] = []
        for layer in self.layers:
            inner = self._unwrap_attn(layer.attention)
            if isinstance(inner, GatedLinearRecurrence):
                states_buf.append(
                    torch.zeros(
                        (batch_size, inner.n_heads, inner.d_head, inner.d_head),
                        dtype=torch.float32,
                        device=device,
                    )
                )
                is_mha_layer.append(False)
            else:
                k_buf = torch.zeros(
                    (batch_size, inner.n_heads, rope_len, inner.d_head),
                    dtype=kv_dtype,
                    device=device,
                )
                v_buf = torch.zeros(
                    (batch_size, inner.n_heads, rope_len, inner.d_head),
                    dtype=kv_dtype,
                    device=device,
                )
                states_buf.append((k_buf, v_buf))
                is_mha_layer.append(True)

        from contextlib import nullcontext
        autocast_ctx = (
            torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
            if amp_dtype is not None
            else nullcontext()
        )

        def _step_fn() -> torch.Tensor:
            with autocast_ctx:
                h = self.token_embedding(tok_buf)
                if self.position_embedding is not None:
                    h = h + self.position_embedding(pos_buf).unsqueeze(0)
                for i, layer in enumerate(self.layers):
                    inner = self._unwrap_attn(layer.attention)
                    if is_mha_layer[i]:
                        k_buf, v_buf = states_buf[i]
                        attn_out = inner.forward_decode_static(
                            layer.norm1(h), k_buf, v_buf, pos_buf, k_positions
                        )
                    else:
                        attn_out, new_state = inner(
                            layer.norm1(h),
                            past_kv=states_buf[i],
                            use_cache=True,
                            past_len=pos_buf,
                        )
                        states_buf[i].copy_(new_state)
                    h = h + attn_out
                    ffn_res = layer.ffn(layer.norm2(h))
                    h = h + (ffn_res["output"] if isinstance(ffn_res, dict) else ffn_res)
                    if layer.ffn_extra_ticks is not None:
                        for t_idx in range(len(layer.ffn_extra_ticks)):
                            t_res = layer.ffn_extra_ticks[t_idx](layer.ffn_extra_norms[t_idx](h))
                            t_out = t_res["output"] if isinstance(t_res, dict) else t_res
                            if layer.ffn_loop_gates is not None:
                                h = h + torch.sigmoid(layer.ffn_loop_gates[t_idx](h)) * t_out
                            else:
                                h = h + layer.ffn_loop_scales[t_idx] * t_out
                h = self.final_norm(h)
                return self.lm_head(h)[:, 0, :]

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            torch.cuda.synchronize(device)
            for _ in range(3):
                logits_buf = _step_fn()
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                logits_buf = _step_fn()
            torch.cuda.synchronize(device)

        entry = {
            "graph": g,
            "tok_buf": tok_buf,
            "pos_buf": pos_buf,
            "k_positions": k_positions,
            "states_buf": states_buf,
            "is_mha_layer": is_mha_layer,
            "logits_buf": logits_buf,
            "rope_len": rope_len,
        }
        self._cg_decode_cache[key] = entry
        return entry

    def _get_or_capture_verify_graph(
        self,
        batch_size: int,
        k_cand: int,
        amp_dtype: Optional[torch.dtype],
        device: torch.device,
        min_rope_len: int,
        m_draft: int = 0,
    ) -> Dict[str, Any]:
        target_rope_len = max(self.config.max_seq_len + 16, int(min_rope_len))
        key = (batch_size, int(k_cand), int(m_draft), amp_dtype, str(device))
        cached = self._cg_verify_cache.get(key)
        if cached is not None and cached["rope_len"] >= target_rope_len:
            return cached

        rope_len = self._ensure_rope_caches(target_rope_len, device)
        cand_buf = torch.zeros((batch_size, k_cand), dtype=torch.long, device=device)
        pos_buf = torch.arange(k_cand, dtype=torch.long, device=device)
        states_buf = [
            torch.zeros(
                (batch_size, layer.attention.n_heads, layer.attention.d_head, layer.attention.d_head),
                dtype=torch.float32,
                device=device,
            )
            for layer in self.layers
        ]
        saved_states_buf = [
            torch.zeros(
                (k_cand, batch_size, layer.attention.n_heads, layer.attention.d_head, layer.attention.d_head),
                dtype=torch.float32,
                device=device,
            )
            for layer in self.layers
        ]

        from contextlib import nullcontext
        autocast_ctx = (
            torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
            if amp_dtype is not None
            else nullcontext()
        )

        def _verify_fn() -> Tuple[torch.Tensor, torch.Tensor]:
            with autocast_ctx:
                h = self.token_embedding(cand_buf)
                if self.position_embedding is not None:
                    h = h + self.position_embedding(pos_buf).unsqueeze(0)
                for i, layer in enumerate(self.layers):
                    attn_out, st_stack = layer.attention.forward_decode_verify(
                        layer.norm1(h),
                        states_buf[i],
                        pos_buf,
                    )
                    saved_states_buf[i].copy_(st_stack)
                    h = h + attn_out
                    ffn_res = layer.ffn(layer.norm2(h))
                    h = h + (ffn_res["output"] if isinstance(ffn_res, dict) else ffn_res)
                    if layer.ffn_extra_ticks is not None:
                        for t_idx in range(len(layer.ffn_extra_ticks)):
                            t_res = layer.ffn_extra_ticks[t_idx](layer.ffn_extra_norms[t_idx](h))
                            t_out = t_res["output"] if isinstance(t_res, dict) else t_res
                            if layer.ffn_loop_gates is not None:
                                h = h + torch.sigmoid(layer.ffn_loop_gates[t_idx](h)) * t_out
                            else:
                                h = h + layer.ffn_loop_scales[t_idx] * t_out
                h_final = self.final_norm(h)
                logits = self.lm_head(h_final)
                return logits, h_final

        draft_graph = None
        h_draft_buf = None
        draft_toks_buf = None

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            torch.cuda.synchronize(device)
            for _ in range(3):
                logits_buf, hidden_buf = _verify_fn()
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                logits_buf, hidden_buf = _verify_fn()
            torch.cuda.synchronize(device)

            if m_draft > 0 and self.mtp_heads is not None and len(self.mtp_heads) >= m_draft:
                h_draft_buf = torch.zeros(
                    (batch_size, 1, self.config.d_model),
                    dtype=hidden_buf.dtype,
                    device=device,
                )

                def _draft_fn() -> torch.Tensor:
                    with autocast_ctx:
                        h_m = h_draft_buf
                        toks = []
                        for hi in range(m_draft):
                            h_m = self.mtp_heads[hi](h_m)
                            toks.append(self.lm_head(h_m[:, -1, :]).argmax(dim=-1, keepdim=True))
                        return torch.cat(toks, dim=1)

                for _ in range(3):
                    draft_toks_buf = _draft_fn()
                torch.cuda.synchronize(device)

                draft_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(draft_graph):
                    draft_toks_buf = _draft_fn()
                torch.cuda.synchronize(device)

        entry = {
            "graph": g,
            "cand_buf": cand_buf,
            "pos_buf": pos_buf,
            "states_buf": states_buf,
            "saved_states_buf": saved_states_buf,
            "logits_buf": logits_buf,
            "hidden_buf": hidden_buf,
            "rope_len": rope_len,
            "draft_graph": draft_graph,
            "h_draft_buf": h_draft_buf,
            "draft_toks_buf": draft_toks_buf,
        }
        self._cg_verify_cache[key] = entry
        return entry

    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.token_embedding.weight, mean=0, std=0.02)
        if self.position_embedding is not None:
            nn.init.normal_(self.position_embedding.weight, mean=0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List] = None,
        use_cache: bool = False,
        past_len_override: Optional[int] = None,
        return_logits: bool = True,
        return_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            input_ids: Token IDs (batch, seq)
            attention_mask: Optional attention mask
            labels: Optional labels for loss computation
            past_key_values: Cached states from prior forward pass
            use_cache: Whether to return cached states
            past_len_override: Explicit position offset for recurrence models

        Returns:
            Dictionary with 'logits', optionally 'loss', and 'aux_loss' (for MoE)
        """
        batch_size, seq_len = input_ids.shape

        # Get embeddings (offset positions if using KV cache)
        past_len = 0
        if past_len_override is not None:
            past_len = past_len_override
        elif past_key_values is not None and len(past_key_values) > 0:
            for c in past_key_values:
                if isinstance(c, tuple):
                    # MHA cache: (K, V) where K is (B, H, T, D)
                    past_len = c[0].size(2)
                    break
        x = self.token_embedding(input_ids)
        if self.position_embedding is not None:
            positions = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0)
            x = x + self.position_embedding(positions)
        x = self.dropout(x)

        # Transform attention mask if provided
        attn_mask = None
        if attention_mask is not None:
            # If using KV cache, extend mask to cover past tokens (assume past tokens are valid)
            if past_len > 0 and attention_mask.size(1) == seq_len:
                pad = torch.ones(
                    attention_mask.size(0),
                    past_len,
                    device=attention_mask.device,
                    dtype=attention_mask.dtype
                )
                attention_mask = torch.cat([pad, attention_mask], dim=1)
            # Convert (batch, seq) mask to (batch, 1, 1, seq) for broadcasting.
            # Use autocast dtype finfo.min / 2 so fp16 never overflows to -inf when cast.
            mask_dtype = torch.get_autocast_gpu_dtype() if (x.is_cuda and torch.is_autocast_enabled()) else x.dtype
            mask_fill = torch.finfo(mask_dtype).min / 2.0
            attn_mask = (1.0 - attention_mask.to(dtype=x.dtype).unsqueeze(1).unsqueeze(2)) * mask_fill

        # Apply transformer blocks and collect aux_losses
        total_aux_loss = 0.0
        exit_confidences: List[torch.Tensor] = []
        present_key_values = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = None
            if past_key_values is not None:
                past_kv = past_key_values[i]
            if use_cache:
                x, present_kv = layer(x, attn_mask, use_cache=True, past_kv=past_kv, past_len=past_len)
                present_key_values.append(present_kv)
            else:
                x = layer(x, attn_mask, past_len=past_len)
            total_aux_loss = total_aux_loss + layer.get_aux_loss()
            if self.training:
                layer_exit_conf = layer.get_exit_confidence()
                if layer_exit_conf is not None:
                    exit_confidences.append(layer_exit_conf)

        # Final norm
        h_final = self.final_norm(x)

        # LM head + optional loss (skip full logits materialization & contiguous copy when return_logits=False)
        if labels is not None and not return_logits:
            shift_x = h_final[:, :-1, :].reshape(-1, h_final.size(-1))
            shift_logits = self.lm_head(shift_x)
            shift_labels = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(
                shift_logits,
                shift_labels,
                ignore_index=-100,
            )
            output = {"loss": loss}
        else:
            logits = self.lm_head(h_final)
            output = {"logits": logits}

        if return_hidden:
            output["hidden_states"] = h_final
        if use_cache:
            output["past_key_values"] = present_key_values
        if self.training and exit_confidences:
            output["exit_confidences"] = torch.stack(exit_confidences, dim=0)

        # Include aux_loss for MoE (averaged across layers so weight is depth-invariant)
        if isinstance(total_aux_loss, torch.Tensor):
            output["aux_loss"] = total_aux_loss / max(1, len(self.layers))
        elif total_aux_loss != 0.0:
            output["aux_loss"] = total_aux_loss / max(1, len(self.layers))

        # Compute loss if labels provided and full logits were materialized
        if labels is not None and return_logits:
            # Shift for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
            output["loss"] = loss

        # H4: Multi-Token Prediction auxiliary loss (head m predicts t + m + 2)
        if labels is not None and self.mtp_heads is not None and self.training:
            h_m = h_final
            mtp_losses = []
            for m_idx, head in enumerate(self.mtp_heads):
                h_m = head(h_m)
                offset = m_idx + 2
                if seq_len > offset:
                    mtp_logits = self.lm_head(h_m[:, :-offset, :].reshape(-1, h_m.size(-1)))
                    mtp_targets = labels[:, offset:].reshape(-1)
                    mtp_losses.append(
                        F.cross_entropy(mtp_logits, mtp_targets, ignore_index=-100)
                    )
            if mtp_losses:
                output["mtp_loss"] = sum(mtp_losses) / len(mtp_losses)

        return output

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        precision: Optional[str] = None,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        Args:
            input_ids: Initial token IDs (batch, seq)
            attention_mask: Optional attention mask for prefill
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Top-p (nucleus) sampling
            do_sample: Whether to sample or use greedy decoding
            precision: Optional autocast precision ("bf16", "fp16", "fp32")

        Returns:
            Generated token IDs (batch, seq + max_new_tokens)
        """
        was_training = self.training
        self.eval()
        device = input_ids.device

        # Resolve autocast dtype
        amp_dtype = None
        if device.type == "cuda":
            if precision is None:
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                prec = precision.lower()
                if prec == "bf16":
                    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                elif prec == "fp16":
                    amp_dtype = torch.float16
                else:
                    amp_dtype = None

        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        past_key_values = None

        try:
            from contextlib import nullcontext
        except ImportError:
            class nullcontext:
                def __enter__(self):
                    return None
                def __exit__(self, *args):
                    return False

        autocast_ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()

        uses_recurrence = self._attn_uses_recurrence
        recurrence_step = 0  # Track position offset for recurrence models
        self.reset_early_exit_metrics()

        def _select_next_token(logits_in: torch.Tensor) -> torch.Tensor:
            logits = logits_in
            if temperature > 0 and temperature != 1.0:
                logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")
            if do_sample and temperature > 0:
                probs = F.softmax(logits, dim=-1)
                return torch.multinomial(probs, num_samples=1)
            return torch.argmax(logits, dim=-1, keepdim=True)

        # H10: CUDA-Graphed pure-PyTorch GLA decode path (10x+ faster B=1 decode)
        can_cg = (
            use_cuda_graph
            and max_new_tokens > 0
            and self._can_use_cuda_graph_decode(device, attention_mask)
            and (
                self.position_embedding is None
                or min(input_ids.size(1), self.config.max_seq_len) + max_new_tokens <= self.config.max_seq_len
            )
        )
        if can_cg:
            B = input_ids.size(0)
            prompt = input_ids[:, -self.config.max_seq_len:] if input_ids.size(1) > self.config.max_seq_len else input_ids
            start_pos = prompt.size(1)
            # Capture BEFORE outer autocast & BEFORE prefill so no autocast cache
            # pointers leak into the graph and RoPE cos/sin buffers stay aligned.
            cg = None
            if max_new_tokens > 1:
                cg = self._get_or_capture_decode_graph(B, amp_dtype, device, start_pos + max_new_tokens + 4)

            with torch.no_grad(), autocast_ctx:
                pre_out = self.forward(prompt, use_cache=True)
                logits_0 = pre_out["logits"][:, -1, :]
                past_kv = pre_out["past_key_values"]
                generated = torch.empty((B, max_new_tokens), dtype=torch.long, device=device)
                next_tok = _select_next_token(logits_0.clone() if (top_k is not None or top_p is not None) else logits_0)
                generated[:, 0] = next_tok[:, 0]

                if cg is not None:
                    for i, st in enumerate(past_kv):
                        if cg["is_mha_layer"][i]:
                            pk, pv = st
                            k_buf, v_buf = cg["states_buf"][i]
                            k_buf[:, :, :start_pos, :].copy_(pk.to(dtype=k_buf.dtype))
                            v_buf[:, :, :start_pos, :].copy_(pv.to(dtype=v_buf.dtype))
                        else:
                            cg["states_buf"][i].copy_(st.to(dtype=torch.float32))
                    pos_range = torch.arange(start_pos, start_pos + max_new_tokens - 1, device=device, dtype=torch.long)
                    need_clone = (top_k is not None) or (top_p is not None)
                    for step_i in range(max_new_tokens - 1):
                        cg["tok_buf"].copy_(next_tok)
                        cg["pos_buf"].copy_(pos_range[step_i : step_i + 1])
                        cg["graph"].replay()
                        l_buf = cg["logits_buf"].clone() if need_clone else cg["logits_buf"]
                        next_tok = _select_next_token(l_buf)
                        generated[:, step_i + 1] = next_tok[:, 0]

            if was_training:
                self.train()
            return torch.cat([input_ids, generated], dim=1)

        with torch.inference_mode(), autocast_ctx:
            for _ in range(max_new_tokens):
                # Keep sequence length within max_seq_len without full prefill resets for MHA caches
                if input_ids.size(1) > self.config.max_seq_len:
                    overflow = input_ids.size(1) - self.config.max_seq_len
                    input_ids = input_ids[:, -self.config.max_seq_len:]
                    if attention_mask is not None:
                        attention_mask = attention_mask[:, -self.config.max_seq_len:]
                    if past_key_values is not None and len(past_key_values) > 0 and all(isinstance(c, tuple) for c in past_key_values):
                        keep = self.config.max_seq_len - 1
                        past_key_values = [
                            (pk[:, :, -keep:, :], pv[:, :, -keep:, :]) if isinstance(pk, torch.Tensor) else (pk, pv)
                            for (pk, pv) in past_key_values
                        ]
                    else:
                        past_key_values = None
                        recurrence_step = 0

                if past_key_values is None:
                    idx_cond = input_ids
                    attn = attention_mask
                    past_len_override = None
                else:
                    idx_cond = input_ids[:, -1:]
                    attn = attention_mask
                    past_len_override = recurrence_step if uses_recurrence else None

                outputs = self.forward(
                    idx_cond,
                    attention_mask=attn,
                    past_key_values=past_key_values,
                    use_cache=True,
                    past_len_override=past_len_override,
                )
                logits = outputs["logits"][:, -1, :]  # Get last token logits
                past_key_values = outputs.get("past_key_values", None)
                recurrence_step = input_ids.size(1)  # Track total tokens for position offset

                # Apply temperature (skip if 0, will use argmax below)
                if temperature > 0 and temperature != 1.0:
                    logits = logits / temperature

                # Apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float('-inf')

                # Apply top-p (nucleus) filtering
                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')

                # Sample or greedy (use argmax if temperature=0 or do_sample=False)
                if do_sample and temperature > 0:
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)

                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if attention_mask is not None:
                    one = torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=attention_mask.device)
                    attention_mask = torch.cat([attention_mask, one], dim=1)

        if was_training:
            self.train()

        return input_ids

    def generate_speculative(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        n_draft: Optional[int] = None,
        precision: Optional[str] = None,
        use_cuda_graph: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Lossless greedy elastic self-speculative decoding using composition-only MTP heads (H4).

        Drafts `n_draft` future tokens directly from the model's last hidden state
        via lightweight MTP heads (0 extra trunk passes), then verifies all `1 + n_draft`
        tokens in ONE parallel forward pass with exact GLA/KV-cache rollback.
        Currently supports batch_size == 1 (exact match to greedy `generate()`).
        """
        if self.mtp_heads is None or len(self.mtp_heads) == 0:
            raise ValueError("generate_speculative requires mtp_heads (config.mtp_n_heads > 0)")
        if input_ids.size(0) != 1:
            raise ValueError("generate_speculative currently requires batch_size == 1")

        was_training = self.training
        self.eval()
        device = input_ids.device

        amp_dtype = None
        if device.type == "cuda":
            if precision is None:
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                prec = precision.lower()
                if prec == "bf16":
                    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                elif prec == "fp16":
                    amp_dtype = torch.float16

        from contextlib import nullcontext
        autocast_ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()

        m_draft = len(self.mtp_heads) if n_draft is None else max(0, min(len(self.mtp_heads), int(n_draft)))
        uses_recurrence = self._attn_uses_recurrence
        orig_len = input_ids.size(1)
        generated = 0
        verify_steps = 0
        total_drafted = 0
        total_accepted = 0

        can_cg_spec = (
            use_cuda_graph
            and m_draft > 0
            and max_new_tokens > 0
            and self._can_use_cuda_graph_decode(device, None)
            and all(isinstance(layer.attention, GatedLinearRecurrence) for layer in self.layers)
            and (
                self.position_embedding is None
                or input_ids.size(1) + max_new_tokens + m_draft <= self.config.max_seq_len
            )
        )

        try:
            # Capture verify + draft graphs BEFORE outer autocast & BEFORE prefill
            cg_ver = None
            k_cand_fixed = 1 + m_draft
            if can_cg_spec:
                need_rope = input_ids.size(1) + max_new_tokens + k_cand_fixed + 4
                cg_ver = self._get_or_capture_verify_graph(
                    1, k_cand_fixed, amp_dtype, device, need_rope, m_draft=m_draft
                )

            with torch.no_grad(), autocast_ctx:
                pre_out = self.forward(input_ids, use_cache=True, return_hidden=True)
                past_kv = pre_out["past_key_values"]
                h_last = pre_out["hidden_states"][:, -1:, :]
                tok_0 = pre_out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
                cur_pos = input_ids.size(1)

                if cg_ver is not None:
                    for i, st in enumerate(past_kv):
                        cg_ver["states_buf"][i].copy_(st.to(dtype=torch.float32))
                    emitted_chunks = []
                    pos_base = torch.arange(k_cand_fixed, device=device, dtype=torch.long)
                    use_draft_graph = cg_ver["draft_graph"] is not None

                    while generated < max_new_tokens:
                        rem = max_new_tokens - generated
                        if rem <= 1:
                            emitted_chunks.append(tok_0.clone())
                            generated += 1
                            cur_pos += 1
                            break

                        if use_draft_graph:
                            cg_ver["h_draft_buf"].copy_(h_last.to(dtype=cg_ver["h_draft_buf"].dtype))
                            cg_ver["draft_graph"].replay()
                            cand = torch.cat([tok_0, cg_ver["draft_toks_buf"]], dim=1)
                        else:
                            drafts = []
                            h_m = h_last
                            for hi in range(m_draft):
                                h_m = self.mtp_heads[hi](h_m)
                                drafts.append(self.lm_head(h_m[:, -1, :]).argmax(dim=-1, keepdim=True))
                            cand = torch.cat([tok_0] + drafts, dim=1)  # (1, 1 + m_draft)

                        cg_ver["cand_buf"].copy_(cand)
                        cg_ver["pos_buf"].copy_(pos_base + cur_pos)
                        cg_ver["graph"].replay()

                        ver_preds = cg_ver["logits_buf"].argmax(dim=-1)  # (1, k_cand_fixed)
                        ver_hidden = cg_ver["hidden_buf"]  # (1, k_cand_fixed, D)

                        k_eff = min(m_draft, rem - 1)
                        n_accept = 0
                        while n_accept < k_eff and int(ver_preds[0, n_accept].item()) == int(cand[0, n_accept + 1].item()):
                            n_accept += 1

                        n_emit = 1 + n_accept
                        emitted_chunks.append(cand[:, :n_emit].clone())
                        generated += n_emit
                        cur_pos += n_emit
                        verify_steps += 1
                        total_drafted += k_eff
                        total_accepted += n_accept

                        tok_0 = ver_preds[:, n_accept : n_accept + 1].clone()
                        h_last = ver_hidden[:, n_accept : n_accept + 1, :].clone()
                        for i in range(len(self.layers)):
                            cg_ver["states_buf"][i].copy_(cg_ver["saved_states_buf"][i][n_accept])

                    if emitted_chunks:
                        input_ids = torch.cat([input_ids] + emitted_chunks, dim=1)
                else:
                    while generated < max_new_tokens:
                        rem = max_new_tokens - generated
                        if rem <= 1 or m_draft <= 0:
                            input_ids = torch.cat([input_ids, tok_0], dim=1)
                            generated += 1
                            cur_pos += 1
                            if generated >= max_new_tokens:
                                break
                            step_out = self.forward(
                                tok_0,
                                past_key_values=past_kv,
                                use_cache=True,
                                past_len_override=(cur_pos - 1) if uses_recurrence else None,
                                return_hidden=True,
                            )
                            past_kv = step_out["past_key_values"]
                            h_last = step_out["hidden_states"][:, -1:, :]
                            tok_0 = step_out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
                            verify_steps += 1
                            continue

                        k_draft = min(m_draft, rem - 1)
                        drafts = []
                        h_m = h_last
                        for hi in range(k_draft):
                            h_m = self.mtp_heads[hi](h_m)
                            drafts.append(self.lm_head(h_m[:, -1, :]).argmax(dim=-1, keepdim=True))
                        cand = torch.cat([tok_0] + drafts, dim=1)  # (1, 1 + k_draft)
                        k_cand = cand.size(1)

                        prev_kv = list(past_kv)
                        base_k_len = None
                        for c in prev_kv:
                            if isinstance(c, tuple):
                                base_k_len = c[0].size(2)
                                break

                        for layer in self.layers:
                            if hasattr(layer.attention, "_save_verify_kvg"):
                                layer.attention._save_verify_kvg = True
                        try:
                            ver_out = self.forward(
                                cand,
                                past_key_values=past_kv,
                                use_cache=True,
                                past_len_override=cur_pos if uses_recurrence else None,
                                return_hidden=True,
                            )
                        finally:
                            for layer in self.layers:
                                if hasattr(layer.attention, "_save_verify_kvg"):
                                    layer.attention._save_verify_kvg = False

                        new_kv = ver_out["past_key_values"]
                        ver_preds = ver_out["logits"].argmax(dim=-1)  # (1, k_cand)
                        ver_hidden = ver_out["hidden_states"]  # (1, k_cand, D)

                        # Longest matching prefix: ver_preds[0, j] predicts cand[0, j+1]
                        n_accept = 0
                        while n_accept < k_draft and int(ver_preds[0, n_accept].item()) == int(cand[0, n_accept + 1].item()):
                            n_accept += 1

                        n_emit = 1 + n_accept
                        emitted = cand[:, :n_emit]
                        input_ids = torch.cat([input_ids, emitted], dim=1)
                        generated += n_emit
                        cur_pos += n_emit
                        verify_steps += 1
                        total_drafted += k_draft
                        total_accepted += n_accept

                        next_tok_0 = ver_preds[:, n_accept : n_accept + 1]
                        next_h_last = ver_hidden[:, n_accept : n_accept + 1, :]

                        if n_accept == k_draft:
                            past_kv = new_kv
                        else:
                            rolled = []
                            for i, c in enumerate(prev_kv):
                                if isinstance(c, tuple):
                                    keep = base_k_len + n_emit
                                    rolled.append((new_kv[i][0][:, :, :keep, :], new_kv[i][1][:, :, :keep, :]))
                                elif hasattr(self.layers[i].attention, "advance_state_subset"):
                                    rolled.append(self.layers[i].attention.advance_state_subset(c, n_emit))
                                else:
                                    rolled.append(new_kv[i])
                            past_kv = rolled

                        tok_0 = next_tok_0
                        h_last = next_h_last
        finally:
            for layer in self.layers:
                if hasattr(layer.attention, "_save_verify_kvg"):
                    layer.attention._save_verify_kvg = False
                    layer.attention._last_verify_kvg = None
            if was_training:
                self.train()

        if input_ids.size(1) > orig_len + max_new_tokens:
            input_ids = input_ids[:, : orig_len + max_new_tokens]

        stats = {
            "generated_tokens": generated,
            "verify_steps": verify_steps,
            "total_drafted": total_drafted,
            "total_accepted": total_accepted,
            "mean_tokens_per_step": generated / max(1, verify_steps),
            "acceptance_rate": total_accepted / max(1, total_drafted),
        }
        return input_ids, stats

    def update_caches(self) -> None:
        """
        Update caches for all layers (e.g. top-k indices).
        Should be called at the start of each training step.
        """
        for layer in self.layers:
            if hasattr(layer.ffn, "update_topk_cache"):
                layer.ffn.update_topk_cache()

    def get_all_entropy(self) -> Dict[str, float]:
        """Get entropy for all compositional FFN layers."""
        entropy = {}
        for i, layer in enumerate(self.layers):
            layer_entropy = layer.get_ffn_entropy()
            if layer_entropy is not None:
                entropy[f"layer_{i}_fc1"] = layer_entropy["fc1_entropy"]
                entropy[f"layer_{i}_fc2"] = layer_entropy["fc2_entropy"]
        return entropy

    def get_primitive_usage(self) -> Dict[str, torch.Tensor]:
        """Get primitive usage weights for all layers."""
        usage = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer.ffn, CompositionalFFN):
                weights = layer.ffn.get_composition_weights()
                usage[f"layer_{i}_fc1"] = weights["fc1_weights"].detach()
                usage[f"layer_{i}_fc2"] = weights["fc2_weights"].detach()
            elif isinstance(layer.ffn, MoECompositionalFFN):
                # For MoE, get expert composition weights
                fc1_weights, fc2_weights = layer.ffn.expert_compositions.get_all_expert_weights()
                usage[f"layer_{i}_fc1_experts"] = fc1_weights.detach()
                usage[f"layer_{i}_fc2_experts"] = fc2_weights.detach()
        return usage

    def get_moe_metrics(self) -> Optional[Dict[str, Any]]:
        """Get MoE-specific metrics for all layers."""
        metrics = {}
        has_moe = False

        for i, layer in enumerate(self.layers):
            layer_metrics = layer.get_moe_metrics()
            if layer_metrics is not None:
                has_moe = True
                metrics[f"layer_{i}"] = layer_metrics

        if not has_moe:
            return None

        # Compute aggregate metrics from layer metrics only
        layer_metrics = [m for k, m in metrics.items() if k.startswith("layer_")]
        router_entropies = [m["router_entropy"] for m in layer_metrics]
        metrics["mean_router_entropy"] = sum(router_entropies) / len(router_entropies)

        expert_sims = [m["expert_similarity"]["mean_similarity"] for m in layer_metrics]
        metrics["mean_expert_similarity"] = sum(expert_sims) / len(expert_sims)

        return metrics

    def swap_tiers(self, optimizer) -> int:
        """
        Iterate all primitive banks and call maybe_swap() on tiered banks.

        Args:
            optimizer: The optimizer to transfer Adam states

        Returns:
            Number of banks that performed a swap
        """
        n_swapped = 0
        if self.primitive_banks is not None:
            from .tiered_bank import TieredPrimitiveBank
            for bank in list(self.primitive_banks.fc1_banks.values()) + list(self.primitive_banks.fc2_banks.values()):
                if isinstance(bank, TieredPrimitiveBank):
                    if bank.maybe_swap(optimizer):
                        n_swapped += 1
        return n_swapped

    def reset_early_exit_metrics(self) -> None:
        """Reset cumulative early-exit skip counters across all layers."""
        for layer in self.layers:
            layer._cum_skip_count = 0
            layer._cum_total_count = 0

    def get_early_exit_metrics(self) -> Optional[Dict[str, Any]]:
        """Get cumulative skip counts per layer for early exit (falls back to last pass)."""
        has_exit = False
        skip_ratios = {}
        total_skips = 0
        total_tokens = 0
        for i, layer in enumerate(self.layers):
            if layer.enable_early_exit and layer.exit_gate is not None:
                has_exit = True
                if getattr(layer, "_cum_total_count", 0) > 0:
                    skip = layer._cum_skip_count
                    total = layer._cum_total_count
                else:
                    skip = layer._last_skip_count
                    total = layer._last_total_count
                ratio = skip / max(total, 1)
                skip_ratios[f"layer_{i}"] = ratio
                total_skips += skip
                total_tokens += total

        if not has_exit:
            return None

        n_layers = len(self.layers)
        avg_skip_ratio = total_skips / max(total_tokens, 1)
        avg_layers = n_layers * (1.0 - avg_skip_ratio)

        return {
            "skip_ratios": skip_ratios,
            "avg_layers_per_token": avg_layers,
            "total_skips": total_skips,
            "total_tokens": total_tokens,
        }

    def fold_for_inference(self, mode: str = "auto") -> int:
        """Offline-fold static compositional FFN layers (and MTP heads) for fast inference."""
        self.clear_cuda_graph_cache()
        self.eval()
        n_folded = 0
        for layer in self.layers:
            if hasattr(layer.ffn, "fold_for_inference"):
                if layer.ffn.fold_for_inference(mode=mode):
                    n_folded += 1
            if getattr(layer, "ffn_extra_ticks", None) is not None:
                for tick_ffn in layer.ffn_extra_ticks:
                    if hasattr(tick_ffn, "fold_for_inference"):
                        tick_ffn.fold_for_inference(mode=mode)
        if self.mtp_heads is not None:
            for head in self.mtp_heads:
                head.fold_for_inference(mode=mode)
        return n_folded

    def unfold_for_inference(self) -> None:
        """Clear offline-folded inference weights from all FFN layers (and MTP heads)."""
        self.clear_cuda_graph_cache()
        for layer in self.layers:
            if hasattr(layer.ffn, "unfold_for_inference"):
                layer.ffn.unfold_for_inference()
            if getattr(layer, "ffn_extra_ticks", None) is not None:
                for tick_ffn in layer.ffn_extra_ticks:
                    if hasattr(tick_ffn, "unfold_for_inference"):
                        tick_ffn.unfold_for_inference()
        if self.mtp_heads is not None:
            for head in self.mtp_heads:
                head.unfold_for_inference()

    def is_moe_model(self) -> bool:
        """Check if this model uses MoE."""
        if len(self.layers) > 0:
            return isinstance(self.layers[0].ffn, MoECompositionalFFN)
        return False

    def parameter_count(self) -> Dict[str, int]:
        """Count parameters by component."""
        ffn_params = 0
        router_params = 0
        expert_params = 0
        subln_params = 0
        exit_gate_params = 0

        for layer in self.layers:
            if isinstance(layer.ffn, CompositionalFFN):
                ffn_params += sum(p.numel() for p in layer.ffn.composition_weights.parameters())
                if getattr(layer.ffn, "subln", None) is not None:
                    subln_params += sum(p.numel() for p in layer.ffn.subln.parameters())
            elif isinstance(layer.ffn, HyperCompositionalFFN):
                ffn_params += sum(p.numel() for p in layer.ffn.gate_proj.parameters())
                if getattr(layer.ffn, "subln", None) is not None:
                    subln_params += sum(p.numel() for p in layer.ffn.subln.parameters())
            elif isinstance(layer.ffn, MoECompositionalFFN):
                # Count router and expert composition params separately
                router_params += sum(p.numel() for p in layer.ffn.router.parameters())
                expert_params += sum(p.numel() for p in layer.ffn.expert_compositions.parameters())
                if getattr(layer.ffn, "subln", None) is not None:
                    subln_params += sum(p.numel() for p in layer.ffn.subln.parameters())
            else:
                ffn_params += sum(p.numel() for p in layer.ffn.parameters())
            if getattr(layer, "ffn_extra_ticks", None) is not None:
                for tick_ffn in layer.ffn_extra_ticks:
                    if isinstance(tick_ffn, CompositionalFFN):
                        ffn_params += sum(p.numel() for p in tick_ffn.composition_weights.parameters())
                        if getattr(tick_ffn, "subln", None) is not None:
                            subln_params += sum(p.numel() for p in tick_ffn.subln.parameters())
                    elif isinstance(tick_ffn, HyperCompositionalFFN):
                        ffn_params += sum(p.numel() for p in tick_ffn.gate_proj.parameters())
                        if getattr(tick_ffn, "subln", None) is not None:
                            subln_params += sum(p.numel() for p in tick_ffn.subln.parameters())
                    elif isinstance(tick_ffn, MoECompositionalFFN):
                        router_params += sum(p.numel() for p in tick_ffn.router.parameters())
                        expert_params += sum(p.numel() for p in tick_ffn.expert_compositions.parameters())
                        if getattr(tick_ffn, "subln", None) is not None:
                            subln_params += sum(p.numel() for p in tick_ffn.subln.parameters())
                    else:
                        ffn_params += sum(p.numel() for p in tick_ffn.parameters())
                if getattr(layer, "ffn_extra_norms", None) is not None:
                    subln_params += sum(p.numel() for p in layer.ffn_extra_norms.parameters())
                if getattr(layer, "ffn_loop_gates", None) is not None:
                    ffn_params += sum(p.numel() for p in layer.ffn_loop_gates.parameters())
                if getattr(layer, "ffn_loop_scales", None) is not None:
                    ffn_params += layer.ffn_loop_scales.numel()
            if getattr(layer, "exit_gate", None) is not None:
                exit_gate_params += sum(p.numel() for p in layer.exit_gate.parameters())

        counts = {
            "embedding": self.token_embedding.weight.numel() + (
                self.position_embedding.weight.numel() if self.position_embedding is not None else 0
            ),
            "attention": sum(
                sum(p.numel() for n, p in layer.attention.named_parameters() if "attn_banks" not in n)
                for layer in self.layers
            ),
            "ffn": ffn_params,
            "norm": sum(
                sum(p.numel() for p in layer.norm1.parameters()) +
                sum(p.numel() for p in layer.norm2.parameters())
                for layer in self.layers
            ) + sum(p.numel() for p in self.final_norm.parameters()) + subln_params,
        }

        if self.primitive_banks is not None:
            counts["primitive_banks"] = sum(
                p.numel() for p in self.primitive_banks.parameters()
            )
            warm_params = 0
            for bank in list(self.primitive_banks.fc1_banks.values()) + list(self.primitive_banks.fc2_banks.values()):
                if hasattr(bank, "A_warm") and bank.A_warm is not None:
                    warm_params += bank.A_warm.numel()
                if hasattr(bank, "B_warm") and bank.B_warm is not None:
                    warm_params += bank.B_warm.numel()
            if warm_params > 0:
                counts["primitive_banks_warm"] = warm_params

        if self.attn_primitive_banks is not None:
            counts["attn_primitive_banks"] = sum(
                p.numel() for p in self.attn_primitive_banks.parameters()
            )

        # Add MoE-specific parameter counts
        if router_params > 0:
            counts["router"] = router_params
        if expert_params > 0:
            counts["expert_compositions"] = expert_params
        if exit_gate_params > 0:
            counts["exit_gates"] = exit_gate_params
        if self.mtp_heads is not None:
            mtp_params = 0
            for head in self.mtp_heads:
                mtp_params += sum(p.numel() for p in head.norm.parameters())
                mtp_params += sum(p.numel() for p in head.ffn.composition_weights.parameters())
                if getattr(head.ffn, "subln", None) is not None:
                    mtp_params += sum(p.numel() for p in head.ffn.subln.parameters())
            if mtp_params > 0:
                counts["mtp_heads"] = mtp_params

        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts


def create_model(config: ModelConfig) -> PILONTransformer:
    """Create a PILON Transformer from config."""
    return PILONTransformer(config)


def create_baseline_model(config: ModelConfig) -> PILONTransformer:
    """Create a dense baseline model from config."""
    baseline_config = config.get_baseline_config()
    return PILONTransformer(baseline_config)


if __name__ == "__main__":
    # Test the model
    print("Testing PILONTransformer...")

    from .config import ModelConfig

    # Create model
    config = ModelConfig()
    model = PILONTransformer(config)

    print(f"\nModel config:")
    print(f"  d_model: {config.d_model}")
    print(f"  n_layers: {config.n_layers}")
    print(f"  ffn_type: {config.ffn_type}")

    # Test forward pass
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()

    outputs = model(input_ids, labels=labels)
    print(f"\nForward pass:")
    print(f"  Input shape: {input_ids.shape}")
    print(f"  Logits shape: {outputs['logits'].shape}")
    print(f"  Loss: {outputs['loss'].item():.4f}")

    # Test generation
    prompt = torch.randint(0, config.vocab_size, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, do_sample=False)
    print(f"\nGeneration:")
    print(f"  Prompt length: {prompt.shape[1]}")
    print(f"  Generated length: {generated.shape[1]}")

    # Parameter count
    param_counts = model.parameter_count()
    print(f"\nParameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    # Entropy
    entropy = model.get_all_entropy()
    print(f"\nEntropy (should be ~3.5 for uniform 32 primitives):")
    for name, value in list(entropy.items())[:4]:
        print(f"  {name}: {value:.2f}")

    # Test baseline
    print("\n--- Testing Baseline Model ---")
    baseline = create_baseline_model(config)
    baseline_outputs = baseline(input_ids, labels=labels)
    print(f"Baseline loss: {baseline_outputs['loss'].item():.4f}")
    print(f"Baseline params: {baseline.parameter_count()['total']:,}")
