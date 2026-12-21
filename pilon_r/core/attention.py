"""
Phase C Attention Modules for PILON-R.

Four attention variants plus a factory function:

1. CompositionalMHA        -- MHA with compositional Q/K/V projections via primitive banks
2. GatedLinearRecurrence   -- RWKV-inspired gated linear recurrence (sequential prototype)
3. CompositionalGatedRecurrence -- GatedLinearRecurrence with compositional projections
4. HybridAttention         -- Layer-dependent dispatch (recurrence for early, MHA for late)

The standard MultiHeadAttention lives in model.py and is reused via the factory.

NOTE on torch.compile: The training path uses a parallel linear recurrence via
cumulative sums in log-space (no sequential loops), making it fully compatible with
torch.compile. The sequential loop is only used during incremental generation (T=1)
where compile is not needed.
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pilon_r.core.primitives import PrimitiveBank, _RMSNorm


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE)
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) with fp32 sin/cos caching and dynamic
    length extension. Supports both (B, H, T, D) and (B, T, H, D) layouts.
    """

    def __init__(self, d_head: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"RoPE requires even d_head, got {d_head}")
        self.d_head = d_head
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, d_head)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def ensure_cache(self, seq_len: int, device: torch.device) -> None:
        """Pre-populate cos/sin cache on `device` up to at least `seq_len` (CUDA-graph safe)."""
        if seq_len <= self.cos_cached.size(0) and self.cos_cached.device == device:
            return
        new_len = max(int(seq_len), int(self.cos_cached.size(0)))
        t = torch.arange(new_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def _get_cos_sin(self, total_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if total_len > self.cos_cached.size(0) or self.cos_cached.device != device:
            self.ensure_cache(total_len, device)
        return self.cos_cached[:total_len].to(dtype=dtype), self.sin_cached[:total_len].to(dtype=dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        d = x.size(-1) // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        offset: Union[int, torch.Tensor] = 0,
        seq_dim: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(seq_dim)
        if isinstance(offset, torch.Tensor):
            # 1D tensor of integer positions (len == seq_len); zero host sync / CUDA-graph safe
            cos = self.cos_cached.index_select(0, offset).to(dtype=q.dtype)
            sin = self.sin_cached.index_select(0, offset).to(dtype=q.dtype)
        else:
            cos, sin = self._get_cos_sin(offset + seq_len, q.device, q.dtype)
            cos = cos[offset:offset + seq_len]
            sin = sin[offset:offset + seq_len]
        if seq_dim == 2:
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif seq_dim == 1:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported seq_dim={seq_dim}")
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot


# ---------------------------------------------------------------------------
# Attention Primitive Banks (analogous to BandPrimitiveBanks for FFN)
# ---------------------------------------------------------------------------

class AttentionPrimitiveBanks(nn.Module):
    """
    Primitive banks for compositional attention Q/K/V projections.

    Organized by bands, mirroring BandPrimitiveBanks. Each band has three
    banks: one each for Q, K, and V projections. Layers in the same band
    share the same banks.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        n_primitives: int,
        rank: int,
        bands: List[Dict],  # [{"name": "early", "layers": [0,1,2]}, ...]
        ternary: bool = False,
        activation_bits: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_out = n_heads * d_head
        self.n_primitives = n_primitives
        self.rank = rank
        self.bands = bands

        # Layer -> band mapping
        self.layer_to_band: Dict[int, str] = {}
        for band in bands:
            for layer_idx in band["layers"]:
                self.layer_to_band[layer_idx] = band["name"]

        # Three banks per band: Q, K, V (all project d_model -> n_heads * d_head)
        self.q_banks = nn.ModuleDict()
        self.k_banks = nn.ModuleDict()
        self.v_banks = nn.ModuleDict()

        for band in bands:
            name = band["name"]
            for prefix, bank_dict in [("q", self.q_banks),
                                      ("k", self.k_banks),
                                      ("v", self.v_banks)]:
                bank_dict[name] = PrimitiveBank(
                    d_in=d_model,
                    d_out=self.d_out,
                    n_primitives=n_primitives,
                    rank=rank,
                    name=f"{name}_{prefix}",
                    ternary=ternary,
                    activation_bits=activation_bits,
                )

    def get_q_bank(self, layer_idx: int) -> PrimitiveBank:
        return self.q_banks[self.layer_to_band[layer_idx]]

    def get_k_bank(self, layer_idx: int) -> PrimitiveBank:
        return self.k_banks[self.layer_to_band[layer_idx]]

    def get_v_bank(self, layer_idx: int) -> PrimitiveBank:
        return self.v_banks[self.layer_to_band[layer_idx]]

    def get_band_name(self, layer_idx: int) -> str:
        return self.layer_to_band[layer_idx]

    def parameter_count(self) -> Dict[str, int]:
        counts = {}
        for prefix, banks in [("q", self.q_banks), ("k", self.k_banks), ("v", self.v_banks)]:
            for name, bank in banks.items():
                counts[f"{prefix}_{name}"] = bank.parameter_count()
        counts["total"] = sum(counts.values())
        return counts


# ---------------------------------------------------------------------------
# Attention Composition Weights (analogous to LayerCompositionWeights)
# ---------------------------------------------------------------------------

class AttentionCompositionWeights(nn.Module):
    """
    Per-layer composition weights for combining attention primitives.

    Each layer has three sets of learned logits (Q, K, V) that determine
    how to combine primitives from the shared banks.
    """

    def __init__(
        self,
        n_primitives: int,
        top_k: int,
        layer_idx: int,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.n_primitives = n_primitives
        self.top_k = top_k
        self.layer_idx = layer_idx
        self.temperature = temperature

        # Learnable logits for Q, K, V
        self.q_logits = nn.Parameter(torch.zeros(n_primitives))
        self.k_logits = nn.Parameter(torch.zeros(n_primitives))
        self.v_logits = nn.Parameter(torch.zeros(n_primitives))

        # Small perturbation to break symmetry
        nn.init.normal_(self.q_logits, mean=0, std=0.01)
        nn.init.normal_(self.k_logits, mean=0, std=0.01)
        nn.init.normal_(self.v_logits, mean=0, std=0.01)

    def get_q_weights(self) -> torch.Tensor:
        return F.softmax(self.q_logits / self.temperature, dim=0)

    def get_k_weights(self) -> torch.Tensor:
        return F.softmax(self.k_logits / self.temperature, dim=0)

    def get_v_weights(self) -> torch.Tensor:
        return F.softmax(self.v_logits / self.temperature, dim=0)

    def compute_entropy(self) -> Dict[str, float]:
        """Compute entropy of composition weights (for monitoring)."""
        def _entropy(logits: torch.Tensor) -> float:
            probs = F.softmax(logits / self.temperature, dim=0)
            log_probs = F.log_softmax(logits / self.temperature, dim=0)
            return -(probs * log_probs).sum().item()

        return {
            "q_entropy": _entropy(self.q_logits),
            "k_entropy": _entropy(self.k_logits),
            "v_entropy": _entropy(self.v_logits),
        }


# ---------------------------------------------------------------------------
# Compositional Multi-Head Attention
# ---------------------------------------------------------------------------

class CompositionalMHA(nn.Module):
    """
    Multi-head attention with compositional Q/K/V projections.

    The attention mechanism is unchanged (softmax(QK^T/sqrt(d)) @ V via SDPA).
    Only the projection weights are shared/composed via primitive banks.
    The output projection remains a standard nn.Linear.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        attn_primitive_banks: Optional[AttentionPrimitiveBanks] = None,
        composition_weights: Optional[AttentionCompositionWeights] = None,
        top_k: int = 4,
        layer_idx: int = 0,
        pos_encoding: str = "learned",
        use_qk_norm: bool = False,
    ):
        super().__init__()
        if attn_primitive_banks is None:
            raise ValueError("CompositionalMHA requires attn_primitive_banks")
        if composition_weights is None:
            raise ValueError("CompositionalMHA requires composition_weights")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.scale = d_head ** -0.5
        self.top_k = top_k
        self.layer_idx = layer_idx
        self.pos_encoding = pos_encoding
        self.use_qk_norm = use_qk_norm

        self.attn_banks = attn_primitive_banks
        self.composition_weights = composition_weights

        self.q_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.k_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.rope = RotaryEmbedding(d_head, max_seq_len=max_seq_len) if pos_encoding == "rope" else None

        # Output projection is standard (not compositional)
        self.out_proj = nn.Linear(n_heads * d_head, d_model, bias=False)
        nn.init.xavier_uniform_(self.out_proj.weight)

        self.dropout = nn.Dropout(dropout)

        # Causal mask buffer
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool(),
        )

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project input through compositional primitive banks."""
        q_bank = self.attn_banks.get_q_bank(self.layer_idx)
        k_bank = self.attn_banks.get_k_bank(self.layer_idx)
        v_bank = self.attn_banks.get_v_bank(self.layer_idx)

        q_weights = self.composition_weights.get_q_weights()
        k_weights = self.composition_weights.get_k_weights()
        v_weights = self.composition_weights.get_v_weights()

        q = q_bank.forward_topk_fused(x, q_weights, self.top_k)
        k = k_bank.forward_topk_fused(x, k_weights, self.top_k)
        v = v_bank.forward_topk_fused(x, v_weights, self.top_k)

        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = x.shape

        # Compositional Q/K/V projections
        q, k, v = self._project_qkv(x)

        # Reshape for multi-head attention: (B, T, H*D) -> (B, H, T, D)
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # KV cache: apply RoPE at past_len offset before concatenating with past keys/values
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

        # SDPA path (same logic as MultiHeadAttention)
        use_sdpa = hasattr(F, "scaled_dot_product_attention")
        if use_sdpa:
            attn_mask = None
            is_causal = False

            if attention_mask is None and past_len == 0:
                is_causal = True
            else:
                # Build additive causal mask
                q_pos = past_len + torch.arange(q_len, device=x.device)
                k_pos = torch.arange(total_k, device=x.device)
                causal_mask = k_pos[None, :] > q_pos[:, None]  # (q_len, total_k)

                min_val = torch.finfo(q.dtype).min
                attn_mask = causal_mask.to(dtype=q.dtype) * min_val
                attn_mask = attn_mask[None, None, :, :]  # (1, 1, Q, K)

                # Add padding mask if provided
                pad_mask = self._prepare_attention_mask(attention_mask, q_len)
                if pad_mask is not None:
                    if pad_mask.dtype != attn_mask.dtype:
                        pad_mask = pad_mask.to(dtype=attn_mask.dtype)
                    pad_mask = pad_mask.clamp(min=min_val)
                    attn_mask = torch.minimum(attn_mask, pad_mask)

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=is_causal,
            )
        else:
            # Manual attention fallback
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

            # Causal mask
            if past_len == 0 and q_len == total_k and q_len <= self.causal_mask.size(0):
                causal = self.causal_mask[:q_len, :q_len]
            else:
                q_pos = past_len + torch.arange(q_len, device=x.device)
                k_pos = torch.arange(total_k, device=x.device)
                causal = k_pos[None, :] > q_pos[:, None]

            attn_scores = attn_scores.masked_fill(causal, float("-inf"))

            pad_mask = self._prepare_attention_mask(attention_mask, q_len)
            if pad_mask is not None:
                if pad_mask.dtype != attn_scores.dtype:
                    pad_mask = pad_mask.to(dtype=attn_scores.dtype)
                attn_scores = attn_scores + pad_mask

            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_probs = self.dropout(attn_probs)
            out = torch.matmul(attn_probs, v)

        # Reshape and output projection
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.out_proj(out)

        if use_cache:
            return out, present
        return out

    @staticmethod
    def _prepare_attention_mask(
        attention_mask: Optional[torch.Tensor], q_len: int
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        if attention_mask.dim() == 4:
            return attention_mask.expand(-1, -1, q_len, -1)
        if attention_mask.dim() == 3:
            return attention_mask.unsqueeze(1)
        if attention_mask.dim() == 2:
            return attention_mask[:, None, None, :].expand(-1, -1, q_len, -1)
        return attention_mask


# ---------------------------------------------------------------------------
# Gated Linear Recurrence
# ---------------------------------------------------------------------------

def _extract_valid_token_mask(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Convert 2D 0/1 or 4D additive attention mask to (B, T, 1, 1) valid-token mask."""
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        # Additive mask: (B, 1, Q, K) -> allowed entries are == 0 (or > -1)
        # Take the last key-dimension slice matching seq_len.
        m = attention_mask[:, 0, -1, -seq_len:]
        valid = (m >= -0.5).to(device=device, dtype=dtype)
    elif attention_mask.dim() == 2:
        m = attention_mask[:, -seq_len:]
        valid = (m > 0.5).to(device=device, dtype=dtype)
    else:
        return None
    if valid.shape != (batch_size, seq_len):
        return None
    return valid.view(batch_size, seq_len, 1, 1)


# Register zero-graph-break torch.library custom ops wrapping fla's chunk_gla
# Triton kernels (fla decorates chunk_gla with @torch.compiler.disable).
_CHUNK_GLA_CUSTOM_OP_AVAILABLE = False


def _register_chunk_gla_custom_ops() -> bool:
    if not (hasattr(torch, "library") and hasattr(torch.library, "custom_op")):
        return False
    if hasattr(getattr(torch.ops, "pilon", None), "chunk_gla_fwd_op"):
        return True
    try:
        import triton as _triton
        from fla.ops.gla.chunk import chunk_gla_fwd as _chunk_gla_fwd
        from fla.ops.gla.chunk import chunk_gla_bwd as _chunk_gla_bwd
    except Exception:
        return False

    @torch.library.custom_op("pilon::chunk_gla_fwd_op", mutates_args=())
    def chunk_gla_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chunk_size = min(64, max(16, _triton.next_power_of_2(int(q.shape[1]))))
        g_cumsum, A, _, _, o = _chunk_gla_fwd(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.contiguous(),
            g_cumsum=None,
            scale=scale,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=None,
            chunk_size=chunk_size,
            chunk_indices=None,
        )
        return o, A, g_cumsum

    @chunk_gla_fwd_op.register_fake
    def _(q, k, v, g, scale):
        B, T, H, K = q.shape
        if isinstance(T, int):
            chunk_size = min(64, max(16, 1 << max(0, int(T) - 1).bit_length()))
        else:
            chunk_size = 64
        o = torch.empty_like(v)
        A = torch.empty((B, T, H, chunk_size), device=q.device, dtype=torch.float32)
        g_cumsum = torch.empty((B, T, H, K), device=q.device, dtype=torch.float32)
        return o, A, g_cumsum

    @torch.library.custom_op("pilon::chunk_gla_bwd_op", mutates_args=())
    def chunk_gla_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        A: torch.Tensor,
        g_cumsum: torch.Tensor,
        do: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chunk_size = min(64, max(16, _triton.next_power_of_2(int(q.shape[1]))))
        use_g_cumsum = g_cumsum if g.dtype == torch.float32 else None
        use_g = None if g.dtype == torch.float32 else g.contiguous()
        dq, dk, dv, dg, _ = _chunk_gla_bwd(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=use_g,
            g_cumsum=use_g_cumsum,
            scale=scale,
            h=None,
            A=A,
            initial_state=None,
            do=do.contiguous(),
            dht=None,
            cu_seqlens=None,
            chunk_size=chunk_size,
            chunk_indices=None,
        )
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype)

    @chunk_gla_bwd_op.register_fake
    def _(q, k, v, g, A, g_cumsum, do, scale):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(g)

    def _setup_ctx(ctx, inputs, output):
        q, k, v, g, scale = inputs
        _, A, g_cumsum = output
        ctx.save_for_backward(q, k, v, g, A, g_cumsum)
        ctx.scale = scale

    def _bwd(ctx, do, dA, dg_cumsum):
        q, k, v, g, A, g_cumsum = ctx.saved_tensors
        dq, dk, dv, dg = chunk_gla_bwd_op(q, k, v, g, A, g_cumsum, do, ctx.scale)
        return dq, dk, dv, dg, None

    chunk_gla_fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)
    return True


_CHUNK_GLA_CUSTOM_OP_AVAILABLE = _register_chunk_gla_custom_ops()


class GatedLinearRecurrence(nn.Module):
    """
    Gated linear recurrence for token mixing (RWKV-inspired).

    This is a sequential prototype. The recurrence loop is a plain Python
    for-loop over the time dimension, which is NOT compatible with
    torch.compile graph capture. For phases C2/C3, fall back to eager mode
    or replace with a parallel scan / fused CUDA kernel.

    The recurrent state serves as the "cache" for autoregressive generation.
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
        use_bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.hidden_dim = n_heads * d_head
        self.pos_encoding = pos_encoding
        self.use_qk_norm = use_qk_norm
        self.q_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.k_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.rope = RotaryEmbedding(d_head, max_seq_len=max_seq_len) if pos_encoding == "rope" else None

        # Standard projections
        self.q_proj = nn.Linear(d_model, self.hidden_dim, bias=use_bias)
        self.k_proj = nn.Linear(d_model, self.hidden_dim, bias=use_bias)
        self.v_proj = nn.Linear(d_model, self.hidden_dim, bias=use_bias)
        self.out_proj = nn.Linear(self.hidden_dim, d_model, bias=use_bias)

        # Decay gate: d_model -> n_heads (one decay scalar per head)
        # Griffin-style log-space parameterization: log_decay = -softplus(w)
        # This keeps decay in (0, 1) and backward flows through log/exp
        # (additive gradients) instead of multiplicative sigmoid chains.
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        # Initialize bias so softplus(2.0) ≈ 2.13, decay = exp(-2.13) ≈ 0.12
        # (conservative — retains ~12% per step, similar to sigmoid(2.0) ≈ 0.88
        # but in the "amount forgotten" direction rather than "amount retained")
        nn.init.constant_(self.decay_proj.bias, -2.0)  # softplus(-2.0) ≈ 0.13, decay ≈ 0.88

        # Input gate: controls how much of k*v enters the state
        self.gate_proj = nn.Linear(d_model, self.hidden_dim, bias=False)

        # Output gate: controls how much of the recurrent output passes through
        self.output_gate = nn.Linear(d_model, self.hidden_dim, bias=False)

        # RMSNorm on flattened recurrence output to stabilize gradient flow
        # into downstream ternary FFN. Without this, recurrence state
        # accumulation can produce values that cause NaN in STE backward.
        # Use fp32-accum _RMSNorm to avoid nn.RMSNorm bf16/fp32 fused-dispatch warnings.
        self.recurrence_norm = _RMSNorm(self.hidden_dim)

        self.dropout = nn.Dropout(dropout)
        # H4: Optional verification cache for exact O(1) speculative GLA rollback
        self._save_verify_kvg: bool = False
        self._last_verify_kvg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.out_proj,
                     self.gate_proj, self.output_gate]:
            nn.init.xavier_uniform_(proj.weight)
        nn.init.xavier_uniform_(self.decay_proj.weight)

    def _forward_parallel(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        output_final_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parallel linear recurrence via flash-linear-attention's chunk_gla kernel.

        Uses production-quality Triton kernels that handle all numerical edge
        cases (log-space gating, chunked scan, proper backward). When
        output_final_state is False on CUDA, dispatches through the zero-graph-break
        torch.library custom op `pilon::chunk_gla_fwd_op` so torch.compile fuses
        the entire transformer layer without graph breaks.

        The GLA recurrence is: s_t = diag(exp(g_t)) * s_{t-1} + k_t^T * v_t
        with output o_t = q_t * s_t, where g is the log-space forget gate.
        """
        batch_size, seq_len, _, _ = q.shape

        # Griffin-style log-space decay: always negative
        # GLA expects g per key-dimension: (B, T, H, K)
        # Our decay is per-head, so broadcast: (B, T, H, 1) -> (B, T, H, K)
        log_decay = -F.softplus(self.decay_proj(x))  # (B, T, H)
        log_decay = log_decay.unsqueeze(-1).expand(-1, -1, -1, self.d_head)  # (B, T, H, K)

        # Input gate applied to k (GLA folds gating into k)
        gate = torch.sigmoid(
            self.gate_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head)
        )
        k_gated = k * gate  # (B, T, H, K)
        if valid_mask is not None:
            k_gated = k_gated * valid_mask.to(dtype=k_gated.dtype)
            log_decay = log_decay * valid_mask.to(dtype=log_decay.dtype)

        if not output_final_state and q.is_cuda and _CHUNK_GLA_CUSTOM_OP_AVAILABLE:
            out, _, _ = torch.ops.pilon.chunk_gla_fwd_op(
                q, k_gated, v, log_decay, float(self.d_head ** -0.5)
            )
            return out, None

        from fla.ops.gla import chunk_gla
        # chunk_gla handles the full recurrence with proper numerics
        # q, k, v: (B, T, H, K/V), g: (B, T, H, K) — log-space forget gate
        out, final_state = chunk_gla(
            q=q.contiguous(),
            k=k_gated.contiguous(),
            v=v.contiguous(),
            g=log_decay.contiguous(),
            scale=self.d_head ** -0.5,
            output_final_state=output_final_state,
        )
        # out: (B, T, H, V), final_state: (B, H, K, V)

        return out, final_state

    def _forward_step_single(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-PyTorch exact T=1 GLA step (100% CUDA-Graph safe, zero Triton launch overhead)."""
        B = x.size(0)
        decay = torch.exp(-F.softplus(self.decay_proj(x)).float()).view(B, self.n_heads, 1, 1)
        gate = torch.sigmoid(self.gate_proj(x).view(B, 1, self.n_heads, self.d_head))
        k_g = (k * gate).squeeze(1).float()  # (B, H, D)
        v_f = v.squeeze(1).float()           # (B, H, D)
        q_f = q.squeeze(1).float() * (self.d_head ** -0.5)
        new_state = initial_state.float() * decay + k_g.unsqueeze(-1) * v_f.unsqueeze(-2)
        out = torch.einsum("bhd,bhde->bhe", q_f, new_state).to(dtype=x.dtype).unsqueeze(1)
        return out, new_state

    def forward_decode_verify(
        self,
        x: torch.Tensor,
        initial_state: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-PyTorch unrolled verify pass for small fixed T (1 <= T <= 8, CUDA-Graph safe).

        Returns:
            out: (B, T, d_model)
            states_stack: (T, B, H, D, D) fp32 snapshot after each token for O(1) rollback.
        """
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope.apply(q, k, offset=pos_ids, seq_dim=1)

        decay = torch.exp(-F.softplus(self.decay_proj(x)).float())  # (B, T, H)
        gate = torch.sigmoid(self.gate_proj(x).view(B, T, self.n_heads, self.d_head))
        k_g = (k * gate).float()
        v_f = v.float()
        q_f = q.float() * (self.d_head ** -0.5)

        s = initial_state.float()
        outs = []
        states = []
        for t in range(T):
            s = s * decay[:, t, :, None, None] + k_g[:, t, :, :, None] * v_f[:, t, :, None, :]
            outs.append(torch.einsum("bhd,bhde->bhe", q_f[:, t], s))
            states.append(s)

        out = torch.stack(outs, dim=1).to(dtype=x.dtype).reshape(B, T, self.hidden_dim)
        states_stack = torch.stack(states, dim=0)  # (T, B, H, D, D)
        out = self.recurrence_norm(out)
        out = out * torch.sigmoid(self.output_gate(x))
        out = self.dropout(out)
        out = self.out_proj(out)
        return out, states_stack

    def _forward_sequential(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        initial_state: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequential/recurrent fallback for incremental generation."""
        batch_size, seq_len, _, _ = q.shape
        if seq_len == 1 and valid_mask is None and not self._save_verify_kvg:
            return self._forward_step_single(x, q, k, v, initial_state)

        from fla.ops.gla import fused_recurrent_gla

        log_decay = -F.softplus(self.decay_proj(x))
        log_decay = log_decay.unsqueeze(-1).expand(-1, -1, -1, self.d_head)

        gate = torch.sigmoid(
            self.gate_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head)
        )
        k_gated = k * gate
        if valid_mask is not None:
            k_gated = k_gated * valid_mask.to(dtype=k_gated.dtype)
            log_decay = log_decay * valid_mask.to(dtype=log_decay.dtype)

        if self._save_verify_kvg:
            self._last_verify_kvg = (
                q.detach().contiguous(),
                k_gated.detach().contiguous(),
                v.detach().contiguous(),
                log_decay.detach().contiguous(),
            )

        out, final_state = fused_recurrent_gla(
            q=q.contiguous(),
            k=k_gated.contiguous(),
            v=v.contiguous(),
            gk=log_decay.contiguous(),
            scale=self.d_head ** -0.5,
            initial_state=initial_state,
            output_final_state=True,
        )
        return out, final_state

    @torch.no_grad()
    def advance_state_subset(self, prev_state: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """Exact GLA state rollback after accepting `n_tokens` from last verify pass."""
        if n_tokens <= 0 or self._last_verify_kvg is None:
            return prev_state
        q, k_gated, v, log_decay = self._last_verify_kvg
        if n_tokens >= q.size(1):
            from fla.ops.gla import fused_recurrent_gla
            _, state = fused_recurrent_gla(
                q=q, k=k_gated, v=v, gk=log_decay,
                scale=self.d_head ** -0.5, initial_state=prev_state, output_final_state=True,
            )
            return state
        from fla.ops.gla import fused_recurrent_gla
        _, state = fused_recurrent_gla(
            q=q[:, :n_tokens].contiguous(),
            k=k_gated[:, :n_tokens].contiguous(),
            v=v[:, :n_tokens].contiguous(),
            gk=log_decay[:, :n_tokens].contiguous(),
            scale=self.d_head ** -0.5,
            initial_state=prev_state,
            output_final_state=True,
        )
        return state

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_len: Union[int, torch.Tensor] = 0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V and reshape to (B, T, H, D)
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope.apply(q, k, offset=past_len, seq_dim=1)
        valid_mask = _extract_valid_token_mask(attention_mask, batch_size, seq_len, x.device, x.dtype)

        if past_kv is not None:
            # Incremental generation: use sequential path (typically T=1)
            out, state = self._forward_sequential(x, q, k, v, past_kv, valid_mask=valid_mask)
        else:
            # Training / prefill: use parallel path (torch.compile friendly)
            out, state = self._forward_parallel(
                x, q, k, v, valid_mask=valid_mask, output_final_state=use_cache
            )

        # Flatten heads: (B, T, H*D)
        out = out.reshape(batch_size, seq_len, self.hidden_dim)

        # Normalize recurrence output to stabilize ternary FFN interaction
        out = self.recurrence_norm(out)

        # Output gate
        out_gate = torch.sigmoid(self.output_gate(x))
        out = out * out_gate

        out = self.dropout(out)
        out = self.out_proj(out)

        if use_cache:
            return out, state
        return out


# ---------------------------------------------------------------------------
# Compositional Gated Linear Recurrence
# ---------------------------------------------------------------------------

class CompositionalGatedRecurrence(nn.Module):
    """
    Gated linear recurrence with compositional Q/K/V/gate projections.

    Same recurrence as GatedLinearRecurrence, but the Q, K, V, and gate
    projections use PrimitiveBank.forward_topk_fused() instead of nn.Linear.
    Decay and output projections remain standard nn.Linear (they are small).
    Uses the same parallel linear recurrence as GatedLinearRecurrence.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        attn_primitive_banks: Optional[AttentionPrimitiveBanks] = None,
        composition_weights: Optional["CompositionalRecurrenceWeights"] = None,
        top_k: int = 4,
        layer_idx: int = 0,
        pos_encoding: str = "learned",
        use_qk_norm: bool = False,
    ):
        super().__init__()
        if attn_primitive_banks is None:
            raise ValueError("CompositionalGatedRecurrence requires attn_primitive_banks")
        if composition_weights is None:
            raise ValueError("CompositionalGatedRecurrence requires composition_weights")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.hidden_dim = n_heads * d_head
        self.top_k = top_k
        self.layer_idx = layer_idx
        self.pos_encoding = pos_encoding
        self.use_qk_norm = use_qk_norm
        self.q_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.k_norm = _RMSNorm(d_head) if use_qk_norm else None
        self.rope = RotaryEmbedding(d_head, max_seq_len=max_seq_len) if pos_encoding == "rope" else None

        self.attn_banks = attn_primitive_banks
        self.composition_weights = composition_weights

        # Decay projection: Griffin-style log-space parameterization
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.xavier_uniform_(self.decay_proj.weight)
        nn.init.constant_(self.decay_proj.bias, -2.0)  # softplus(-2) ≈ 0.13, decay ≈ 0.88

        # Output gate and output projection stay standard
        self.output_gate = nn.Linear(d_model, self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, d_model, bias=False)
        nn.init.xavier_uniform_(self.output_gate.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

        # Use fp32-accum _RMSNorm to avoid nn.RMSNorm bf16/fp32 fused-dispatch warnings.
        self.recurrence_norm = _RMSNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_len: Union[int, torch.Tensor] = 0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x.shape

        # Compositional projections via primitive banks
        q_bank = self.attn_banks.get_q_bank(self.layer_idx)
        k_bank = self.attn_banks.get_k_bank(self.layer_idx)
        v_bank = self.attn_banks.get_v_bank(self.layer_idx)

        q_weights = self.composition_weights.get_q_weights()
        k_weights = self.composition_weights.get_k_weights()
        v_weights = self.composition_weights.get_v_weights()

        # Project full sequences through banks: (B, T, H*D)
        q = q_bank.forward_topk_fused(x, q_weights, self.top_k)
        k = k_bank.forward_topk_fused(x, k_weights, self.top_k)
        v = v_bank.forward_topk_fused(x, v_weights, self.top_k)

        # Gate projection through the V bank with separate composition weights
        gate_weights = self.composition_weights.get_gate_weights()
        gate = v_bank.forward_topk_fused(x, gate_weights, self.top_k)

        # Reshape to (B, T, H, D)
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head)
        gate = gate.view(batch_size, seq_len, self.n_heads, self.d_head)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope.apply(q, k, offset=past_len, seq_dim=1)

        # Griffin-style log-space decay, broadcast to per-key-dim for GLA
        log_decay = -F.softplus(self.decay_proj(x))  # (B, T, H)
        log_decay = log_decay.unsqueeze(-1).expand(-1, -1, -1, self.d_head)  # (B, T, H, K)

        # Apply input gate to k (GLA folds gating into k)
        k_gated = k * torch.sigmoid(gate)
        valid_mask = _extract_valid_token_mask(attention_mask, batch_size, seq_len, x.device, x.dtype)
        if valid_mask is not None:
            k_gated = k_gated * valid_mask.to(dtype=k_gated.dtype)
            log_decay = log_decay * valid_mask.to(dtype=log_decay.dtype)

        if past_kv is not None:
            # Incremental generation
            from fla.ops.gla import fused_recurrent_gla
            out, state = fused_recurrent_gla(
                q=q.contiguous(),
                k=k_gated.contiguous(),
                v=v.contiguous(),
                gk=log_decay.contiguous(),
                scale=self.d_head ** -0.5,
                initial_state=past_kv,
                output_final_state=True,
            )
        elif not use_cache and q.is_cuda and _CHUNK_GLA_CUSTOM_OP_AVAILABLE:
            out, _, _ = torch.ops.pilon.chunk_gla_fwd_op(
                q, k_gated, v, log_decay, float(self.d_head ** -0.5)
            )
            state = None
        else:
            # Training / prefill: GLA Triton kernel
            from fla.ops.gla import chunk_gla
            out, state = chunk_gla(
                q=q.contiguous(),
                k=k_gated.contiguous(),
                v=v.contiguous(),
                g=log_decay.contiguous(),
                scale=self.d_head ** -0.5,
                output_final_state=use_cache,
            )

        out = out.reshape(batch_size, seq_len, self.hidden_dim)
        out = self.recurrence_norm(out)

        out_gate = torch.sigmoid(self.output_gate(x))
        out = out * out_gate
        out = self.dropout(out)
        out = self.out_proj(out)

        if use_cache:
            return out, state
        return out


class CompositionalRecurrenceWeights(nn.Module):
    """
    Per-layer composition weights for CompositionalGatedRecurrence.

    Four sets of logits: Q, K, V, and gate.
    """

    def __init__(
        self,
        n_primitives: int,
        top_k: int,
        layer_idx: int,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.n_primitives = n_primitives
        self.top_k = top_k
        self.layer_idx = layer_idx
        self.temperature = temperature

        self.q_logits = nn.Parameter(torch.zeros(n_primitives))
        self.k_logits = nn.Parameter(torch.zeros(n_primitives))
        self.v_logits = nn.Parameter(torch.zeros(n_primitives))
        self.gate_logits = nn.Parameter(torch.zeros(n_primitives))

        for logits in [self.q_logits, self.k_logits, self.v_logits, self.gate_logits]:
            nn.init.normal_(logits, mean=0, std=0.01)

    def get_q_weights(self) -> torch.Tensor:
        return F.softmax(self.q_logits / self.temperature, dim=0)

    def get_k_weights(self) -> torch.Tensor:
        return F.softmax(self.k_logits / self.temperature, dim=0)

    def get_v_weights(self) -> torch.Tensor:
        return F.softmax(self.v_logits / self.temperature, dim=0)

    def get_gate_weights(self) -> torch.Tensor:
        return F.softmax(self.gate_logits / self.temperature, dim=0)

    def compute_entropy(self) -> Dict[str, float]:
        def _entropy(logits: torch.Tensor) -> float:
            probs = F.softmax(logits / self.temperature, dim=0)
            log_probs = F.log_softmax(logits / self.temperature, dim=0)
            return -(probs * log_probs).sum().item()

        return {
            "q_entropy": _entropy(self.q_logits),
            "k_entropy": _entropy(self.k_logits),
            "v_entropy": _entropy(self.v_logits),
            "gate_entropy": _entropy(self.gate_logits),
        }


# ---------------------------------------------------------------------------
# Hybrid Attention
# ---------------------------------------------------------------------------

class HybridAttention(nn.Module):
    """
    Layer-dependent attention dispatch.

    Selects the attention type at __init__ time based on layer_idx and band
    configuration. No control flow in forward -- the inner module is fixed.

    Default policy:
    - Early/middle bands: GatedLinearRecurrence (cheap, linear complexity)
    - Late band: MultiHeadAttention (full quadratic attention for final layers)

    Override via hybrid_config["band_attention_types"] mapping.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        layer_idx: int = 0,
        n_layers: int = 8,
        bands: Optional[List[Dict]] = None,
        hybrid_config: Optional[Dict] = None,
        pos_encoding: str = "learned",
        use_qk_norm: bool = False,
        use_bias: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        # Determine which band this layer belongs to
        band_name = self._resolve_band(layer_idx, n_layers, bands)

        # Determine attention type for this layer
        config = hybrid_config or {}
        mha_layers = config.get("mha_layers")
        band_types = config.get("band_attention_types", {})
        default_policy = config.get("default_policy", "recurrence_early_mha_late")

        if mha_layers is not None:
            # H12: Explicit layer-index selection (works with both 3-band and --global-bank)
            attn_type = "mha" if layer_idx in mha_layers else "recurrence"
        elif band_name in band_types:
            attn_type = band_types[band_name]
        elif default_policy == "recurrence_early_mha_late":
            # Last band gets MHA, everything else gets recurrence
            attn_type = "mha" if band_name == "late" else "recurrence"
        else:
            attn_type = "mha"

        # Instantiate the inner module
        if attn_type == "recurrence":
            self.inner = GatedLinearRecurrence(
                d_model=d_model,
                n_heads=n_heads,
                d_head=d_head,
                dropout=dropout,
                max_seq_len=max_seq_len,
                pos_encoding=pos_encoding,
                use_qk_norm=use_qk_norm,
                use_bias=use_bias,
            )
        else:
            from pilon_r.core.model import MultiHeadAttention
            self.inner = MultiHeadAttention(
                d_model=d_model,
                n_heads=n_heads,
                d_head=d_head,
                dropout=dropout,
                max_seq_len=max_seq_len,
                pos_encoding=pos_encoding,
                use_qk_norm=use_qk_norm,
                use_bias=use_bias,
            )

    @staticmethod
    def _resolve_band(
        layer_idx: int,
        n_layers: int,
        bands: Optional[List[Dict]],
    ) -> str:
        """Determine the band name for a layer."""
        if bands is not None:
            for band in bands:
                if layer_idx in band["layers"]:
                    return band["name"]
        # Fallback: simple thirds heuristic
        third = n_layers / 3.0
        if layer_idx < third:
            return "early"
        elif layer_idx < 2 * third:
            return "middle"
        else:
            return "late"

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv=None,
        use_cache: bool = False,
        past_len: Union[int, torch.Tensor] = 0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, object]]:
        if isinstance(self.inner, GatedLinearRecurrence):
            return self.inner(x, attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache, past_len=past_len)
        return self.inner(x, attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_attention(
    attention_type: str,
    d_model: int,
    n_heads: int,
    d_head: int,
    dropout: float = 0.0,
    max_seq_len: int = 512,
    # Compositional attention params (None for standard)
    attn_primitive_banks: Optional[AttentionPrimitiveBanks] = None,
    n_attn_primitives: int = 16,
    attn_top_k: int = 4,
    attn_temperature: float = 1.0,
    layer_idx: int = 0,
    n_layers: int = 8,
    # Hybrid params
    hybrid_config: Optional[Dict] = None,
    # Band config (for hybrid and compositional)
    bands: Optional[List[Dict]] = None,
    pos_encoding: str = "learned",
    use_qk_norm: bool = False,
    use_bias: bool = False,
) -> nn.Module:
    """
    Factory function for attention modules.

    Args:
        attention_type: One of:
            - "standard_mha": Standard MultiHeadAttention from model.py
            - "compositional_mha": CompositionalMHA with primitive banks
            - "gated_recurrence": GatedLinearRecurrence
            - "compositional_recurrence": CompositionalGatedRecurrence
            - "hybrid": HybridAttention (layer-dependent dispatch)
        d_model: Model dimension.
        n_heads: Number of attention heads.
        d_head: Dimension per head.
        dropout: Dropout probability.
        max_seq_len: Maximum sequence length (for causal mask buffer).
        attn_primitive_banks: Shared AttentionPrimitiveBanks (required for compositional types).
        n_attn_primitives: Number of attention primitives (for creating composition weights).
        attn_top_k: Top-k primitives to select.
        attn_temperature: Temperature for composition weight softmax.
        layer_idx: Index of this layer.
        n_layers: Total number of layers.
        hybrid_config: Configuration dict for HybridAttention.
        bands: Band configuration list.

    Returns:
        An nn.Module with the standard attention forward signature.
    """
    if attention_type == "standard_mha":
        from pilon_r.core.model import MultiHeadAttention
        return MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
            use_bias=use_bias,
        )

    elif attention_type == "compositional_mha":
        if attn_primitive_banks is None:
            raise ValueError(
                "compositional_mha requires attn_primitive_banks. "
                "Create an AttentionPrimitiveBanks instance and pass it to all layers."
            )
        comp_weights = AttentionCompositionWeights(
            n_primitives=n_attn_primitives,
            top_k=attn_top_k,
            layer_idx=layer_idx,
            temperature=attn_temperature,
        )
        return CompositionalMHA(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            attn_primitive_banks=attn_primitive_banks,
            composition_weights=comp_weights,
            top_k=attn_top_k,
            layer_idx=layer_idx,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
        )

    elif attention_type == "gated_recurrence":
        return GatedLinearRecurrence(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
            use_bias=use_bias,
        )

    elif attention_type == "compositional_recurrence":
        if attn_primitive_banks is None:
            raise ValueError(
                "compositional_recurrence requires attn_primitive_banks."
            )
        comp_weights = CompositionalRecurrenceWeights(
            n_primitives=n_attn_primitives,
            top_k=attn_top_k,
            layer_idx=layer_idx,
            temperature=attn_temperature,
        )
        return CompositionalGatedRecurrence(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            attn_primitive_banks=attn_primitive_banks,
            composition_weights=comp_weights,
            top_k=attn_top_k,
            layer_idx=layer_idx,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
        )

    elif attention_type == "hybrid":
        return HybridAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            dropout=dropout,
            max_seq_len=max_seq_len,
            layer_idx=layer_idx,
            n_layers=n_layers,
            bands=bands,
            hybrid_config=hybrid_config,
            pos_encoding=pos_encoding,
            use_qk_norm=use_qk_norm,
            use_bias=use_bias,
        )

    else:
        raise ValueError(
            f"Unknown attention_type '{attention_type}'. "
            f"Expected one of: standard_mha, compositional_mha, gated_recurrence, "
            f"compositional_recurrence, hybrid."
        )
