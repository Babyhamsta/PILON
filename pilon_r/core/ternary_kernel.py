"""
Packed 2-Bit Ternary GEMV Triton Kernel (H14 v2 Opt C).

Stores ternary weights {-1, 0, +1} at 4 weights per uint8 byte (8x smaller
than bf16!) with a single fp32 absmean scale per matrix. Encodes:
    -1 -> 0b00 (0),  0 -> 0b01 (1),  +1 -> 0b10 (2)
so decoding is simply `code - 1`.

Used during B=1 autoregressive decode (CUDA-Graph safe).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def has_ternary_triton() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


@torch.no_grad()
def pack_ternary_2bit(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack a 2D weight matrix `(out_features, in_features)` to 2-bit ternary uint8.

    Returns `(w_packed, scale, k_orig)` where `w_packed` has shape
    `(out_features, ceil(in_features / 4))` dtype `torch.uint8`.
    """
    assert w.ndim == 2, f"Expected 2D weight, got {w.shape}"
    out_f, k_orig = w.shape
    w_f = w.detach().float()
    absmean = w_f.abs().mean().clamp(min=1e-8)
    w_int = (w_f / absmean).round().clamp(-1, 1)
    # Exact least-squares scale (recovers original scale verbatim for already-ternarized weights)
    denom = w_int.square().sum().clamp(min=1e-8)
    scale = (w_f * w_int).sum() / denom
    w_q = w_int.to(torch.int32) + 1  # {0, 1, 2}

    pad_k = (4 - (k_orig % 4)) % 4
    if pad_k > 0:
        # Pad with code=1 (value 0)
        w_q = torch.nn.functional.pad(w_q, (0, pad_k), value=1)

    w_q4 = w_q.view(out_f, -1, 4)
    packed = (
        w_q4[..., 0]
        | (w_q4[..., 1] << 2)
        | (w_q4[..., 2] << 4)
        | (w_q4[..., 3] << 6)
    ).to(torch.uint8).contiguous()
    return packed, scale.to(dtype=torch.float32, device=w.device), int(k_orig)


if _HAS_TRITON:
    @triton.jit
    def _ternary_gemv_kernel(
        x_ptr,          # (K,)
        w_ptr,          # (N, K_packed) uint8
        bias_ptr,       # (N,) or unused
        out_ptr,        # (N,)
        scale_ptr,      # (1,) fp32 scalar
        N,
        K_packed,
        HAS_BIAS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k0 in range(0, K_packed, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K_packed

            packed = tl.load(
                w_ptr + offs_n[:, None] * K_packed + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0x55,  # 0b01_01_01_01 -> all zeros (code 1 - 1 = 0)
            ).to(tl.int32)

            base_x = offs_k * 4
            x0 = tl.load(x_ptr + base_x + 0, mask=mask_k, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base_x + 1, mask=mask_k, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base_x + 2, mask=mask_k, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + base_x + 3, mask=mask_k, other=0.0).to(tl.float32)

            w0 = (packed & 3) - 1
            w1 = ((packed >> 2) & 3) - 1
            w2 = ((packed >> 4) & 3) - 1
            w3 = ((packed >> 6) & 3) - 1

            dot = (
                w0.to(tl.float32) * x0[None, :]
                + w1.to(tl.float32) * x1[None, :]
                + w2.to(tl.float32) * x2[None, :]
                + w3.to(tl.float32) * x3[None, :]
            )
            acc += tl.sum(dot, axis=1)

        s = tl.load(scale_ptr)
        acc = acc * s
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += b
        tl.store(out_ptr + offs_n, acc, mask=mask_n)


def ternary_gemv_2bit(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scale: torch.Tensor,
    k_orig: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run packed 2-bit ternary GEMV for `x` of shape `(..., k_orig)` with batch*seq == 1."""
    assert _HAS_TRITON, "Triton is required for ternary_gemv_2bit"
    orig_shape = x.shape
    x_1d = x.reshape(-1)
    N, K_packed = w_packed.shape
    K_pad = K_packed * 4
    if x_1d.numel() != K_pad:
        x_1d = torch.nn.functional.pad(x_1d, (0, K_pad - x_1d.numel()), value=0.0)
    x_1d = x_1d.contiguous()

    out = torch.empty((N,), device=x.device, dtype=x.dtype)
    has_bias = bias is not None
    b_ptr = bias if has_bias else out  # dummy pointer when HAS_BIAS=False
    BLOCK_K = 64
    BLOCK_N = 8
    grid = (triton.cdiv(N, BLOCK_N),)
    _ternary_gemv_kernel[grid](
        x_1d,
        w_packed,
        b_ptr,
        out,
        scale,
        N,
        K_packed,
        HAS_BIAS=has_bias,
        BLOCK_K=BLOCK_K,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out.view(*orig_shape[:-1], N)
