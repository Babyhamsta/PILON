"""
PILON-Native Muon Optimizer

Applies Newton-Schulz orthogonalized momentum (Muon) to 2D hidden matrix
weights and active 3D primitive bank factor slices (A: (P, d_in, r),
B: (P, r, d_out)), while delegating embeddings, lm_head, norms, biases,
latent affine transforms, composition logits, and routers to PyTorch's
fused CUDA AdamW.
"""

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.adamw import adamw as _torch_adamw


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Approximate the orthogonal polar factor of G using 5 Newton-Schulz iterations
    in bfloat16 (matches the modded-nanogpt Muon schedule).

    Supports both 2D tensors (M, N) and batched 3D tensors (P, M, N).
    """
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(dtype=work_dtype)

    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    # Normalize spectral norm upper bound <= 1
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = X / norm

    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(dtype=orig_dtype)


def _fused_adamw_update(
    params: List[nn.Parameter],
    group: Dict[str, Any],
    optimizer_state: Dict[Any, Dict[str, Any]],
) -> None:
    """Execute PyTorch's single-kernel fused AdamW on CUDA (foreach on CPU)."""
    if not params:
        return

    lr = float(group["lr"])
    beta1, beta2 = group.get("betas", (0.9, 0.95))
    eps = float(group.get("eps", 1e-8))
    weight_decay = float(group.get("weight_decay", 0.0))

    buckets: Dict[Tuple[torch.device, torch.dtype], List[nn.Parameter]] = defaultdict(list)
    for p in params:
        if p.grad is not None:
            grad = p.grad
            if grad.is_sparse:
                grad = grad.coalesce().to_dense()
                p.grad = grad
            buckets[(p.device, p.dtype)].append(p)

    for (device, _dtype), plist in buckets.items():
        exp_avgs = []
        exp_avg_sqs = []
        state_steps = []
        grads = []
        for p in plist:
            st = optimizer_state[p]
            if len(st) == 0:
                st["step"] = torch.zeros((), device=device, dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            else:
                step_val = st.get("step", 0)
                if not torch.is_tensor(step_val):
                    st["step"] = torch.tensor(float(step_val), device=device, dtype=torch.float32)
                elif step_val.device != device or step_val.dtype != torch.float32:
                    st["step"] = step_val.to(device=device, dtype=torch.float32)
            grads.append(p.grad)
            exp_avgs.append(st["exp_avg"])
            exp_avg_sqs.append(st["exp_avg_sq"])
            state_steps.append(st["step"])

        use_fused = device.type == "cuda"
        _torch_adamw(
            plist,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            state_steps,
            amsgrad=False,
            beta1=beta1,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            maximize=False,
            foreach=None if use_fused else True,
            capturable=False,
            differentiable=False,
            fused=use_fused,
            grad_scale=None,
            found_inf=None,
            has_complex=False,
        )


class PILONMuonOptimizer(Optimizer):
    """
    Hybrid Muon + fused AdamW optimizer tailored to PILON-R:
      - optimizer_type == "muon_2d": Newton-Schulz Muon for 2D hidden matrices.
      - optimizer_type == "muon_row_sparse": branchless GPU-only batched 3D Muon
        for shared primitive bank tensors (A, B), preserving inactive rows untouched.
      - optimizer_type == "adamw": fused CUDA AdamW for embeddings, lm_head, 1D params,
        composition logits, and routers.
    """

    def __init__(
        self,
        params: Iterable[Dict[str, Any]],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            nesterov=nesterov,
            optimizer_type="adamw",
            grad_eps=0.0,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def _muon_2d_update(self, param: nn.Parameter, group: Dict[str, Any]) -> None:
        grad = param.grad
        if grad is None:
            return
        st = self.state[param]
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros_like(param)
        buf = st["momentum_buffer"]

        momentum = float(group.get("momentum", 0.95))
        nesterov = bool(group.get("nesterov", True))
        ns_steps = int(group.get("ns_steps", 5))
        lr = float(group["lr"])
        wd = float(group.get("weight_decay", 0.0))

        buf.lerp_(grad.to(dtype=buf.dtype), 1.0 - momentum)
        update = grad.to(dtype=buf.dtype).lerp(buf, momentum) if nesterov else buf
        update = zeropower_via_newtonschulz5(update, steps=ns_steps)
        aspect = max(1.0, param.size(-2) / float(max(1, param.size(-1)))) ** 0.5
        if wd != 0.0:
            param.data.mul_(1.0 - lr * wd)
        param.data.add_(update.to(dtype=param.dtype), alpha=-lr * aspect)

    @torch.no_grad()
    def _muon_row_sparse_update(self, param: nn.Parameter, group: Dict[str, Any]) -> None:
        grad = param.grad
        if grad is None:
            return
        st = self.state[param]
        n_rows = param.size(0)
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros_like(param)
        if "step_row" not in st:
            st["step_row"] = torch.zeros(n_rows, device=param.device, dtype=torch.long)

        buf = st["momentum_buffer"]
        step_row = st["step_row"]
        grad_eps = float(group.get("grad_eps", 0.0))

        # Branchless GPU-only active primitive mask (zero host-device syncs).
        row_active = grad.detach().abs().reshape(n_rows, -1).amax(dim=1) > grad_eps
        mask = row_active.view(n_rows, *([1] * (param.ndim - 1)))

        momentum = float(group.get("momentum", 0.95))
        nesterov = bool(group.get("nesterov", True))
        ns_steps = int(group.get("ns_steps", 5))
        lr = float(group["lr"])
        wd = float(group.get("weight_decay", 0.0))

        grad_f = grad.to(dtype=buf.dtype)
        buf_new = torch.lerp(buf, grad_f, 1.0 - momentum)
        buf.copy_(torch.where(mask, buf_new, buf))
        step_row.add_(row_active.to(dtype=step_row.dtype))

        update_in = torch.lerp(grad_f, buf_new, momentum) if nesterov else buf_new
        # Batched 3D Newton-Schulz orthogonalization across each primitive factor matrix.
        update = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
        aspect = max(1.0, param.size(-2) / float(max(1, param.size(-1)))) ** 0.5
        param_decayed = param.data * (1.0 - lr * wd) if wd != 0.0 else param.data
        param_new = param_decayed - (lr * aspect) * update.to(dtype=param.dtype)
        param.data.copy_(torch.where(mask, param_new, param.data))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if float(group["lr"]) == 0.0:
                continue
            opt_type = group.get("optimizer_type", "adamw")
            if opt_type == "muon_row_sparse":
                adamw_fallback = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim == 3:
                        self._muon_row_sparse_update(p, group)
                    elif p.ndim == 2:
                        self._muon_2d_update(p, group)
                    else:
                        adamw_fallback.append(p)
                if adamw_fallback:
                    _fused_adamw_update(adamw_fallback, group, self.state)
            elif opt_type == "muon_2d":
                adamw_fallback = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim == 2:
                        self._muon_2d_update(p, group)
                    else:
                        adamw_fallback.append(p)
                if adamw_fallback:
                    _fused_adamw_update(adamw_fallback, group, self.state)
            else:
                _fused_adamw_update(group["params"], group, self.state)

        return loss

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for st in self.state.values():
            if "step_row" in st and torch.is_tensor(st["step_row"]):
                st["step_row"] = st["step_row"].to(dtype=torch.long)
            if "step" in st and torch.is_tensor(st["step"]):
                st["step"] = st["step"].to(dtype=torch.float32)


def build_pilon_muon_optimizer(
    model: nn.Module,
    base_lr: float,
    muon_lr: float = 0.02,
    muon_momentum: float = 0.95,
    primitive_weight_decay: float = 0.0,
) -> PILONMuonOptimizer:
    """
    Build a PILON-native Muon + fused AdamW optimizer with phase-compatible
    param group names (`primitives`, `composition`, `base`).
    """
    prim_3d: List[nn.Parameter] = []
    prim_2d: List[nn.Parameter] = []
    prim_1d: List[nn.Parameter] = []
    comp_params: List[nn.Parameter] = []
    hidden_2d: List[nn.Parameter] = []
    base_adamw: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if "primitive_banks" in name:
            if param.ndim == 3:
                prim_3d.append(param)
            elif param.ndim == 2:
                prim_2d.append(param)
            else:
                prim_1d.append(param)
        elif "composition_weights" in name or "expert_compositions" in name:
            comp_params.append(param)
        elif (
            param.ndim == 2
            and "token_embedding" not in name
            and "position_embedding" not in name
            and "lm_head" not in name
            and "router" not in name
            and "exit_gate" not in name
        ):
            hidden_2d.append(param)
        else:
            base_adamw.append(param)

    param_groups: List[Dict[str, Any]] = []
    if prim_3d:
        param_groups.append({
            "params": prim_3d,
            "lr": muon_lr,
            "lr_scale": muon_lr / max(1e-12, base_lr),
            "weight_decay": primitive_weight_decay,
            "momentum": muon_momentum,
            "name": "primitives",
            "optimizer_type": "muon_row_sparse",
            "grad_eps": 0.0,
        })
    if prim_2d:
        param_groups.append({
            "params": prim_2d,
            "lr": muon_lr,
            "lr_scale": muon_lr / max(1e-12, base_lr),
            "weight_decay": primitive_weight_decay,
            "momentum": muon_momentum,
            "name": "primitives",
            "optimizer_type": "muon_2d",
        })
    if prim_1d:
        param_groups.append({
            "params": prim_1d,
            "lr": base_lr,
            "lr_scale": 1.0,
            "weight_decay": 0.0,
            "name": "primitives",
            "optimizer_type": "adamw",
        })
    if comp_params:
        param_groups.append({
            "params": comp_params,
            "lr": base_lr,
            "lr_scale": 1.0,
            "weight_decay": 0.0,
            "name": "composition",
            "optimizer_type": "adamw",
        })
    if hidden_2d:
        param_groups.append({
            "params": hidden_2d,
            "lr": muon_lr,
            "lr_scale": muon_lr / max(1e-12, base_lr),
            "weight_decay": 0.01,
            "momentum": muon_momentum,
            "name": "base",
            "optimizer_type": "muon_2d",
        })
    if base_adamw:
        param_groups.append({
            "params": base_adamw,
            "lr": base_lr,
            "lr_scale": 1.0,
            "weight_decay": 0.1,
            "name": "base",
            "optimizer_type": "adamw",
        })

    return PILONMuonOptimizer(param_groups, betas=(0.9, 0.95))
