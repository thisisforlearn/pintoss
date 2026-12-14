"""Optional torch training of PQ codebooks/scales on output-MSE loss.

Per-tensor (not full-transformer) refinement: codes fixed, codebook +
log_rowscale trainable, loss ||X·Ŵᵀ − Y||² over a calibration subsample X
with targets Y = X·Wᵀ (computed on the fly if not supplied). Best-snapshot
rollback guarantees the result is never worse than the numpy initialization
on the training objective; non-finite loss rolls back too.

Torch is imported lazily — this module is importable without torch; calling
train_pq_tensor without torch raises a clear ImportError.

Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import numpy as np


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "pq_train requires torch (preinstalled on Kaggle): pip install torch"
        ) from exc
    return torch, nn


def train_pq_tensor(
    matrix: np.ndarray,
    codes: np.ndarray,
    codebook: np.ndarray,
    rowscale: np.ndarray,
    activations: np.ndarray,
    *,
    steps: int = 100,
    lr: float = 1e-3,
    device: str | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Train codebook+rowscale for one matrix. Returns (codes, codebook_f32,
    rowscale_f32, info) with codes unchanged (uint8) and info metrics."""
    torch, nn = _require_torch()
    torch.manual_seed(seed)
    w = np.asarray(matrix, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got {w.shape}")
    out_f, in_f = w.shape
    cb = np.asarray(codebook, dtype=np.float32)
    sub_dim = cb.shape[1]
    if in_f % sub_dim != 0:
        raise ValueError("in_features not divisible by sub_dim")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(np.asarray(activations, dtype=np.float32), device=dev)
    if x.ndim != 2 or x.shape[1] != in_f:
        raise ValueError(f"activations must be [tokens,{in_f}], got {tuple(x.shape)}")
    w_dev = torch.as_tensor(w, device=dev)
    y = x @ w_dev.T  # [tokens, out] teacher targets (chunked by caller if huge)
    codes_t = torch.as_tensor(np.asarray(codes), device=dev, dtype=torch.long)
    codebook_param = nn.Parameter(torch.as_tensor(cb, device=dev).clone())
    log_scale = nn.Parameter(
        torch.log(
            torch.as_tensor(np.asarray(rowscale, dtype=np.float32), device=dev).clone()
        ).reshape(-1, 1)
    )
    opt = torch.optim.AdamW([codebook_param, log_scale], lr=lr, weight_decay=0.0)

    def dequant():
        return codebook_param[codes_t].reshape(out_f, in_f) * log_scale.exp()

    def loss_now():
        return torch.mean((x @ dequant().T - y) ** 2)

    with torch.no_grad():
        best_loss = float(loss_now())
        best_cb = codebook_param.detach().clone()
        best_ls = log_scale.detach().clone()
    if not np.isfinite(best_loss):
        raise ValueError("initial PQ loss is non-finite; refusing to train")
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_now()
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([codebook_param, log_scale], 1.0)
        opt.step()
        with torch.no_grad():
            cur = float(loss_now())
            if np.isfinite(cur) and cur < best_loss:
                best_loss = cur
                best_cb = codebook_param.detach().clone()
                best_ls = log_scale.detach().clone()
    info = {"final_loss": float(best_loss), "device": dev, "steps": steps}
    return (
        np.asarray(codes, dtype=np.uint8),
        best_cb.detach().cpu().numpy().astype(np.float32),
        best_ls.detach().exp().cpu().numpy().reshape(-1).astype(np.float32),
        info,
    )
