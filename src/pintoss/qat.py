"""QAT-style recovery for pintoss PQ: activation-aware refinement.

What this is (honest scope): blockwise/PTQ recovery in the AQLM/GPTQ family —
codebooks are trained under an activation-weighted metric (diagonal Hessian
approximation) and row scales are re-solved in closed form against calibration
activations. Codes, shapes, and the .pint format are unchanged, so the Rust
runtime needs no modification. What this is NOT: end-to-end QAT through the
full MoE transformer (infeasible on Kaggle 2xT4 for 20B — see docs).

Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import numpy as np

from pintoss.subbit import (
    QuantizedTensor,
    dequantize_matrix,
    quantize_tensor,
    validate_importance,
)


def importance_from_activations(activations: np.ndarray) -> np.ndarray:
    """Per-input-channel importance = mean(x^2) over calibration tokens.

    activations: [tokens, in] (any float dtype). Chunked to bound memory.
    Returns weights normalized to mean 1 (validated downstream).
    """
    a = np.asarray(activations)
    if a.ndim != 2:
        raise ValueError(f"activations must be 2-D [tokens, in], got shape {a.shape}")
    if a.shape[0] == 0:
        raise ValueError("activations has zero tokens")
    acc = np.zeros(a.shape[1], dtype=np.float64)
    for start in range(0, a.shape[0], 4096):
        chunk = a[start : start + 4096].astype(np.float64)
        acc += (chunk**2).sum(axis=0)
    acc /= a.shape[0]
    return validate_importance(acc, a.shape[1])


def gram_from_activations(activations: np.ndarray) -> np.ndarray:
    """G = A^T A (fp64 accumulation, chunked). For in=2880 this is 33MB fp32."""
    a = np.asarray(activations)
    if a.ndim != 2:
        raise ValueError(f"activations must be 2-D [tokens, in], got shape {a.shape}")
    g = np.zeros((a.shape[1], a.shape[1]), dtype=np.float64)
    for start in range(0, a.shape[0], 2048):
        chunk = a[start : start + 2048].astype(np.float64)
        g += chunk.T @ chunk
    return g


def _as_2d(array: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    arr = np.asarray(array, dtype=np.float32)
    return arr.reshape(-1, arr.shape[-1]), tuple(arr.shape)


def weighted_output_rel_error(matrix: np.ndarray, q: QuantizedTensor, gram: np.ndarray) -> float:
    """sqrt( tr((W-Ŵ) G (W-Ŵ)^T) / tr(W G W^T) ) — output-MSE relative error."""
    w, _ = _as_2d(matrix)
    qq = QuantizedTensor(
        codes=q.codes,
        codebook=q.codebook,
        rowscale=q.rowscale,
        shape=w.shape,
        sub_dim=q.sub_dim,
    )
    d = (w - dequantize_matrix(qq)).astype(np.float64)
    num = float((d @ gram * d).sum())
    den = float((w.astype(np.float64) @ gram * w.astype(np.float64)).sum())
    return float(np.sqrt(max(num, 0.0) / den)) if den > 0 else float("inf")


def refine_row_scales_diag(
    matrix: np.ndarray, q: QuantizedTensor, importance: np.ndarray
) -> QuantizedTensor:
    """Re-solve per-row scales under a diagonal-Hessian approximation.

    alpha_r = Σ_j imp_j·W_rj·Û_rj / Σ_j imp_j·Û_rj²  (Û = dequant with scale 1)
    Rows with zero denominator keep their previous scale. Returns a copy.
    """
    w, _shape = _as_2d(matrix)
    imp = validate_importance(importance, w.shape[1])
    unit = QuantizedTensor(
        codes=q.codes,
        codebook=q.codebook,
        rowscale=np.ones_like(q.rowscale),
        shape=w.shape,
        sub_dim=q.sub_dim,
    )
    u = dequantize_matrix(unit).astype(np.float64)
    wd = w.astype(np.float64)
    num = (wd * u * imp[None, :]).sum(axis=1)
    den = (u * u * imp[None, :]).sum(axis=1)
    new_scale = q.rowscale.astype(np.float64).copy()
    ok = den > 0
    # alpha is the TOTAL scale multiplying the unit dequantization
    new_scale[ok] = num[ok] / den[ok]
    new_scale = np.where(new_scale > 0, new_scale, q.rowscale.astype(np.float64))
    return QuantizedTensor(
        codes=q.codes,
        codebook=q.codebook,
        rowscale=new_scale.astype(np.float32),
        shape=q.shape,
        sub_dim=q.sub_dim,
    )


def quantize_tensor_qat(
    array: np.ndarray,
    sub_dim: int,
    importance: np.ndarray,
    *,
    refine_scales: bool = True,
    **kwargs,
) -> QuantizedTensor:
    """Activation-weighted PQ + closed-form rowscale refinement for one tensor.

    importance: per-input-channel weights over the LAST axis (mean-square
    calibration activations, from importance_from_activations).
    """
    arr = np.asarray(array)
    if arr.ndim == 0:
        raise ValueError("scalar tensors cannot be PQ-quantized")
    imp = validate_importance(importance, arr.shape[-1])
    q = quantize_tensor(arr, sub_dim=sub_dim, input_importance=imp, **kwargs)
    if refine_scales:
        matrix2d, _ = _as_2d(arr)
        q2d = QuantizedTensor(
            codes=q.codes,
            codebook=q.codebook,
            rowscale=q.rowscale,
            shape=matrix2d.shape,
            sub_dim=q.sub_dim,
        )
        refined = refine_row_scales_diag(matrix2d, q2d, imp)
        q = QuantizedTensor(
            codes=q.codes,
            codebook=q.codebook,
            rowscale=refined.rowscale,
            shape=q.shape,
            sub_dim=q.sub_dim,
        )
    return q
