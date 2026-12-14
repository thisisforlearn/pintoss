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


def quantize_matrix_feedback(
    matrix: np.ndarray,
    gram: np.ndarray,
    sub_dim: int,
    *,
    n_iter: int = 8,
    damp_frac: float = 0.01,
    seed: int = 0,
    lazy_block: int = 128,
) -> QuantizedTensor:
    """GPTQ/GPTVQ-style error-feedback PQ under a full Hessian Gram.

    Single shared codebook per tensor (format constraint): centroids are
    trained once with diagonal-weighted k-means, then subvectors are assigned
    left-to-right; each subvector's quantization error is compensated into
    future columns via the Cholesky factor of H^-1 (lazy 128-column blocks).
    Operates in row-normalized space (rowscale folded back at the end).
    """
    from pintoss.subbit import _kmeans_weighted, validate_importance as _vi

    w = np.asarray(matrix, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected 2-D matrix, got {w.shape}")
    out_f, in_f = w.shape
    if in_f % sub_dim != 0:
        raise ValueError(f"in_features {in_f} not divisible by sub_dim {sub_dim}")
    g = np.asarray(gram, dtype=np.float64)
    if g.shape != (in_f, in_f):
        raise ValueError(f"gram must be [{in_f},{in_f}], got {g.shape}")
    if not np.isfinite(g).all():
        raise ValueError("gram contains NaN/Inf")
    rowscale = (np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=1)) + 1e-8).astype(np.float32)
    wn = (w / rowscale[:, None]).astype(np.float32)
    n_sub = in_f // sub_dim
    diag_imp = _vi(np.maximum(np.diag(g), 0.0), in_f)
    subvectors = wn.reshape(out_f, n_sub, sub_dim).reshape(-1, sub_dim)
    seg_w = np.tile(diag_imp.reshape(n_sub, sub_dim), (out_f, 1))
    sample_idx = np.linspace(0, len(subvectors) - 1, num=min(len(subvectors), 8192)).astype(int)
    centroids = _kmeans_weighted(
        subvectors[sample_idx], seg_w[sample_idx], 256, n_iter=n_iter, seed=seed
    )
    # snap centroids to stored fp16 precision BEFORE assignment, so feedback
    # errors match what dequantization will actually store
    centroids = centroids.astype(np.float16).astype(np.float64)
    lazy_block = max(sub_dim, (lazy_block // sub_dim) * sub_dim)

    # U = chol(inv(H + damp*I))^T  (upper triangular), with damping escalation
    damp = damp_frac * max(float(np.mean(np.diag(g))), 1e-12)
    U = None
    for _try in range(5):
        try:
            inv_h = np.linalg.inv(g + damp * np.eye(in_f))
            inv_h = (inv_h + inv_h.T) / 2
            U = np.linalg.cholesky(inv_h).T
            break
        except np.linalg.LinAlgError:
            damp *= 10.0
    if U is None:
        raise ValueError("Hessian factorization failed after damping escalation")
    U32 = U.astype(np.float32)
    inv_diag_blocks = []
    for j in range(n_sub):
        s = slice(j * sub_dim, (j + 1) * sub_dim)
        inv_diag_blocks.append(np.linalg.inv(U[s, s]).astype(np.float32))

    from pintoss.subbit import _assign_weighted

    def _feedback_pass(centroids_f64):
        """One left-to-right pass; also records compensated (pre-assignment)
        subvectors from a row subsample for codebook retraining."""
        codes = np.empty((out_f, n_sub), dtype=np.uint8)
        work = wn.copy()
        c32 = centroids_f64.astype(np.float32)
        row_step = max(1, out_f // 512)
        comp_chunks: list[np.ndarray] = []
        comp_weights: list[np.ndarray] = []
        for block_start in range(0, in_f, lazy_block):
            block_end = min(block_start + lazy_block, in_f)
            err_block = np.zeros((out_f, block_end - block_start), dtype=np.float32)
            for local_start in range(block_start, block_end, sub_dim):
                s = slice(local_start, local_start + sub_dim)
                a = work[:, s]
                seg_w_rows = np.tile(diag_imp[s], (out_f, 1))
                idx = _assign_weighted(a, seg_w_rows, centroids_f64)
                codes[:, local_start // sub_dim] = idx
                comp_chunks.append(a[::row_step].copy())
                comp_weights.append(np.tile(diag_imp[s], (a[::row_step].shape[0], 1)))
                e = a - c32[idx]
                err_block[:, local_start - block_start : local_start - block_start + sub_dim] = (
                    e @ inv_diag_blocks[local_start // sub_dim]
                )
                fut = slice(local_start + sub_dim, block_end)
                if fut.start < block_end:
                    work[:, fut] -= (
                        err_block[
                            :, local_start - block_start : local_start - block_start + sub_dim
                        ]
                        @ U32[s, fut]
                    )
            if block_end < in_f:
                work[:, block_end:] -= err_block @ U32[block_start:block_end, block_end:]
        comp = (
            np.concatenate(comp_chunks) if comp_chunks else np.empty((0, sub_dim), dtype=np.float32)
        )
        comp_w = (
            np.concatenate(comp_weights)
            if comp_weights
            else np.empty((0, sub_dim), dtype=np.float64)
        )
        return codes, comp, comp_w

    # Pass 1 trains codes on uncompensated-trained centroids; retrain the
    # codebook on the COMPENSATED targets actually seen during feedback
    # (GPTVQ lesson: plain weights and compensated weights differ in tails),
    # then pass 2 re-quantizes from the original weights with the new book.
    _codes1, comp, comp_w = _feedback_pass(centroids)
    if len(comp) >= 256:
        sample_idx2 = np.linspace(0, len(comp) - 1, num=min(len(comp), 8192)).astype(int)
        centroids2 = _kmeans_weighted(
            comp[sample_idx2], comp_w[sample_idx2], 256, n_iter=n_iter, seed=seed + 1
        )
        centroids2 = centroids2.astype(np.float16).astype(np.float64)
        codes, _comp2, _w2 = _feedback_pass(centroids2)
        centroids = centroids2
    else:
        codes = _codes1
    return QuantizedTensor(
        codes=codes,
        codebook=centroids.astype(np.float16),
        rowscale=rowscale.astype(np.float32),
        shape=w.shape,
        sub_dim=sub_dim,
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


def _topk_loads(logits: np.ndarray, k: int) -> np.ndarray:
    """Fraction of tokens routing to each expert (stable argsort, ties -> low index)."""
    n, e = logits.shape
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    counts = np.bincount(idx.ravel(), minlength=e).astype(np.float64)
    return counts / max(n, 1)


def fit_router_correction(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    *,
    topk: int = 4,
    max_iter: int = 100,
) -> dict:
    """Fit per-layer router bias correction + temperature (IPF + KL grid).

    Damped iterative proportional fitting matches student top-k loads to
    teacher loads; temperature is then fit by minimizing KL over matched
    supports. Returns dict with delta_bias, temperature, and load-TV /
    overlap before-after metrics. Pure numpy, deterministic.
    """
    t = np.asarray(teacher_logits, dtype=np.float64)
    s = np.asarray(student_logits, dtype=np.float64)
    if t.shape != s.shape or t.ndim != 2 or t.shape[0] == 0:
        raise ValueError(f"logits must be identical non-empty [N,E], got {t.shape} vs {s.shape}")
    if not (np.isfinite(t).all() and np.isfinite(s).all()):
        raise ValueError("logits contain NaN/Inf")
    n, n_exp = t.shape
    if not (1 <= topk <= n_exp):
        raise ValueError(f"topk must be in 1..{n_exp}")
    target = _topk_loads(t, topk)
    sd = float(np.std(s)) or 1.0
    alpha = 0.5 / n

    def tv(delta):
        loads = _topk_loads(s + delta[None, :], topk)
        return 0.5 * float(np.abs(loads - target).sum()), loads

    delta = np.zeros(n_exp)
    best_tv, best_delta = tv(delta)
    cur_tv, loads = best_tv, _topk_loads(s, topk)
    for it in range(max_iter):
        step = np.clip(0.5 * np.log((target + alpha) / (loads + alpha)), -sd, sd)
        delta = np.clip(delta + step, -10 * sd, 10 * sd)
        delta -= delta.mean()
        cur_tv, loads = tv(delta)
        if cur_tv < best_tv:
            best_tv, best_delta = cur_tv, delta.copy()
        if cur_tv < 1e-3:
            break
        del it
    delta = best_delta
    corrected = s + delta[None, :]
    # temperature: minimize mean KL(teacher || student/T) over union supports
    sharp_t = np.argsort(-t, axis=1, kind="stable")[:, :topk]
    sharp_s = np.argsort(-corrected, axis=1, kind="stable")[:, :topk]

    def kl_for_temp(temp: float) -> float:
        total = 0.0
        cnt = 0
        for i in range(n):
            sup = np.union1d(sharp_t[i], sharp_s[i])
            pt = np.exp(t[i, sup] - t[i, sup].max())
            pt /= pt.sum()
            ps = np.exp((corrected[i, sup] - corrected[i, sup].max()) / temp)
            ps /= ps.sum()
            total += float((pt * (np.log(pt + 1e-300) - np.log(ps + 1e-300))).sum())
            cnt += 1
        return total / max(cnt, 1)

    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 25))
    vals = [kl_for_temp(float(x)) for x in grid]
    best_i = int(np.argmin(vals))
    temperature = float(grid[best_i])
    if best_i in (0, len(grid) - 1) and abs(vals[best_i] - kl_for_temp(1.0)) < 1e-12:
        temperature = 1.0

    def overlap(a_logits, b_logits):
        ta = np.argsort(-a_logits, axis=1, kind="stable")[:, :topk]
        tb = np.argsort(-b_logits, axis=1, kind="stable")[:, :topk]
        return float(np.mean([len(set(ta[i]) & set(tb[i])) / topk for i in range(n)]))

    return {
        "delta_bias": delta.astype(np.float32),
        "temperature": float(temperature),
        "load_tv_before": float(tv(np.zeros(n_exp))[0]),
        "load_tv_after": float(best_tv),
        "top4_overlap_before": overlap(t, s),
        "top4_overlap_after": overlap(t, corrected),
        "kl_before": float(kl_for_temp(1.0)),
        "kl_after": float(vals[best_i]),
        "iterations": max_iter,
    }


def apply_router_correction(
    weight: np.ndarray, bias: np.ndarray, delta_bias: np.ndarray, temperature: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fold (delta, T) into router weight/bias: W/T, (b+delta)/T."""
    if not (temperature > 0 and np.isfinite(temperature)):
        raise ValueError(f"temperature must be positive finite, got {temperature}")
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    d = np.asarray(delta_bias, dtype=np.float32)
    if b.shape != d.shape:
        raise ValueError(f"bias/delta shape mismatch: {b.shape} vs {d.shape}")
    return (w / temperature).astype(np.float32), ((b + d) / temperature).astype(np.float32)
