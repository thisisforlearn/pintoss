"""Experimental sub-1-bit track: per-matrix product vector quantization.

Design (see docs/QUALITY_PLAN.md for the math and honest expectations):

- Each expert matrix W[out, in] (in divisible by subvector dim d) is split
  into subvectors of length d. Rows are normalized by a per-row RMS scale
  (fp16), subvectors are clustered into a 256-entry codebook (fp16,
  per-tensor), and each subvector is stored as one uint8 index.
- Effective BPW per tensor = 8/d (indices) + 16/in (rowscale) +
  256*d*16/(out*in) (codebook). d=16 -> ~0.52 BPW; d=32 -> ~0.27 BPW.
- Default profile: gate/up matrices (2/3 of expert params) at d=32,
  down matrices (1/3) at d=16 -> ~0.354 BPW experts, ~0.72 BPW whole-model
  with Q8 non-experts (param-split dependent; the manifest always reports
  the measured number).

This format is a research checkpoint format, NOT a llama.cpp format.
Dequantization is reference semantics (pure gather + scale), portable to
Rust/Vulkan later. Quality at these bitrates is expected to be poor
without recovery fine-tuning — pintoss records reconstruction error
instead of claiming chat quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class QuantizedTensor:
    codes: np.ndarray  # uint8 [rows, in/d]
    codebook: np.ndarray  # float16 [256, d] (or fewer rows if n_codebook < 256)
    rowscale: np.ndarray  # float32 [rows] (stored fp16 on disk)
    shape: tuple[int, ...]  # original tensor shape
    sub_dim: int

    @property
    def n_params(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def stored_bytes(self) -> int:
        return (
            int(self.codes.nbytes)
            + int(self.codebook.nbytes)
            + int(self.rowscale.astype(np.float16).nbytes)
        )

    def effective_bpw(self) -> float:
        return self.stored_bytes() * 8.0 / self.n_params


def effective_bpw_matrix(
    out_features: int, in_features: int, sub_dim: int, n_codebook: int = 256
) -> float:
    """Exact planning BPW for a [out, in] matrix under this scheme."""
    if in_features % sub_dim != 0:
        raise ValueError(f"in_features {in_features} not divisible by sub_dim {sub_dim}")
    n = out_features * in_features
    index_bits = 8  # uint8 code per subvector (256-entry codebook)
    return index_bits / sub_dim + 16.0 / in_features + n_codebook * sub_dim * 16.0 / n


def _kmeans(
    vectors: np.ndarray,
    n_codebook: int,
    *,
    n_iter: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic Lloyd's k-means on a training sample. Returns centroids."""
    rng = np.random.default_rng(seed)
    n = len(vectors)
    k = min(n_codebook, n)
    if k == 0:
        raise ValueError("no vectors to cluster")
    # init: spaced samples (deterministic, distribution-aware)
    idx = np.linspace(0, n - 1, num=k).astype(int)
    centroids = vectors[idx].astype(np.float64).copy()
    for _ in range(n_iter):
        # assign in chunks to bound memory
        labels = np.empty(n, dtype=np.int32)
        for start in range(0, n, 65536):
            chunk = vectors[start : start + 65536].astype(np.float64)
            d = (
                (chunk**2).sum(axis=1)[:, None]
                + (centroids**2).sum(axis=1)[None, :]
                - 2.0 * chunk @ centroids.T
            )
            labels[start : start + 65536] = np.argmin(d, axis=1)
        new = centroids.copy()
        for j in range(k):
            members = vectors[labels == j]
            if len(members):
                new[j] = members.astype(np.float64).mean(axis=0)
            else:  # dead centroid: reseed to a random sample
                new[j] = vectors[int(rng.integers(0, n))].astype(np.float64)
        if np.allclose(new, centroids):
            centroids = new
            break
        centroids = new
    return centroids


def _assign(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    labels = np.empty(len(vectors), dtype=np.uint8 if len(centroids) <= 256 else np.uint16)
    c2 = (centroids**2).sum(axis=1)
    for start in range(0, len(vectors), 65536):
        chunk = vectors[start : start + 65536].astype(np.float64)
        d = (chunk**2).sum(axis=1)[:, None] + c2[None, :] - 2.0 * chunk @ centroids.T
        labels[start : start + 65536] = np.argmin(d, axis=1).astype(labels.dtype)
    return labels


def validate_importance(weights: np.ndarray, expected_len: int) -> np.ndarray:
    """Validate/normalize per-input-channel importance (activation-aware PQ).

    Returns float64 weights with mean 1. Rejects wrong shape, non-finite,
    negative, or all-zero inputs loudly (silent fallback would fake QAT).
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != expected_len:
        raise ValueError(f"importance must be 1-D of length {expected_len}, got shape {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("importance contains NaN/Inf")
    if (w < 0).any():
        raise ValueError("importance must be >= 0")
    if w.sum() <= 0:
        raise ValueError("importance must not be all-zero")
    return w / w.mean()


def _weighted_distances(
    chunk: np.ndarray, weights: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    xw = chunk * weights
    return (xw * chunk).sum(axis=1)[:, None] + weights @ (centroids**2).T - 2.0 * xw @ centroids.T


def _kmeans_weighted(
    vectors: np.ndarray,
    weights: np.ndarray,
    n_codebook: int,
    *,
    n_iter: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Lloyd's k-means under per-coordinate weights (diagonal-Hessian metric)."""
    rng = np.random.default_rng(seed)
    n = len(vectors)
    k = min(n_codebook, n)
    if k == 0:
        raise ValueError("no vectors to cluster")
    idx = np.linspace(0, n - 1, num=k).astype(int)
    centroids = vectors[idx].astype(np.float64).copy()
    v64 = vectors.astype(np.float64)
    w64 = weights.astype(np.float64)
    for _ in range(n_iter):
        labels = np.empty(n, dtype=np.int32)
        for start in range(0, n, 32768):
            labels[start : start + 32768] = np.argmin(
                _weighted_distances(
                    v64[start : start + 32768], w64[start : start + 32768], centroids
                ),
                axis=1,
            )
        num = np.zeros_like(centroids)
        den = np.zeros_like(centroids)
        np.add.at(num, labels, v64 * w64)
        np.add.at(den, labels, w64)
        new = centroids.copy()
        ok = den > 0
        new[ok] = num[ok] / den[ok]
        for j in range(k):
            if not ok[j].any():
                new[j] = v64[int(rng.integers(0, n))]
        if np.allclose(new, centroids):
            centroids = new
            break
        centroids = new
    return centroids


def _assign_weighted(vectors: np.ndarray, weights: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    labels = np.empty(len(vectors), dtype=np.uint8 if len(centroids) <= 256 else np.uint16)
    v64 = vectors.astype(np.float64)
    w64 = weights.astype(np.float64)
    for start in range(0, len(vectors), 32768):
        d = _weighted_distances(v64[start : start + 32768], w64[start : start + 32768], centroids)
        labels[start : start + 32768] = np.argmin(d, axis=1).astype(labels.dtype)
    return labels


def quantize_matrix(
    matrix: np.ndarray,
    sub_dim: int = 16,
    *,
    n_codebook: int = 256,
    n_iter: int = 8,
    train_sample: int = 8192,
    seed: int = 0,
    input_importance: np.ndarray | None = None,
) -> QuantizedTensor:
    """Quantize a 2-D matrix W[out, in]; in must be divisible by sub_dim."""
    if matrix.ndim != 2:
        raise ValueError(f"expected 2-D matrix, got shape {matrix.shape}")
    out_f, in_f = matrix.shape
    if in_f % sub_dim != 0:
        raise ValueError(f"in_features {in_f} not divisible by sub_dim {sub_dim}")
    w = matrix.astype(np.float32)
    rowscale = np.sqrt(np.mean(w**2, axis=1)) + 1e-8
    normalized = w / rowscale[:, None]
    subvectors = normalized.reshape(out_f, in_f // sub_dim, sub_dim).reshape(-1, sub_dim)

    n_sub = in_f // sub_dim
    if input_importance is None:
        if len(subvectors) > train_sample:
            stride = int(np.ceil(len(subvectors) / train_sample))
            training = subvectors[::stride][:train_sample]
        else:
            training = subvectors
        centroids = _kmeans(training, n_codebook, n_iter=n_iter, seed=seed)
        codes = _assign(subvectors, centroids).reshape(out_f, n_sub)
    else:
        imp = validate_importance(input_importance, in_f)
        seg_weights = np.tile(imp.reshape(n_sub, sub_dim), (out_f, 1)).astype(np.float64)
        if len(subvectors) > train_sample:
            stride = int(np.ceil(len(subvectors) / train_sample))
            training = subvectors[::stride][:train_sample]
            train_w = seg_weights[::stride][:train_sample]
        else:
            training, train_w = subvectors, seg_weights
        centroids = _kmeans_weighted(training, train_w, n_codebook, n_iter=n_iter, seed=seed)
        codes = _assign_weighted(subvectors, seg_weights, centroids).reshape(out_f, n_sub)
    return QuantizedTensor(
        codes=codes,
        codebook=centroids.astype(np.float16),
        rowscale=rowscale.astype(np.float32),
        shape=tuple(matrix.shape),
        sub_dim=sub_dim,
    )


def dequantize_matrix(q: QuantizedTensor) -> np.ndarray:
    """Reference dequantization: gather codebook rows, rescale per row."""
    out_f, in_f = q.shape
    cb = q.codebook.astype(np.float32)
    gathered = cb[q.codes.astype(np.int64)]  # [out, in/d, d]
    restored = gathered.reshape(out_f, in_f)
    return (restored * q.rowscale.astype(np.float32)[:, None]).astype(np.float32)


def quantize_tensor(array: np.ndarray, sub_dim: int = 16, **kwargs) -> QuantizedTensor:
    """Quantize any tensor by flattening leading dims into matrix rows."""
    if array.ndim == 0:
        raise ValueError("scalar tensors cannot be PQ-quantized")
    matrix = array.reshape(-1, array.shape[-1]).astype(np.float32)
    # pad last dim conceptually not supported: callers pick sub_dim dividing it
    q = quantize_matrix(matrix, sub_dim=sub_dim, **kwargs)
    q.shape = tuple(array.shape)
    return q


def dequantize_tensor(q: QuantizedTensor) -> np.ndarray:
    matrix = dequantize_matrix(
        QuantizedTensor(
            codes=q.codes,
            codebook=q.codebook,
            rowscale=q.rowscale,
            shape=(q.codes.shape[0], q.codes.shape[1] * q.sub_dim),
            sub_dim=q.sub_dim,
        )
    )
    return matrix.reshape(q.shape)


def reconstruction_stats(original: np.ndarray, restored: np.ndarray) -> dict:
    o = original.astype(np.float64).ravel()
    r = restored.astype(np.float64).ravel()
    mse = float(np.mean((o - r) ** 2))
    denom = float(np.sqrt(np.sum(o**2) * np.sum(r**2)))
    cosine = float(np.dot(o, r) / denom) if denom > 0 else 0.0
    rel = float(np.sqrt(np.sum((o - r) ** 2)) / (np.sqrt(np.sum(o**2)) + 1e-12))
    return {"mse": mse, "cosine": cosine, "rel_err": rel}


# -- MXFP4 block dequantization (GGUF/OCP layout) -------------------------
# One block = 32 weights: 1 byte E8M0 scale + 16 bytes holding 32 E2M1
# nibbles (low nibble = earlier weight). E2M1 positive magnitudes by index:
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def dequantize_mxfp4_blocks(packed: np.ndarray) -> np.ndarray:
    """Dequantize GGUF MXFP4 blocks: uint8 [..., n_blocks*17] -> float [..., n_blocks*32].

    This is the primitive a GGUF-tensor extractor plugs into for the subbit
    track on packed sources. Scale byte is E8M0: value = 2^(byte-127),
    with byte 0 treated as a zero scale (OCP reserved encoding).
    """
    if packed.dtype != np.uint8:
        raise ValueError(f"expected uint8 packed blocks, got {packed.dtype}")
    if packed.shape[-1] % 17 != 0:
        raise ValueError(f"packed last dim {packed.shape[-1]} is not a multiple of 17")
    blocks = packed.reshape(*packed.shape[:-1], -1, 17)
    if np.any(blocks[..., 0] == 255):
        raise ValueError(
            "MXFP4 E8M0 scale byte 255 is reserved (would overflow to inf); refusing to dequantize silently"
        )
    scale_byte = blocks[..., 0].astype(np.int32)
    scale = np.where(scale_byte == 0, 0.0, np.exp2((scale_byte - 127).astype(np.float32)))
    nibbles = blocks[..., 1:]  # 16 bytes -> 32 nibbles
    low = nibbles & 0x0F
    high = (nibbles >> 4) & 0x0F
    # ggml MXFP4 packing: low nibbles are elements 0..15, high nibbles are
    # elements 16..31 (concat halves, NOT interleaved).
    interleaved = np.concatenate([low, high], axis=-1)
    sign = np.where((interleaved & 0x08) != 0, -1.0, 1.0).astype(np.float32)
    magnitude = _E2M1[interleaved & 0x07]
    values = sign * magnitude * scale[..., None]
    return values.reshape(*packed.shape[:-1], -1).astype(np.float32)


def save_quantized(q: QuantizedTensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        codes=q.codes,
        codebook=q.codebook,
        rowscale=q.rowscale.astype(np.float16),
        shape=np.array(q.shape, dtype=np.int64),
        sub_dim=np.int64(q.sub_dim),
    )


def load_quantized(path: str | Path) -> QuantizedTensor:
    with np.load(path, allow_pickle=False) as data:
        return QuantizedTensor(
            codes=data["codes"],
            codebook=data["codebook"],
            rowscale=data["rowscale"].astype(np.float32),
            shape=tuple(int(x) for x in data["shape"]),
            sub_dim=int(data["sub_dim"]),
        )
