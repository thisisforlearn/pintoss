"""RAM budget calculator: will this model + 32k KV cache fit my device?

Defaults model the owner's target: 8 GB Android phone, 32k context.
GPT-OSS KV geometry: 24 layers alternating sliding(128)/full, 8 KV heads,
head_dim 64. Per-token-per-layer quantized KV (per 32-dim block scales):
fp16 2048 B, q8_0 1088 B, q4_0 576 B (see docs/PHONE_RUNTIME.md).
Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KV_BLOCK_BYTES = {"fp16": 64, "q8": 34, "q8_0": 34, "q4": 18, "q4_0": 18}
KV_ALIASES = {"f16": "fp16", "q8_0": "q8", "q4_0": "q4"}


def _norm_kv(kv: str) -> str:
    kv = KV_ALIASES.get(kv, kv)
    if kv not in ("fp16", "q8", "q4"):
        raise ValueError(f"kv must be fp16|q8|q4, got {kv!r}")
    return kv


def kv_token_bytes(kv: str = "q4", *, kv_heads: int = 8, head_dim: int = 32 * 2) -> int:
    """Bytes per token per layer (K+V) for the given geometry/quant."""
    if not isinstance(kv_heads, int) or isinstance(kv_heads, bool) or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive int, got {kv_heads!r}")
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")
    kv = _norm_kv(kv)
    if head_dim % 32 != 0:
        raise ValueError("head_dim must be a multiple of 32")
    blocks_per_side = kv_heads * (head_dim // 32)
    return 2 * blocks_per_side * KV_BLOCK_BYTES[kv]


def kv_bytes_at_ctx(
    ctx: int = 32768,
    kv: str = "q4",
    *,
    n_layer: int = 24,
    kv_heads: int = 8,
    head_dim: int = 64,
    sliding_window: int = 128,
) -> int:
    """Peak KV bytes: sliding layers capped at `sliding_window` tokens,
    full layers grow to `ctx`."""
    if ctx <= 0:
        raise ValueError(f"ctx must be positive, got {ctx}")
    if sliding_window <= 0 or n_layer <= 0:
        raise ValueError("sliding_window and n_layer must be positive")
    tb = kv_token_bytes(kv, kv_heads=kv_heads, head_dim=head_dim)
    n_full = n_layer // 2
    n_swa = n_layer - n_full
    # runtime allocates full layers in 1024-token blocks: round ctx up to a block
    alloc_ctx = ((ctx + 1023) // 1024) * 1024
    return n_swa * min(sliding_window, ctx) * tb + n_full * alloc_ctx * tb


@dataclass(frozen=True)
class BudgetReport:
    weights_gb: float
    kv: str
    ctx: int
    ram_gb: float
    kv_gb: float
    total_gb: float
    headroom_gb: float
    fits: bool

    def summary(self) -> str:
        verdict = "FITS" if self.fits else "DOES NOT FIT"
        return (
            f"[{verdict}] weights={self.weights_gb:.2f} GiB + KV({self.kv}, ctx={self.ctx})={self.kv_gb:.2f} GiB "
            f"+ workspace/OS reserve -> total {self.total_gb:.2f} GiB of {self.ram_gb:.0f} GiB "
            f"(headroom {self.headroom_gb:.2f} GiB)"
        )


def phone_budget(
    weights_gb: float,
    *,
    ram_gb: float = 8.0,
    kv: str = "q4",
    ctx: int = 32768,
    workspace_gb: float = 0.5,
    os_reserve_gb: float = 2.5,
    **geom,
) -> BudgetReport:
    for _name, _val in [
        ("weights_gb", weights_gb),
        ("ram_gb", ram_gb),
        ("workspace_gb", workspace_gb),
        ("os_reserve_gb", os_reserve_gb),
    ]:
        if (
            isinstance(_val, bool)
            or not isinstance(_val, (int, float))
            or not math.isfinite(float(_val))
        ):
            raise ValueError(f"{_name} must be a finite number, got {_val!r}")
    if weights_gb < 0 or ram_gb <= 0 or workspace_gb < 0 or os_reserve_gb < 0:
        raise ValueError("weights/workspace/reserve must be >= 0 and ram_gb > 0")
    kv_gb = kv_bytes_at_ctx(ctx, kv, **geom) / (1024**3)
    total = weights_gb + kv_gb + workspace_gb + os_reserve_gb
    return BudgetReport(
        weights_gb=weights_gb,
        kv=_norm_kv(kv),
        ctx=ctx,
        ram_gb=ram_gb,
        kv_gb=kv_gb,
        total_gb=total,
        headroom_gb=ram_gb - total,
        fits=total <= ram_gb,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="pintoss RAM budget (8GB phone / 32k default)")
    ap.add_argument("--weights-gb", type=float, required=True)
    ap.add_argument("--ram-gb", type=float, default=8.0)
    ap.add_argument("--kv", default="q4", choices=["q4", "q8", "fp16"])
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()
    print(phone_budget(a.weights_gb, ram_gb=a.ram_gb, kv=a.kv, ctx=a.ctx).summary())
