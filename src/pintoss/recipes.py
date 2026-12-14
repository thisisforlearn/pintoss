"""Quantization recipes and bits-per-weight (BPW) accounting.

Two tracks exist, and pintoss is honest about both:

1. **GGUF track (usable, shippable)** — llama.cpp requantization of the
   MXFP4 GGUF. Stock llama.cpp types bottom out far above 0.80 BPW
   (IQ1_S raw block = 1.5625 BPW, and llama.cpp silently bumps some tensors
   to higher precision, so *effective* BPW is higher). Worse, requantizing
   already-4-bit MXFP4 experts to IQ1 is double quantization and typically
   destroys Harmony chat behaviour. So the GGUF track is a *ladder*:
   IQ1-mix -> IQ2-mix -> Q2-mix, shipped only if the eval gate passes.

2. **Sub-1-bit track (experimental, checkpointed hourly, MEASUREMENT-ONLY —
   never in the ship ladder)** — per-matrix product vector quantization (see
   ``pintoss.subbit``). Expert matrices at subvector dim 16/32 give ~0.35 BPW
   for experts; whole-model projection depends on the non-expert quant fields
   of the recipe (0.55 BPW with Q2_K-class rest, ~1.05 with Q8-class rest).
   It is NOT llama.cpp-runnable; its quality is measured, never assumed, and
   it can never be the shipped artifact.

BPW definitions used everywhere in pintoss:

- ``raw BPW``: bits per weight of the quant block type (e.g. IQ1_S = 1.5625).
- ``effective BPW``: ``file_bytes * 8 / param_count`` — the only number that
  counts for the 0.80 claim. Always computed from the real file.
- ``avg BPW (estimate)``: param-share-weighted mix of raw BPWs, used for
  planning before a file exists.
"""

from __future__ import annotations

from dataclasses import dataclass

# Raw block BPW from ggml-common.h (llama.cpp). Effective BPW in real files
# is higher because quantize bumps token_embd / output / attn_v tensors.
QUANT_RAW_BPW: dict[str, float] = {
    "IQ1_S": 1.5625,
    "IQ1_M": 1.75,
    "TQ1_0": 1.6875,
    "IQ2_XXS": 2.0625,
    "IQ2_XS": 2.3125,
    "IQ2_S": 2.6875,
    "Q2_K": 2.625,
    "Q3_K": 3.4375,
    "Q4_K_M": 4.75,
    "Q8_0": 8.5,
    "MXFP4": 4.25,  # 17 bytes / 32 weights (1B E8M0 scale + 16B nibbles)
    "BF16": 16.0,
    "F32": 32.0,
}

# gpt-oss-20b parameter split from its config (24 layers, hidden/intermediate
# 2880, 32 experts/layer): experts ~19.11B, attention ~0.64B, embeddings +
# LM head ~1.16B, total ~20.9B. Callers should pass measured counts (from a
# real manifest) when available — these defaults are for planning only.
GPT_OSS_20B_PARAMS = {
    "total": 20_910_000_000,
    "moe_expert": 19_110_000_000,
    "attn": 640_000_000,
    "embed_output": 1_160_000_000,  # embeddings + LM head (tied-weight approx: see raw_bpw)
}


def _validate_counts(counts: dict) -> dict:
    import math as _math

    if not counts:
        raise ValueError("param_counts must not be empty")
    for key in ("total", "moe_expert", "attn", "embed_output"):
        if key not in counts:
            raise ValueError(f"param_counts missing {key!r}")
        _v = counts[key]
        if (
            isinstance(_v, bool)
            or not isinstance(_v, (int, float))
            or not _math.isfinite(float(_v))
        ):
            raise ValueError(f"param_counts[{key!r}] must be a finite number, got {_v!r}")
        if counts[key] < 0:
            raise ValueError(f"param_counts[{key!r}] must be >= 0")
    if counts["total"] <= 0:
        raise ValueError("total param count must be positive")
    parts = counts["moe_expert"] + counts["attn"] + counts["embed_output"]
    if parts > counts["total"]:
        raise ValueError(f"component counts ({parts}) exceed total ({counts['total']})")
    return counts


@dataclass(frozen=True)
class Recipe:
    """One rung of the ladder."""

    name: str
    track: str  # "gguf" | "subbit"
    moe_quant: str  # quant type for expert tensors (or PQ profile for subbit)
    attn_quant: str = "Q4_K_M"
    embed_quant: str = "Q8_0"
    output_quant: str = "Q8_0"
    use_imatrix: bool = True
    description: str = ""

    def raw_bpw(self, param_counts: dict[str, int] | None = None) -> float:
        """Param-share-weighted average raw BPW (planning estimate).

        Every component is weighted by its own param count and its own quant
        field — attn_quant, embed_quant AND output_quant all matter.
        embed_output is counted once (tied-weight approximation): its BPW is
        the mean of embed and output quants, documented here rather than
        silently double-counted. For the subbit track the moe_quant is a PQ
        profile and the attn/embed/output fields describe the *projected*
        non-expert storage basis (expert-only measured BPW lives in the HF
        manifest).
        """
        counts = _validate_counts(param_counts if param_counts is not None else GPT_OSS_20B_PARAMS)
        total = counts["total"]
        moe_bpw = QUANT_RAW_BPW.get(self.moe_quant)
        if moe_bpw is None:
            if self.track == "subbit":
                moe_bpw = _subbit_profile_bpw(self.moe_quant)
            else:
                raise KeyError(f"unknown quant type: {self.moe_quant}")
        for field_name in ("attn_quant", "embed_quant", "output_quant"):
            if getattr(self, field_name) not in QUANT_RAW_BPW:
                raise KeyError(f"unknown quant type for {field_name}: {getattr(self, field_name)}")
        embed_bpw = (QUANT_RAW_BPW[self.embed_quant] + QUANT_RAW_BPW[self.output_quant]) / 2
        bits = (
            counts["moe_expert"] * moe_bpw
            + counts["attn"] * QUANT_RAW_BPW[self.attn_quant]
            + counts["embed_output"] * embed_bpw
        )
        # any residual params (total - parts) are ignored rather than invented
        return bits / total


def _pq_bpw(sub_dim: int, out_features: int = 2880, in_features: int = 2880) -> float:
    """Planning BPW for one PQ matrix: 8/d + 16/in + 256*d*16/(out*in)."""
    return 8.0 / sub_dim + 16.0 / in_features + 256 * sub_dim * 16.0 / (out_features * in_features)


def _subbit_profile_bpw(profile: str) -> float:
    """Expert BPW for a PQ profile name like 'pq32-gateup_pq16-down' (2880x2880 basis)."""
    if profile == "pq32-gateup_pq16-down":
        return (2 / 3) * _pq_bpw(32) + (1 / 3) * _pq_bpw(16)
    if profile == "pq16-uniform":
        return _pq_bpw(16)
    raise KeyError(f"unknown subbit profile: {profile}")


# SHIP LADDER (gguf track), in evaluation order. The first GGUF rung that
# passes the eval gate (<=10% quality drop, see evalgate.py) is the one that
# ships. The subbit recipe below is MEASUREMENT-ONLY: it is checkpointed to
# HF hourly for research data but is deliberately NOT part of the ship ladder
# (it has no llama.cpp runner and no chat-quality claim).
LADDER: tuple[Recipe, ...] = (
    Recipe(
        name="pintoss-subbit-08",
        track="subbit",
        moe_quant="pq32-gateup_pq16-down",
        attn_quant="Q2_K",
        embed_quant="Q2_K",
        output_quant="Q2_K",
        use_imatrix=False,
        description=(
            "EXPERIMENTAL measurement-only product-VQ track (NOT shippable). "
            "Projected whole-model ~0.55 BPW assumes non-experts at Q2_K-class "
            "storage (attn/embed/output fields above); expert-only BPW is "
            "measured in the HF manifest. Custom format, CPU reference "
            "dequantizer only. Chat quality NOT claimed."
        ),
    ),
    Recipe(
        name="pintoss-iq1-mix",
        track="gguf",
        moe_quant="IQ1_S",
        description=(
            "Lowest stock GGUF rung. Expect failure on MXFP4 requantization "
            "(double quantization); kept so the ladder measures it honestly."
        ),
    ),
    Recipe(
        name="pintoss-iq2-mix",
        track="gguf",
        moe_quant="IQ2_XS",
        description="First plausibly usable GGUF rung with imatrix.",
    ),
    Recipe(
        name="pintoss-q2-mix",
        track="gguf",
        moe_quant="Q2_K",
        description="Fallback rung: ~7-8 GB class, far more stable.",
    ),
    Recipe(
        name="pintoss-q4-mix",
        track="gguf",
        moe_quant="Q4_K_M",
        description="Safety rung if every low-bit rung fails the gate.",
    ),
)

RECIPES: dict[str, Recipe] = {r.name: r for r in LADDER}


def get_recipe(name: str) -> Recipe:
    try:
        return RECIPES[name]
    except KeyError:
        known = ", ".join(sorted(RECIPES))
        raise KeyError(f"unknown recipe {name!r}; known: {known}") from None


def actual_bpw(n_bytes: int, n_params: int) -> float:
    """Effective BPW from a real file size. The only BPW that counts."""
    import math as _math

    if isinstance(n_bytes, bool) or isinstance(n_params, bool):
        raise ValueError("n_bytes/n_params must be numbers, not bool")
    if not _math.isfinite(float(n_bytes)) or not _math.isfinite(float(n_params)):
        raise ValueError("n_bytes/n_params must be finite")
    if n_params <= 0:
        raise ValueError("n_params must be positive")
    if n_bytes <= 0:
        raise ValueError("n_bytes must be positive")
    return n_bytes * 8.0 / n_params


def expected_bytes(bpw: float, n_params: int) -> float:
    import math as _math

    if not _math.isfinite(float(bpw)) or not _math.isfinite(float(n_params)):
        raise ValueError("bpw and n_params must be finite")
    if bpw <= 0 or n_params <= 0:
        raise ValueError("bpw and n_params must be positive")
    return bpw * n_params / 8.0


def recipe_table(param_counts: dict[str, int] | None = None) -> list[dict]:
    counts = _validate_counts(param_counts if param_counts is not None else GPT_OSS_20B_PARAMS)
    rows = []
    for r in LADDER:
        bpw = r.raw_bpw(counts)
        rows.append(
            {
                "name": r.name,
                "track": r.track,
                "moe_quant": r.moe_quant,
                "est_avg_bpw": round(bpw, 3),
                "est_file_gb": round(expected_bytes(bpw, counts["total"]) / 1e9, 2),
                "imatrix": r.use_imatrix,
            }
        )
    return rows
