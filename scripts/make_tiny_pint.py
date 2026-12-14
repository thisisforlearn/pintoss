"""Generate tests/fixtures/tiny.pint (tiny GPT-OSS-shaped model) via pint_export.

Used by both the Python exporter test and the Rust fixture forward test.
Run: python scripts/make_tiny_pint.py
Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

from pintoss.pint_export import _gpt2_byte_decoder, export_pint  # noqa: E402


def _rand(rng: np.random.Generator, shape) -> np.ndarray:
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def build_tiny_source(root: Path) -> Path:
    rng = np.random.default_rng(7)
    hidden, inter, layers, heads, kvh, dim, vocab, experts = 32, 16, 2, 2, 1, 32, 20, 2
    q_dim, kv_dim = heads * dim, kvh * dim
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _rand(rng, (vocab, hidden)),
        "lm_head.weight": _rand(rng, (vocab, hidden)),
        "model.norm.weight": _rand(rng, (hidden,)),
    }
    for layer in range(layers):
        p = f"model.layers.{layer}"
        t[f"{p}.input_layernorm.weight"] = _rand(rng, (hidden,))
        t[f"{p}.post_attention_layernorm.weight"] = _rand(rng, (hidden,))
        for proj, rows in [
            ("q_proj", q_dim),
            ("k_proj", kv_dim),
            ("v_proj", kv_dim),
            ("o_proj", hidden),
        ]:
            cols = q_dim if proj == "o_proj" else hidden
            t[f"{p}.self_attn.{proj}.weight"] = _rand(rng, (rows, cols))
            t[f"{p}.self_attn.{proj}.bias"] = _rand(rng, (rows,))
        t[f"{p}.self_attn.sinks"] = _rand(rng, (heads,))
        t[f"{p}.mlp.router.weight"] = _rand(rng, (experts, hidden))
        t[f"{p}.mlp.router.bias"] = _rand(rng, (experts,))
        t[f"{p}.mlp.experts.gate_up_proj"] = _rand(rng, (experts, hidden, 2 * inter))
        t[f"{p}.mlp.experts.gate_up_proj_bias"] = _rand(rng, (experts, 2 * inter))
        t[f"{p}.mlp.experts.down_proj"] = _rand(rng, (experts, inter, hidden))
        t[f"{p}.mlp.experts.down_proj_bias"] = _rand(rng, (experts, hidden))
    root.mkdir(parents=True, exist_ok=True)
    save_file(t, str(root / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_local_experts": experts,
        "num_experts_per_tok": 1,
        "vocab_size": vocab,
        "num_attention_heads": heads,
        "num_key_value_heads": kvh,
        "head_dim": dim,
        "max_position_embeddings": 1024,
        "sliding_window": 4,
        "rope_theta": 150000.0,
        "rms_norm_eps": 1e-5,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "eos_token_id": 19,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _inv = {b: ch for ch, b in _gpt2_byte_decoder().items()}
    _vocab = {_inv[b]: b for b in range(256)}
    _vocab["ab"] = 256
    _vocab["ba"] = 257
    tokenizer = {
        "model": {
            "vocab": _vocab,
            "merges": ["a b"],
        },
        "added_tokens": [
            {"id": 19, "content": "<|endoftext|>", "special": True},
            {"id": 18, "content": "<|return|>", "special": True},
            {"id": 17, "content": "<|channel|>", "special": True},
            {"id": 16, "content": "<|message|>", "special": True},
            {"id": 15, "content": "<|start|>", "special": True},
            {"id": 14, "content": "<|end|>", "special": True},
        ],
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return root


def main() -> int:
    out = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tiny.pint"
    with tempfile.TemporaryDirectory() as td:
        src = build_tiny_source(Path(td) / "tiny-src")
        manifest = export_pint(src, out, embed_mode="q8")
    print(f"wrote {out} ({out.stat().st_size} bytes, tensors={len(manifest['tensors'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
