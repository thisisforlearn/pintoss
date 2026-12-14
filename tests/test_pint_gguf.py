"""Synthetic GGUF (gpt-oss-shaped, real MXFP4 expert tensors) -> .pint export."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
_local = str(ROOT / ".localdeps")
if Path(_local).is_dir() and _local not in sys.path:
    sys.path.insert(0, _local)

gguf = pytest.importorskip("gguf")
from gguf import GGUFWriter  # noqa: E402
from gguf.constants import GGMLQuantizationType  # noqa: E402
from gguf.quants import quantize as gguf_quantize  # noqa: E402

from pintoss.pint_export import _gpt2_byte_decoder  # noqa: E402
from pintoss.pint_export_gguf import export_pint_gguf  # noqa: E402

H, INTER, V, LAYERS, HEADS, KVH, DIM, NE = 64, 64, 128, 2, 4, 1, 16, 2
Q_DIM, KV_DIM = HEADS * DIM, KVH * DIM


def _tiny_tokenizer() -> dict:
    inv = {b: ch for ch, b in _gpt2_byte_decoder().items()}
    vocab = {inv[b]: b for b in range(256)}
    vocab["ab"] = 256
    return {
        "model": {"vocab": vocab, "merges": ["a b"]},
        "added_tokens": [
            {"id": 300, "content": "<|endoftext|>", "special": True},
            {"id": 301, "content": "<|return|>", "special": True},
            {"id": 302, "content": "<|channel|>", "special": True},
            {"id": 303, "content": "<|message|>", "special": True},
            {"id": 304, "content": "<|start|>", "special": True},
            {"id": 305, "content": "<|end|>", "special": True},
        ],
    }


def _write_synthetic_gguf(path: Path) -> None:
    rng = np.random.default_rng(3)

    def F(shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    def MX(shape):
        return gguf_quantize(F(shape), GGMLQuantizationType.MXFP4)

    w = GGUFWriter(str(path), "gpt-oss")
    w.add_name("tiny-gpt-oss")
    w.add_vocab_size(V)
    w.add_context_length(1024)
    w.add_embedding_length(H)
    w.add_block_count(LAYERS)
    w.add_feed_forward_length(INTER)
    w.add_expert_count(NE)
    w.add_expert_used_count(1)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KVH)
    w.add_key_length(DIM)
    w.add_value_length(DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(150000.0)
    w.add_tensor("token_embd.weight", F((V, H)))
    w.add_tensor("output.weight", F((V, H)))
    w.add_tensor("output_norm.weight", F((H,)))
    for layer in range(LAYERS):
        p = f"blk.{layer}"
        w.add_tensor(f"{p}.attn_norm.weight", F((H,)))
        w.add_tensor(f"{p}.post_attention_norm.weight", F((H,)))
        for nm, out in [
            ("attn_q", Q_DIM),
            ("attn_k", KV_DIM),
            ("attn_v", KV_DIM),
            ("attn_output", H),
        ]:
            cols = Q_DIM if nm == "attn_output" else H
            w.add_tensor(f"{p}.{nm}.weight", F((out, cols)))
            w.add_tensor(f"{p}.{nm}.bias", F((out,)))
        w.add_tensor(f"{p}.attn_sinks.weight", F((HEADS,)))
        w.add_tensor(f"{p}.ffn_gate_inp.weight", F((NE, H)))
        w.add_tensor(f"{p}.ffn_gate_inp.bias", F((NE,)))
        for nm, shp in [
            ("ffn_gate_exps", (NE, INTER, H)),
            ("ffn_up_exps", (NE, INTER, H)),
            ("ffn_down_exps", (NE, H, INTER)),
        ]:
            w.add_tensor(f"{p}.{nm}.weight", MX(shp), raw_dtype=GGMLQuantizationType.MXFP4)
            w.add_tensor(f"{p}.{nm}.bias", F(shp[:-1] + (shp[1],)) if False else F((NE, shp[1])))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_gguf_to_pint_phone_fast_v2(tmp_path):
    gguf_path = tmp_path / "tiny.gguf"
    _write_synthetic_gguf(gguf_path)
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    config = {
        "hidden_size": H,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_local_experts": NE,
        "num_experts_per_tok": 1,
        "vocab_size": V,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KVH,
        "head_dim": DIM,
        "max_position_embeddings": 1024,
        "sliding_window": 4,
        "rope_theta": 150000.0,
        "rms_norm_eps": 1e-5,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "eos_token_id": 127,
    }
    (cfg_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (cfg_dir / "tokenizer.json").write_text(json.dumps(_tiny_tokenizer()), encoding="utf-8")
    out = tmp_path / "tiny.pint"
    manifest = export_pint_gguf(gguf_path, out, config_dir=cfg_dir, profile="phone-fast-v2")
    data = out.read_bytes()
    assert data[:8] == b"PINTOSS\0"
    hidden, inter, layers = struct.unpack_from("<III", data, 80)
    assert (hidden, inter, layers) == (H, INTER, LAYERS)
    assert manifest["profile"] == "phone-fast-v2"
    assert (
        manifest["whole_model_bpw_measured"] < 20.0
    )  # tiny dims: per-tensor codebooks dominate; real 20B is ~0.5-0.9
    names = {t["name"] for t in manifest["tensors"]}
    assert "layers.0.mlp.experts.1.gate_up_proj" in names
    assert "layers.1.self_attn.o_proj" in names
    gate = next(
        t for t in manifest["tensors"] if t["name"] == "layers.0.mlp.experts.0.gate_up_proj"
    )
    assert gate["rows"] == 2 * INTER and gate["cols"] == H and gate["sub_dim"] == 16
    assert gate["recon"]["cosine"] > 0.5  # MXFP4 dequant + PQ round-trip preserves structure


def test_feedback_quantizer_not_worse():
    from pintoss.qat import (
        gram_from_activations,
        quantize_matrix_feedback,
        weighted_output_rel_error,
    )
    from pintoss.subbit import quantize_matrix

    rng = np.random.default_rng(0)
    w = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    a = rng.standard_normal((2048, 256)).astype(np.float32)
    mix = rng.standard_normal((256, 256)).astype(np.float32) * 0.2 + np.eye(256, dtype=np.float32)
    a = (a @ mix).astype(np.float32)
    gram = gram_from_activations(a)
    imp = np.maximum(np.diag(gram), 0)
    plain = quantize_matrix(w, sub_dim=16, input_importance=imp)
    fb = quantize_matrix_feedback(w, gram, sub_dim=16)
    assert (
        weighted_output_rel_error(w, fb, gram) <= weighted_output_rel_error(w, plain, gram) * 1.02
    )
    assert fb.codes.shape == (128, 16)
