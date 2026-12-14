"""Stream a llama.cpp MXFP4/BF16 GGUF (gpt-oss) into a .pint phone file.

This is the Kaggle-viable path: the 12 GB GGUF is memory-mapped, tensors are
dequantized and PQ-quantized ONE at a time (never materializing a 40 GB BF16
model), and the .pint is written atomically (tmp file + rename, header/dir
patched by seek at the end).

Tensor mapping (llama.cpp GPT_OSS arch, verified against constants.py):
  token_embd.weight      -> embed_tokens        output.weight -> lm_head
  output_norm.weight     -> norm.weight
  blk.{l}.attn_norm      -> input_layernorm     blk.{l}.post_attention_norm -> post_attention_layernorm
  blk.{l}.attn_{q,k,v,output}.weight/.bias -> self_attn.{q,k,v,o}_proj
  blk.{l}.attn_sinks.weight -> self_attn.sinks
  blk.{l}.ffn_gate_inp   -> mlp.router
  blk.{l}.ffn_gate_exps/ffn_up_exps (MXFP4, split at conversion) interleaved
      -> mlp.experts.{e}.gate_up_proj ; blk.{l}.ffn_down_exps -> down_proj

Profiles (phone-fast-v2 is the default target, ~1.4 GB):
  phone-fast-v2: gate_up PQd16, down PQd16, attn PQd16, embed+lm_head PQd8
  phone-fast:    gate_up PQd32, down PQd16, attn PQd16, embed+lm_head PQd32
  phone:         gate_up PQd32, down PQd16, attn PQd16, embed+lm_head Q8

Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

from pintoss.pint_export import (
    ALIGN,
    DIR_ENTRY_LEN,
    HEADER_LEN,
    MAGIC,
    VERSION,
    TensorOut,
    _f32_tensor,
    _pq_tensor,
    _q8_tensor,
    build_tok1,
)
from pintoss.progress import ProgressBar
from pintoss.subbit import dequantize_mxfp4_blocks, dequantize_tensor, reconstruction_stats

PROFILES = {
    "phone-fast-v2": {"embed": "pq8", "attn_sub": 16, "gate_up_sub": 16, "down_sub": 16},
    "phone-fast": {"embed": "pq32", "attn_sub": 16, "gate_up_sub": 32, "down_sub": 16},
    "phone": {"embed": "q8", "attn_sub": 16, "gate_up_sub": 32, "down_sub": 16},
}


def _load_gguf(path: str | Path):
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError(
            "gguf package required: pip install gguf (Kaggle: pip install gguf)"
        ) from exc
    return gguf, gguf.GGUFReader(str(path))


def _float_array(gguf_mod, tensor) -> np.ndarray:
    """Dequantize one ReaderTensor (or a slice already applied via .data view)."""
    qtype = tensor.tensor_type
    data = tensor.data
    try:
        from gguf.quants import dequantize as _dq

        return np.asarray(_dq(data, qtype), dtype=np.float32)
    except Exception:
        pass
    if str(qtype).endswith("MXFP4") or getattr(qtype, "name", "") == "MXFP4":
        return dequantize_mxfp4_blocks(np.asarray(data, dtype=np.uint8)).astype(np.float32)
    if data.dtype == np.uint8 and getattr(qtype, "name", "") in ("BF16", "F16"):
        u = np.asarray(data).view(np.uint16)
        return (u.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(data, dtype=np.float32)


def _tensor_out_from_q(name: str, q, matrix: np.ndarray) -> TensorOut:
    q.rowscale = q.rowscale.astype(np.float16).astype(np.float32)
    stats = reconstruction_stats(matrix, dequantize_tensor(q))
    codebook = q.codebook.astype(np.float16)
    if codebook.shape[0] < 256:
        codebook = np.pad(codebook, ((0, 256 - codebook.shape[0]), (0, 0)))
    return TensorOut(
        name,
        0,
        q.sub_dim,
        q.shape[0],
        q.shape[1],
        data=q.codes.tobytes(),
        aux=codebook.tobytes(),
        scale=q.rowscale.astype(np.float16).tobytes(),
        stats=stats,
    )


def _pq_maybe_qat(name, matrix, sub_dim, importance, gram, qat_iters):
    """PQ a matrix, via GPTQ-feedback if a Gram is given, else weighted/plain."""
    if gram is not None:
        from pintoss.qat import quantize_matrix_feedback

        q = quantize_matrix_feedback(matrix.astype(np.float32), gram, sub_dim, n_iter=qat_iters)
        return _tensor_out_from_q(name, q, matrix)
    if importance is not None:
        return _pq_tensor(name, matrix, sub_dim, input_importance=importance, qat_iters=qat_iters)
    return _pq_tensor(name, matrix, sub_dim)


def export_pint_gguf(
    gguf_path: str | Path,
    out_path: str | Path,
    *,
    config_dir: str | Path,
    profile: str = "phone-fast-v2",
    qat_importance: dict[str, np.ndarray] | None = None,
    qat_grams: dict[str, np.ndarray] | None = None,
    qat_iters: int = 8,
    allow_no_tokenizer: bool = False,
    progress: bool = True,
) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    prof = PROFILES[profile]
    gguf_path = Path(gguf_path)
    out_path = Path(out_path)
    config_dir = Path(config_dir)
    config = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    hidden = int(config["hidden_size"])
    inter = int(config["intermediate_size"])
    n_layer = int(config["num_hidden_layers"])
    n_expert = int(config["num_local_experts"])
    vocab = int(config["vocab_size"])

    gguf_mod, reader = _load_gguf(gguf_path)
    by_name = {t.name: t for t in reader.tensors}

    def raw(name: str):
        t = by_name.get(name)
        if t is None:
            raise KeyError(f"GGUF tensor {name!r} missing; available sample: {sorted(by_name)[:8]}")
        return t

    def f32(name: str) -> np.ndarray:
        return _float_array(gguf_mod, raw(name))

    def imp(hf_key: str):
        if qat_importance is None and qat_grams is None:
            return None, None
        if qat_grams is not None and hf_key in qat_grams:
            return None, qat_grams[hf_key]
        if qat_importance is not None:
            if hf_key not in qat_importance:
                raise ValueError(f"QAT importance missing for {hf_key} (loud failure)")
            return qat_importance[hf_key], None
        return None, None

    def embed_tensor(pint_name: str, gguf_name: str, hf_key: str) -> TensorOut:
        m = f32(gguf_name)
        if m.shape != (vocab, hidden):
            raise ValueError(f"{gguf_name}: expected shape {(vocab, hidden)}, got {m.shape}")
        mode = prof["embed"]
        if mode == "q8":
            return _q8_tensor(pint_name, m)
        sub = int(mode[2:])
        i, g = imp(hf_key)
        return _pq_maybe_qat(pint_name, m, sub, i, g, qat_iters)

    # ---- deterministic tensor order/names for the directory placeholder ----
    names: list[str] = ["embed_tokens", "lm_head", "norm.weight"]
    for layer in range(n_layer):
        d = f"layers.{layer}"
        names += [f"{d}.input_layernorm.weight", f"{d}.post_attention_layernorm.weight"]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            names += [f"{d}.self_attn.{proj}", f"{d}.self_attn.{proj}.bias"]
        names += [f"{d}.self_attn.sinks", f"{d}.mlp.router.weight", f"{d}.mlp.router.bias"]
        for e in range(n_expert):
            names += [
                f"{d}.mlp.experts.{e}.gate_up_proj",
                f"{d}.mlp.experts.{e}.gate_up_proj.bias",
                f"{d}.mlp.experts.{e}.down_proj",
                f"{d}.mlp.experts.{e}.down_proj.bias",
            ]
    n_tensors = len(names)
    dir_off = HEADER_LEN
    dir_len = n_tensors * DIR_ENTRY_LEN
    names_blob = bytearray()
    name_offsets = []
    for nm in names:
        name_offsets.append(len(names_blob))
        names_blob.extend(nm.encode("utf-8"))

    if config_dir.joinpath("tokenizer.json").is_file():
        tok_bytes = build_tok1(
            json.loads((config_dir / "tokenizer.json").read_text(encoding="utf-8"))
        )
    elif allow_no_tokenizer:
        tok_bytes = b""
    else:
        raise FileNotFoundError(
            f"tokenizer.json not found in {config_dir} (required for chat-capable .pint)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.pint")
    manifest_tensors: list[dict] = []
    bar = ProgressBar(n_tensors, "gguf->pint tensors") if progress else None
    done = 0

    def note(t: TensorOut) -> None:
        nonlocal done
        done += 1
        if bar:
            bar.update(done)
        manifest_tensors.append(
            {
                "name": t.name,
                "kind": t.kind,
                "sub_dim": t.sub_dim,
                "rows": t.rows,
                "cols": t.cols,
                "bytes": len(t.data) + len(t.aux) + len(t.scale),
                "bpw": round(t.bpw(), 4),
                "recon": t.stats,
            }
        )

    with open(tmp_path, "wb") as fh:
        fh.write(b"\0" * HEADER_LEN)
        fh.write(b"\0" * dir_len)
        fh.write(bytes(names_blob))

        def align_to() -> None:
            while fh.tell() % ALIGN:
                fh.write(b"\0")

        def write_tensor(t: TensorOut) -> tuple[int, int, int, int, int, int]:
            align_to()
            d_off = fh.tell()
            fh.write(t.data)
            align_to()
            a_off = fh.tell() if t.aux else 0
            fh.write(t.aux)
            align_to()
            s_off = fh.tell() if t.scale else 0
            fh.write(t.scale)
            return (d_off, len(t.data), a_off, len(t.aux), s_off, len(t.scale))

        offsets: list[tuple[int, int, int, int, int, int]] = []

        def emit(t: TensorOut) -> None:
            offsets.append(write_tensor(t))
            note(t)
            del t

        emit(embed_tensor("embed_tokens", "token_embd.weight", "model.embed_tokens.weight"))
        lm_name = "output.weight" if "output.weight" in by_name else "token_embd.weight"
        emit(embed_tensor("lm_head", lm_name, "lm_head.weight"))
        emit(_f32_tensor("norm.weight", f32("output_norm.weight")))

        for layer in range(n_layer):
            g = f"blk.{layer}"
            d = f"layers.{layer}"
            emit(_f32_tensor(f"{d}.input_layernorm.weight", f32(f"{g}.attn_norm.weight")))
            emit(
                _f32_tensor(
                    f"{d}.post_attention_layernorm.weight", f32(f"{g}.post_attention_norm.weight")
                )
            )
            for gg_name, proj in (
                ("attn_q", "q_proj"),
                ("attn_k", "k_proj"),
                ("attn_v", "v_proj"),
                ("attn_output", "o_proj"),
            ):
                m = f32(f"{g}.{gg_name}.weight")
                i, gr = imp(f"model.layers.{layer}.self_attn.{proj}.weight")
                emit(_pq_maybe_qat(f"{d}.self_attn.{proj}", m, prof["attn_sub"], i, gr, qat_iters))
                emit(_f32_tensor(f"{d}.self_attn.{proj}.bias", f32(f"{g}.{gg_name}.bias")))
            emit(_f32_tensor(f"{d}.self_attn.sinks", f32(f"{g}.attn_sinks.weight")))
            emit(_f32_tensor(f"{d}.mlp.router.weight", f32(f"{g}.ffn_gate_inp.weight")))
            emit(_f32_tensor(f"{d}.mlp.router.bias", f32(f"{g}.ffn_gate_inp.bias")))
            gate_t = raw(f"{g}.ffn_gate_exps.weight")
            up_t = raw(f"{g}.ffn_up_exps.weight")
            down_t = raw(f"{g}.ffn_down_exps.weight")
            gate_b = f32(f"{g}.ffn_gate_exps.bias")
            up_b = f32(f"{g}.ffn_up_exps.bias")
            down_b = f32(f"{g}.ffn_down_exps.bias")
            gu_imp, gu_gram = imp(f"model.layers.{layer}.mlp.experts.gate_up_proj")
            dn_imp, dn_gram = imp(f"model.layers.{layer}.mlp.experts.down_proj")
            for e in range(n_expert):
                # slice packed expert BEFORE dequantizing (memory: one expert at a time)
                gate_e = np.asarray(
                    gguf_mod.quants.dequantize(gate_t.data[e], gate_t.tensor_type), dtype=np.float32
                )
                up_e = np.asarray(
                    gguf_mod.quants.dequantize(up_t.data[e], up_t.tensor_type), dtype=np.float32
                )
                gu = np.empty((gate_e.shape[0] + up_e.shape[0], gate_e.shape[1]), dtype=np.float32)
                gu[0::2] = gate_e
                gu[1::2] = up_e
                emit(
                    _pq_maybe_qat(
                        f"{d}.mlp.experts.{e}.gate_up_proj",
                        gu,
                        prof["gate_up_sub"],
                        gu_imp,
                        gu_gram,
                        qat_iters,
                    )
                )
                gu_bias = np.empty(gu.shape[0], dtype=np.float32)
                gu_bias[0::2] = gate_b[e]
                gu_bias[1::2] = up_b[e]
                emit(_f32_tensor(f"{d}.mlp.experts.{e}.gate_up_proj.bias", gu_bias))
                down_e = np.asarray(
                    gguf_mod.quants.dequantize(down_t.data[e], down_t.tensor_type), dtype=np.float32
                )
                emit(
                    _pq_maybe_qat(
                        f"{d}.mlp.experts.{e}.down_proj",
                        down_e,
                        prof["down_sub"],
                        dn_imp,
                        dn_gram,
                        qat_iters,
                    )
                )
                emit(_f32_tensor(f"{d}.mlp.experts.{e}.down_proj.bias", down_b[e]))
                del gate_e, up_e, gu, down_e
        if bar:
            bar.finish()
        align_to()
        tok_off = fh.tell() if tok_bytes else 0
        if tok_bytes:
            fh.write(tok_bytes)
        align_to()
        manifest_off_pos = fh.tell()

        manifest: dict = {
            "format": "pint",
            "version": VERSION,
            "source": "gguf",
            "gguf_file": str(gguf_path),
            "profile": profile,
            "embed_mode": prof["embed"],
            "attn_sub_dim": prof["attn_sub"],
            "config": config,
            "qat": {
                "enabled": qat_importance is not None or qat_grams is not None,
                "iters": qat_iters,
                "feedback_grams": sorted(qat_grams) if qat_grams else [],
            },
            "tensors": manifest_tensors,
        }
        total_params = sum(t["rows"] * t["cols"] for t in manifest_tensors)
        total_bytes = sum(t["bytes"] for t in manifest_tensors)
        manifest["whole_model_bpw_measured"] = (
            total_bytes * 8.0 / total_params if total_params else None
        )
        manifest["total_tensor_bytes"] = total_bytes
        manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
        fh.write(manifest_bytes)
        file_len = fh.tell()

        # ---- patch header + directory (single atomic completion) ----
        header = bytearray(HEADER_LEN)
        header[0:8] = MAGIC
        struct.pack_into("<I", header, 8, VERSION)
        struct.pack_into("<I", header, 12, HEADER_LEN)
        struct.pack_into("<I", header, 20, n_tensors)
        struct.pack_into("<Q", header, 24, dir_off)
        struct.pack_into("<Q", header, 32, dir_len)
        struct.pack_into("<Q", header, 40, tok_off)
        struct.pack_into("<Q", header, 48, len(tok_bytes))
        struct.pack_into("<Q", header, 56, manifest_off_pos)
        struct.pack_into("<Q", header, 64, len(manifest_bytes))
        struct.pack_into("<Q", header, 72, file_len)
        struct.pack_into("<I", header, 80, hidden)
        struct.pack_into("<I", header, 84, inter)
        struct.pack_into("<I", header, 88, n_layer)
        struct.pack_into("<I", header, 92, n_expert)
        struct.pack_into(
            "<I",
            header,
            96,
            int(config.get("num_experts_per_tok", config.get("experts_per_token", 4))),
        )
        struct.pack_into("<I", header, 100, vocab)
        struct.pack_into("<I", header, 104, int(config["num_attention_heads"]))
        struct.pack_into("<I", header, 108, int(config["num_key_value_heads"]))
        struct.pack_into("<I", header, 112, int(config["head_dim"]))
        struct.pack_into("<I", header, 116, int(config.get("max_position_embeddings", 131072)))
        struct.pack_into("<I", header, 120, int(config.get("sliding_window", 128)))
        struct.pack_into("<f", header, 124, float(config.get("rope_theta", 150000.0)))
        struct.pack_into("<f", header, 128, float(config.get("rms_norm_eps", 1e-5)))
        struct.pack_into("<f", header, 132, float(config.get("swiglu_limit", 7.0)))
        struct.pack_into("<f", header, 136, float(config.get("swiglu_alpha", 1.702)))
        struct.pack_into("<I", header, 140, int(config.get("eos_token_id", 200002)))
        fh.seek(0)
        fh.write(bytes(header))
        # directory entries in emit order (manifest_tensors preserves it)
        for idx, (mt, noff, blob) in enumerate(zip(manifest_tensors, name_offsets, offsets)):
            e = bytearray(DIR_ENTRY_LEN)
            struct.pack_into("<I", e, 0, noff)
            struct.pack_into("<H", e, 4, len(mt["name"].encode("utf-8")))
            e[6] = int(mt["kind"])
            struct.pack_into("<H", e, 8, int(mt["sub_dim"]))
            struct.pack_into("<I", e, 12, int(mt["rows"]))
            struct.pack_into("<I", e, 16, int(mt["cols"]))
            struct.pack_into("<Q", e, 24, blob[0])
            struct.pack_into("<Q", e, 32, blob[1])
            struct.pack_into("<Q", e, 40, blob[2])
            struct.pack_into("<Q", e, 48, blob[3])
            struct.pack_into("<Q", e, 56, blob[4])
            struct.pack_into("<Q", e, 64, blob[5])
            fh.seek(dir_off + idx * DIR_ENTRY_LEN)
            fh.write(bytes(e))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)
    manifest["file_bytes"] = out_path.stat().st_size
    manifest["file_sha256"] = (
        hashlib.sha256(out_path.read_bytes()).hexdigest()
        if out_path.stat().st_size < 64 * 1024 * 1024
        else None
    )
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export GGUF (gpt-oss MXFP4/BF16) to .pint phone file")
    ap.add_argument("gguf_path")
    ap.add_argument("out_path")
    ap.add_argument(
        "--config-dir",
        required=True,
        help="dir containing config.json + tokenizer.json (from openai/gpt-oss-20b)",
    )
    ap.add_argument("--profile", default="phone-fast-v2", choices=sorted(PROFILES))
    ap.add_argument("--qat-importance", default=None)
    ap.add_argument(
        "--qat-grams",
        default=None,
        help="npz of per-tensor Gram matrices (HF names) for GPTQ-feedback PQ",
    )
    ap.add_argument("--qat-iters", type=int, default=8)
    ap.add_argument("--allow-no-tokenizer", action="store_true")
    a = ap.parse_args()
    imp = gram = None
    if a.qat_importance:
        with np.load(a.qat_importance, allow_pickle=False) as d:
            imp = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
    if a.qat_grams:
        with np.load(a.qat_grams, allow_pickle=False) as d:
            gram = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
    m = export_pint_gguf(
        a.gguf_path,
        a.out_path,
        config_dir=a.config_dir,
        profile=a.profile,
        qat_importance=imp,
        qat_grams=gram,
        qat_iters=a.qat_iters,
        allow_no_tokenizer=a.allow_no_tokenizer,
    )
    print(
        f"wrote {a.out_path}: {m['file_bytes']} bytes, whole-model BPW {m['whole_model_bpw_measured']:.3f}, profile {a.profile}"
    )
