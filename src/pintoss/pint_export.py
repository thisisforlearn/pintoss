"""Export a float safetensors model directory to .pint v1 (pintoss runtime).

Format contract: runtime/src/format.rs (header 256B, 80B directory entries,
names blob, 64B-aligned blobs, TOK1 tokenizer section, manifest JSON footer).
Assignments: experts gate_up PQ d32 / down PQ d16; attention PQ d16;
embed/lm_head Q8 by default (--embed-mode pq32 for the smaller/faster/riskier
phone profile); router/norms/biases/sinks F32. Unknown tensors fail loudly.

Source honesty: input must be FLOAT tensors. Packed MXFP4 shards (the stock
HF safetensors) are rejected per-tensor with a clear error — dequantizing
them (transformers MXFP4 helpers / GGUF block extraction) is a separate
conversion step documented in docs/PHONE_RUNTIME.md.

Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import json
import struct
import unicodedata
from pathlib import Path

import numpy as np

from pintoss.subbit import dequantize_tensor, quantize_tensor, reconstruction_stats

MAGIC = b"PINTOSS\0"
VERSION = 1
HEADER_LEN = 256
DIR_ENTRY_LEN = 80
KIND_PQ, KIND_Q8, KIND_F32 = 0, 1, 2
ALIGN = 64


def _align(v: int) -> int:
    return (v + ALIGN - 1) // ALIGN * ALIGN


class TensorOut:
    def __init__(
        self,
        name,
        kind,
        sub_dim,
        rows,
        cols,
        data: bytes,
        aux: bytes = b"",
        scale: bytes = b"",
        stats=None,
    ):
        self.name, self.kind, self.sub_dim = name, kind, sub_dim
        self.rows, self.cols = rows, cols
        self.data, self.aux, self.scale = data, aux, scale
        self.stats = stats

    def bpw(self):
        n = self.rows * self.cols
        return (len(self.data) + len(self.aux) + len(self.scale)) * 8.0 / n if n else 0.0


def _pq_tensor(
    name,
    matrix: np.ndarray,
    sub_dim: int,
    input_importance: np.ndarray | None = None,
    qat_iters: int = 8,
) -> TensorOut:
    if input_importance is not None:
        from pintoss.qat import quantize_tensor_qat

        q = quantize_tensor_qat(
            matrix.astype(np.float32),
            sub_dim,
            input_importance,
            refine_scales=True,
            n_iter=qat_iters,
        )
    else:
        q = quantize_tensor(matrix.astype(np.float32), sub_dim=sub_dim)
    # stats must describe the saved artifact: rowscale persists as fp16
    q.rowscale = q.rowscale.astype(np.float16).astype(np.float32)
    stats = reconstruction_stats(matrix, dequantize_tensor(q))
    # .pint format fixes codebooks at exactly 256 rows (tiny matrices train fewer)
    codebook = q.codebook.astype(np.float16)
    if codebook.shape[0] < 256:
        codebook = np.pad(codebook, ((0, 256 - codebook.shape[0]), (0, 0)))
    return TensorOut(
        name,
        KIND_PQ,
        sub_dim,
        q.shape[0],
        q.shape[1] if len(q.shape) > 1 else 1,
        data=q.codes.tobytes(),
        aux=codebook.tobytes(),
        scale=q.rowscale.astype(np.float16).tobytes(),
        stats=stats,
    )


def _q8_tensor(name, matrix: np.ndarray) -> TensorOut:
    m = matrix.astype(np.float32)
    scales = np.max(np.abs(m), axis=1) / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    data = np.round(m / scales[:, None]).clip(-127, 127).astype(np.int8)
    return TensorOut(name, KIND_Q8, 0, m.shape[0], m.shape[1], data.tobytes(), aux=scales.tobytes())


def _f32_tensor(name, array: np.ndarray) -> TensorOut:
    a = np.asarray(array, dtype=np.float32)
    if a.ndim > 2:
        raise ValueError(f"{name}: F32 tensors must be <=2D, got shape {a.shape}")
    if a.ndim >= 2:
        rows, cols = int(a.shape[0]), int(a.shape[1])
    else:
        rows, cols = int(a.size), 1
    return TensorOut(name, KIND_F32, 0, rows, cols, a.reshape(-1).tobytes())


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _piece_bytes(piece: str, decoder: dict[str, int]) -> bytes:
    return bytes(decoder[ch] for ch in piece)


def build_tok1(tokenizer_json: dict) -> bytes:
    """TOK1 section bytes (see runtime/src/tokenizer.rs for the layout)."""
    model = tokenizer_json["model"]
    vocab: dict[str, int] = model["vocab"]
    decoder = _gpt2_byte_decoder()
    pieces_by_id: dict[int, bytes] = {}
    id_by_bytes: dict[bytes, int] = {}
    for piece, idx in vocab.items():
        if idx in pieces_by_id:
            raise ValueError(f"duplicate vocab id {idx} in tokenizer.json")
        b = _piece_bytes(piece, decoder)
        pieces_by_id[idx] = b
        id_by_bytes[b] = idx
    vocab_size = (max(pieces_by_id) + 1) if pieces_by_id else 0
    if set(pieces_by_id) != set(range(vocab_size)):
        raise ValueError(
            "tokenizer vocab ids are not contiguous from 0 (missing ids would decode as empty)"
        )
    pieces_list = [pieces_by_id.get(i, b"") for i in range(vocab_size)]
    missing_bytes = [b for b in range(256) if bytes([b]) not in id_by_bytes]
    if missing_bytes:
        raise ValueError(
            f"tokenizer is missing single-byte pieces for bytes {missing_bytes[:8]}... (all 256 required)"
        )
    offsets = [0]
    blob = bytearray()
    for p in pieces_list:
        blob.extend(p)
        offsets.append(len(blob))
    merges_raw = model.get("merges", [])
    merge_rows = []  # (key, rank, merged_id)
    for rank, item in enumerate(merges_raw):
        if isinstance(item, str):
            left_s, right_s = item.split(" ", 1)
        else:
            left_s, right_s = item[0], item[1]
        lb, rb = _piece_bytes(left_s, decoder), _piece_bytes(right_s, decoder)
        if lb not in id_by_bytes or rb not in id_by_bytes or (lb + rb) not in id_by_bytes:
            raise ValueError(f"merge #{rank} references missing piece(s): {left_s!r} + {right_s!r}")
        key = (id_by_bytes[lb] << 32) | id_by_bytes[rb]
        merge_rows.append((key, rank, id_by_bytes[lb + rb]))
    merge_rows.sort(key=lambda r: r[0])
    byte_map = [id_by_bytes.get(bytes([b]), 0) for b in range(256)]
    specials = sorted(tokenizer_json.get("added_tokens", []), key=lambda t: t["id"])
    if len({int(s["id"]) for s in specials}) != len(specials):
        raise ValueError("duplicate special token ids in tokenizer.json")
    if len({s["content"] for s in specials}) != len(specials):
        raise ValueError("duplicate special token names in tokenizer.json")
    ranges = _unicode_ranges()
    out = bytearray()
    out += b"TOK1"
    out += struct.pack("<I", 1)
    out += struct.pack("<I", vocab_size)
    out += struct.pack("<I", len(merge_rows))
    out += struct.pack("<I", len(specials))
    out += struct.pack("<I", len(ranges))
    out += struct.pack("<I", 1)
    out += struct.pack("<I", 0)
    for o in offsets:
        out += struct.pack("<I", o)
    out += blob
    for key, _rank, _mid in merge_rows:
        out += struct.pack("<Q", key)
    for _key, rank, _mid in merge_rows:
        out += struct.pack("<I", rank)
    for _key, _rank, mid in merge_rows:
        out += struct.pack("<I", mid)
    for v in byte_map:
        out += struct.pack("<I", v)
    for sp in specials:
        out += struct.pack("<I", int(sp["id"]))
        name_b = sp["content"].encode("utf-8")
        out += struct.pack("<H", len(name_b)) + bytes([1 if sp.get("special") else 0, 0])
        out += name_b
    for lo, hi, bits in ranges:
        out += struct.pack("<II", lo, hi) + bytes([bits, 0, 0, 0])
    return bytes(out)


def _unicode_ranges() -> list[tuple[int, int, int]]:
    ranges: list[tuple[int, int, int]] = []
    start = 0
    cur_bits = -1
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            bits = 0
        else:
            ch = chr(cp)
            cat = unicodedata.category(ch)
            bits = 0
            if cat[0] == "L":
                bits |= 1
            if cat in ("Lu", "Lt", "Lm", "Lo") or cat[0] == "M":
                bits |= 2
            if cat in ("Ll", "Lm", "Lo") or cat[0] == "M":
                bits |= 4
            if cat[0] == "N":
                bits |= 8
            if ch.isspace():
                bits |= 16
        if bits != cur_bits:
            if cur_bits > 0 or ranges:
                if start < cp:
                    ranges.append((start, cp - 1, cur_bits if cur_bits > 0 else 0))
            start = cp
            cur_bits = bits
    if start < 0x110000:
        ranges.append((start, 0x10FFFF, cur_bits if cur_bits > 0 else 0))
    # drop zero-bit ranges (runtime binary search handles gaps as class 0)
    return [(lo, hi, b) for lo, hi, b in ranges if b != 0]


def _load_float_tensors(source_dir: Path) -> dict[str, np.ndarray]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors required: pip install safetensors") from exc

    tensors: dict[str, np.ndarray] = {}
    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards in {source_dir}")

    def add(key: str, arr32: np.ndarray, shard_name: str) -> None:
        if key in tensors:
            raise ValueError(f"duplicate tensor {key} across shards (second in {shard_name})")
        if not np.isfinite(arr32).all():
            raise ValueError(f"tensor {key} contains NaN/Inf; refusing to export garbage")
        tensors[key] = arr32

    for shard in shards:
        # numpy safetensors has no BF16 type: peek dtypes first, fall back to
        # the torch loader for BF16 shards (available on Kaggle).
        needs_torch = False
        try:
            with safe_open(str(shard), framework="numpy") as handle:
                for key in handle.keys():
                    if handle.get_slice(key).get_dtype() == "BF16":
                        needs_torch = True
                        break
        except Exception:
            needs_torch = True
        if needs_torch:
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise RuntimeError(
                    f"shard {shard.name} needs the torch safetensors loader (BF16); install torch (preinstalled on Kaggle) or use float32 shards"
                ) from exc
            for key, tensor in load_file(str(shard)).items():
                add(key, tensor.detach().float().cpu().numpy(), shard.name)
            continue
        with safe_open(str(shard), framework="numpy") as handle:
            for key in handle.keys():
                arr = handle.get_tensor(key)
                if arr.dtype == np.uint8:
                    raise ValueError(
                        f"tensor {key} is packed uint8 (MXFP4) in {shard.name}; exporter needs FLOAT "
                        "safetensors (convert packed MXFP4 first — see docs/PHONE_RUNTIME.md)"
                    )
                dtype_name = str(arr.dtype)
                if arr.dtype.kind != "f" and "bfloat" not in dtype_name:
                    raise ValueError(
                        f"tensor {key} has non-float dtype {arr.dtype}; refusing silent cast"
                    )
                add(key, arr.astype(np.float32, copy=False), shard.name)
    return tensors


def _validate_config_shapes(tensors: dict[str, np.ndarray], config: dict) -> None:
    hidden = int(config["hidden_size"])
    inter = int(config["intermediate_size"])
    n_layer = int(config["num_hidden_layers"])
    n_expert = int(config["num_local_experts"])
    vocab = int(config["vocab_size"])
    q_dim = int(config["num_attention_heads"]) * int(config["head_dim"])
    kv_dim = int(config["num_key_value_heads"]) * int(config["head_dim"])
    layer_ids = sorted({int(k.split(".")[2]) for k in tensors if k.startswith("model.layers.")})
    if layer_ids != list(range(n_layer)):
        raise ValueError(f"layer ids {layer_ids} are not contiguous 0..{n_layer - 1} from config")

    def expect(name: str, shape: tuple) -> None:
        if name not in tensors:
            raise ValueError(f"missing required tensor {name}")
        actual = tuple(tensors[name].shape)
        if actual != shape:
            raise ValueError(f"{name}: expected shape {shape} from config, got {actual}")

    expect("model.embed_tokens.weight", (vocab, hidden))
    expect("lm_head.weight", (vocab, hidden))
    expect("model.norm.weight", (hidden,))
    for layer in range(n_layer):
        p = f"model.layers.{layer}"
        expect(f"{p}.input_layernorm.weight", (hidden,))
        expect(f"{p}.post_attention_layernorm.weight", (hidden,))
        expect(f"{p}.self_attn.q_proj.weight", (q_dim, hidden))
        expect(f"{p}.self_attn.q_proj.bias", (q_dim,))
        expect(f"{p}.self_attn.k_proj.weight", (kv_dim, hidden))
        expect(f"{p}.self_attn.k_proj.bias", (kv_dim,))
        expect(f"{p}.self_attn.v_proj.weight", (kv_dim, hidden))
        expect(f"{p}.self_attn.v_proj.bias", (kv_dim,))
        expect(f"{p}.self_attn.o_proj.weight", (hidden, q_dim))
        expect(f"{p}.self_attn.o_proj.bias", (hidden,))
        expect(f"{p}.self_attn.sinks", (int(config["num_attention_heads"]),))
        expect(f"{p}.mlp.router.weight", (n_expert, hidden))
        expect(f"{p}.mlp.router.bias", (n_expert,))
        expect(f"{p}.mlp.experts.gate_up_proj", (n_expert, hidden, 2 * inter))
        expect(f"{p}.mlp.experts.gate_up_proj_bias", (n_expert, 2 * inter))
        expect(f"{p}.mlp.experts.down_proj", (n_expert, inter, hidden))
        expect(f"{p}.mlp.experts.down_proj_bias", (n_expert, hidden))


def convert_tensors(
    tensors: dict[str, np.ndarray],
    *,
    embed_mode: str = "q8",
    attn_mode: str = "pq16",
    config: dict | None = None,
    qat_importance: dict[str, np.ndarray] | None = None,
    qat_iters: int = 8,
) -> list[TensorOut]:
    if config is None:
        raise ValueError("convert_tensors requires config (shape validation is not optional)")
    _validate_config_shapes(tensors, config)
    if embed_mode not in ("q8", "pq32", "pq16", "pq8"):
        raise ValueError(f"embed_mode must be q8|pq32|pq16|pq8, got {embed_mode!r}")
    if attn_mode not in ("pq16", "q8"):
        raise ValueError(f"attn_mode must be pq16|q8, got {attn_mode!r}")

    def imp_for(hf_name: str) -> np.ndarray | None:
        if qat_importance is None:
            return None
        if hf_name not in qat_importance:
            raise ValueError(
                f"QAT importance missing for PQ tensor {hf_name} (loud failure, no silent plain quantize)"
            )
        return qat_importance[hf_name]

    out: list[TensorOut] = []
    handled: set[str] = set()

    def take(hf_name: str) -> np.ndarray:
        handled.add(hf_name)
        if hf_name not in tensors:
            raise KeyError(f"missing required tensor {hf_name}")
        return tensors[hf_name]

    def embed_like(hf_name, pint_name, *, use_qat: bool = False):
        m = take(hf_name)
        if embed_mode == "q8":
            out.append(_q8_tensor(pint_name, m))
        elif use_qat:
            out.append(
                _pq_tensor(
                    pint_name,
                    m,
                    int(embed_mode[2:]),
                    input_importance=imp_for(hf_name),
                    qat_iters=qat_iters,
                )
            )
        else:
            out.append(_pq_tensor(pint_name, m, int(embed_mode[2:])))

    embed_like("model.embed_tokens.weight", "embed_tokens")
    embed_like("lm_head.weight", "lm_head", use_qat=True)
    out.append(_f32_tensor("norm.weight", take("model.norm.weight")))

    layer_ids = sorted({int(k.split(".")[2]) for k in tensors if k.startswith("model.layers.")})
    for layer in layer_ids:
        pre = f"model.layers.{layer}"
        dst = f"layers.{layer}"
        out.append(
            _f32_tensor(f"{dst}.input_layernorm.weight", take(f"{pre}.input_layernorm.weight"))
        )
        out.append(
            _f32_tensor(
                f"{dst}.post_attention_layernorm.weight",
                take(f"{pre}.post_attention_layernorm.weight"),
            )
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            attn_weight = take(f"{pre}.self_attn.{proj}.weight")
            if attn_mode == "q8":
                out.append(_q8_tensor(f"{dst}.self_attn.{proj}", attn_weight))
            else:
                out.append(
                    _pq_tensor(
                        f"{dst}.self_attn.{proj}",
                        attn_weight,
                        16,
                        input_importance=imp_for(f"{pre}.self_attn.{proj}.weight"),
                        qat_iters=qat_iters,
                    )
                )
            out.append(
                _f32_tensor(f"{dst}.self_attn.{proj}.bias", take(f"{pre}.self_attn.{proj}.bias"))
            )
        out.append(_f32_tensor(f"{dst}.self_attn.sinks", take(f"{pre}.self_attn.sinks")))
        out.append(_f32_tensor(f"{dst}.mlp.router.weight", take(f"{pre}.mlp.router.weight")))
        out.append(_f32_tensor(f"{dst}.mlp.router.bias", take(f"{pre}.mlp.router.bias")))
        gate_up = take(f"{pre}.mlp.experts.gate_up_proj")  # [E, hidden, 2*inter] (x @ W)
        gate_up_bias = take(f"{pre}.mlp.experts.gate_up_proj_bias")  # [E, 2*inter]
        down = take(f"{pre}.mlp.experts.down_proj")  # [E, inter, hidden]
        down_bias = take(f"{pre}.mlp.experts.down_proj_bias")  # [E, hidden]
        for e in range(gate_up.shape[0]):
            out.append(
                _pq_tensor(
                    f"{dst}.mlp.experts.{e}.gate_up_proj",
                    np.ascontiguousarray(gate_up[e].T),
                    32,
                    input_importance=imp_for(f"{pre}.mlp.experts.gate_up_proj"),
                    qat_iters=qat_iters,
                )
            )
            out.append(_f32_tensor(f"{dst}.mlp.experts.{e}.gate_up_proj.bias", gate_up_bias[e]))
            out.append(
                _pq_tensor(
                    f"{dst}.mlp.experts.{e}.down_proj",
                    np.ascontiguousarray(down[e].T),
                    16,
                    input_importance=imp_for(f"{pre}.mlp.experts.down_proj"),
                    qat_iters=qat_iters,
                )
            )
            out.append(_f32_tensor(f"{dst}.mlp.experts.{e}.down_proj.bias", down_bias[e]))
    leftovers = set(tensors) - handled
    if leftovers:
        raise ValueError(
            f"unhandled tensors (exporter assignment missing): {sorted(leftovers)[:10]}"
        )
    return out


def export_pint(
    source_dir: str | Path,
    out_path: str | Path,
    *,
    embed_mode: str = "q8",
    attn_mode: str = "pq16",
    tokenizer_json: dict | None = None,
    qat_importance_path: str | Path | None = None,
    qat_iters: int = 8,
) -> dict:
    source_dir = Path(source_dir)
    out_path = Path(out_path)
    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tensors = _load_float_tensors(source_dir)
    qat_importance: dict[str, np.ndarray] | None = None
    qat_sha = None
    if qat_importance_path is not None:
        import hashlib

        raw = Path(qat_importance_path).read_bytes()
        qat_sha = hashlib.sha256(raw).hexdigest()
        with np.load(Path(qat_importance_path), allow_pickle=False) as data:
            qat_importance = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    converted = convert_tensors(
        tensors,
        embed_mode=embed_mode,
        attn_mode=attn_mode,
        config=config,
        qat_importance=qat_importance,
        qat_iters=qat_iters,
    )
    if tokenizer_json is None:
        tok_path = source_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(
                "tokenizer.json not found in source dir; a chat-capable .pint embeds TOK1 "
                "(pass tokenizer_json={} explicitly only for a bench-only file)"
            )
        tokenizer_json = json.loads(tok_path.read_text(encoding="utf-8"))
    tok_bytes = build_tok1(tokenizer_json) if tokenizer_json else b""

    manifest: dict = {
        "format": "pint",
        "version": VERSION,
        "source_dir": str(source_dir),
        "embed_mode": embed_mode,
        "attn_mode": attn_mode,
        "qat": (
            {"enabled": True, "importance_sha256": qat_sha, "iters": qat_iters}
            if qat_importance is not None
            else {"enabled": False}
        ),
        "config": config,
        "tensors": [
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
            for t in converted
        ],
    }
    total_params = sum(t.rows * t.cols for t in converted)
    total_bytes = sum(len(t.data) + len(t.aux) + len(t.scale) for t in converted)
    manifest["whole_model_bpw_measured"] = (
        total_bytes * 8.0 / total_params if total_params else None
    )
    manifest["total_tensor_bytes"] = total_bytes
    manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")

    n = len(converted)
    dir_off = HEADER_LEN
    dir_len = n * DIR_ENTRY_LEN
    names_blob = bytearray()
    name_offsets = []
    for t in converted:
        name_offsets.append(len(names_blob))
        names_blob.extend(t.name.encode("utf-8"))
    mut = dir_off + dir_len + len(names_blob)
    # layout blobs sequentially, aligned
    blobs: list[
        tuple[int, int, int, int, int, int]
    ] = []  # data_off,len aux_off,len scale_off,len (absolute, filled later)
    cursor = _align(mut)
    for t in converted:
        cursor = _align(cursor)
        d_off = cursor
        cursor += len(t.data)
        cursor = _align(cursor)
        a_off = cursor if t.aux else 0
        cursor += len(t.aux)
        cursor = _align(cursor)
        s_off = cursor if t.scale else 0
        cursor += len(t.scale)
        blobs.append((d_off, len(t.data), a_off, len(t.aux), s_off, len(t.scale)))
    if tok_bytes:
        tok_off = _align(cursor)
        cursor = tok_off + len(tok_bytes)
    else:
        tok_off = 0  # cursor preserved: manifest must NOT restart at offset 0
    manifest_off = _align(cursor)
    cursor = manifest_off + len(manifest_bytes)
    file_len = cursor

    header = bytearray(HEADER_LEN)
    header[0:8] = MAGIC
    struct.pack_into("<I", header, 8, VERSION)
    struct.pack_into("<I", header, 12, HEADER_LEN)
    struct.pack_into("<I", header, 16, 0)
    struct.pack_into("<I", header, 20, n)
    struct.pack_into("<Q", header, 24, dir_off)
    struct.pack_into("<Q", header, 32, dir_len)
    struct.pack_into("<Q", header, 40, tok_off)
    struct.pack_into("<Q", header, 48, len(tok_bytes))
    struct.pack_into("<Q", header, 56, manifest_off)
    struct.pack_into("<Q", header, 64, len(manifest_bytes))
    struct.pack_into("<Q", header, 72, file_len)
    struct.pack_into("<I", header, 80, int(config["hidden_size"]))
    struct.pack_into("<I", header, 84, int(config["intermediate_size"]))
    struct.pack_into("<I", header, 88, int(config["num_hidden_layers"]))
    struct.pack_into("<I", header, 92, int(config["num_local_experts"]))
    struct.pack_into(
        "<I", header, 96, int(config.get("num_experts_per_tok", config.get("experts_per_token", 4)))
    )
    struct.pack_into("<I", header, 100, int(config["vocab_size"]))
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

    directory = bytearray()
    for t, noff, blob in zip(converted, name_offsets, blobs):
        e = bytearray(DIR_ENTRY_LEN)
        struct.pack_into("<I", e, 0, noff)
        struct.pack_into("<H", e, 4, len(t.name.encode("utf-8")))
        e[6] = t.kind
        struct.pack_into("<H", e, 8, t.sub_dim)
        struct.pack_into("<I", e, 12, t.rows)
        struct.pack_into("<I", e, 16, t.cols)
        struct.pack_into("<Q", e, 24, blob[0])
        struct.pack_into("<Q", e, 32, blob[1])
        struct.pack_into("<Q", e, 40, blob[2])
        struct.pack_into("<Q", e, 48, blob[3])
        struct.pack_into("<Q", e, 56, blob[4])
        struct.pack_into("<Q", e, 64, blob[5])
        directory += e

    out = bytearray(file_len)
    out[0:HEADER_LEN] = (
        header  # manifest fields file/file_bytes intentionally only in the returned dict, not embedded
    )
    out[dir_off : dir_off + dir_len] = directory
    names_at = dir_off + dir_len
    out[names_at : names_at + len(names_blob)] = names_blob
    for t, blob in zip(converted, blobs):
        out[blob[0] : blob[0] + blob[1]] = t.data
        if blob[3]:
            out[blob[2] : blob[2] + blob[3]] = t.aux
        if blob[5]:
            out[blob[4] : blob[4] + blob[5]] = t.scale
    if tok_bytes:
        out[tok_off : tok_off + len(tok_bytes)] = tok_bytes
    out[manifest_off : manifest_off + len(manifest_bytes)] = manifest_bytes
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    # NOTE: manifest dict returned to callers deliberately excludes file/size
    # fields (they cannot be embedded in themselves); use out_path.stat().
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export float safetensors dir to .pint")
    ap.add_argument("source_dir")
    ap.add_argument("out_path")
    ap.add_argument("--embed-mode", default="q8", choices=["q8", "pq32", "pq16", "pq8"])
    ap.add_argument("--attn-mode", default="pq16", choices=["pq16", "q8"])
    ap.add_argument("--qat-importance", default=None)
    ap.add_argument("--qat-iters", type=int, default=8)
    a = ap.parse_args()
    m = export_pint(
        a.source_dir,
        a.out_path,
        embed_mode=a.embed_mode,
        attn_mode=a.attn_mode,
        qat_importance_path=a.qat_importance,
        qat_iters=a.qat_iters,
    )
    print(
        f"wrote {a.out_path}: {Path(a.out_path).stat().st_size} bytes, whole-model BPW {m['whole_model_bpw_measured']:.3f}"
    )
