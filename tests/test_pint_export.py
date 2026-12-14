import importlib.util
import struct
from pathlib import Path

from pintoss.budget import kv_bytes_at_ctx, kv_token_bytes, phone_budget
from pintoss.pint_export import KIND_PQ, KIND_Q8, export_pint

ROOT = Path(__file__).resolve().parent.parent


def _load_make_tiny():
    spec = importlib.util.spec_from_file_location(
        "make_tiny_pint", ROOT / "scripts" / "make_tiny_pint.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_tiny_pint(tmp_path):
    mod = _load_make_tiny()
    src = mod.build_tiny_source(tmp_path / "src")
    out = tmp_path / "tiny.pint"
    manifest = export_pint(src, out, embed_mode="q8")
    data = out.read_bytes()
    assert data[:8] == b"PINTOSS\0"
    hidden, inter, layers = struct.unpack_from("<III", data, 80)
    assert (hidden, inter, layers) == (32, 16, 2)
    assert out.stat().st_size == len(data)
    _assert_pint_parses_independently(data)
    names = {t["name"]: t for t in manifest["tensors"]}
    assert names["embed_tokens"]["kind"] == KIND_Q8
    assert names["lm_head"]["kind"] == KIND_Q8
    assert names["layers.0.mlp.experts.0.gate_up_proj"]["kind"] == KIND_PQ
    assert names["layers.0.mlp.experts.0.gate_up_proj"]["sub_dim"] == 32
    assert names["layers.0.mlp.experts.1.down_proj"]["sub_dim"] == 16
    assert names["layers.1.self_attn.q_proj"]["sub_dim"] == 16
    assert out.stat().st_size > 100_000


def _assert_pint_parses_independently(data: bytes) -> None:
    """Independent struct-level parser (does not trust exporter metadata)."""
    assert data[:8] == b"PINTOSS\0"
    (count,) = struct.unpack_from("<I", data, 20)
    dir_off, dir_len = struct.unpack_from("<QQ", data, 24)
    tok_off, tok_len = struct.unpack_from("<QQ", data, 40)
    man_off, man_len = struct.unpack_from("<QQ", data, 56)
    (file_len,) = struct.unpack_from("<Q", data, 72)
    assert file_len == len(data)
    assert dir_len == count * 80
    names_at = dir_off + dir_len
    for i in range(count):
        e = dir_off + i * 80
        (name_off,) = struct.unpack_from("<I", data, e)
        (name_len,) = struct.unpack_from("<H", data, e + 4)
        kind = data[e + 6]
        (sub_dim,) = struct.unpack_from("<H", data, e + 8)
        rows, cols = struct.unpack_from("<II", data, e + 12)
        d_off, d_len, a_off, a_len, s_off, s_len = struct.unpack_from("<QQQQQQ", data, e + 24)
        assert data[names_at + name_off : names_at + name_off + name_len]  # name nonempty region
        if kind == 0:  # PQ
            assert d_len == rows * (cols // sub_dim), "PQ data len"
            assert a_len == 256 * sub_dim * 2, "PQ codebook must have 256 rows"
            assert s_len == rows * 2, "PQ scales"
        elif kind == 1:  # Q8
            assert d_len == rows * cols and a_len == rows * 4
        else:
            assert kind == 2 and d_len == rows * cols * 4
        for off, ln in ((d_off, d_len), (a_off, a_len), (s_off, s_len)):
            if ln:
                assert off % 64 == 0, f"blob offset {off} not 64B aligned"
                assert off + ln <= len(data)
    # manifest must be valid JSON at its header offset (regression: empty-tokenizer exports overwrote it)
    manifest = __import__("json").loads(data[man_off : man_off + man_len].decode("utf-8"))
    assert manifest["format"] == "pint"
    if tok_len:
        tok = data[tok_off : tok_off + tok_len]
        assert tok[:4] == b"TOK1"
        vocab, merges = struct.unpack_from("<II", tok, 8)
        offs_at = 32
        (last_off,) = struct.unpack_from("<I", tok, offs_at + vocab * 4)
        keys_at = offs_at + (vocab + 1) * 4 + last_off
        keys = [struct.unpack_from("<Q", tok, keys_at + i * 8)[0] for i in range(merges)]
        assert keys == sorted(keys) and len(set(keys)) == len(keys)


def test_no_tokenizer_export_does_not_corrupt_header(tmp_path):
    mod = _load_make_tiny()
    src = mod.build_tiny_source(tmp_path / "src2")
    out = tmp_path / "notok.pint"
    export_pint(src, out, embed_mode="q8", tokenizer_json={})
    data = out.read_bytes()
    assert data[:8] == b"PINTOSS\0", "no-tokenizer export overwrote the header (blocker regression)"
    _assert_pint_parses_independently(data)


def test_kv_math_matches_design():
    assert kv_token_bytes("fp16") == 2048
    assert kv_token_bytes("q8") == 1088
    assert kv_token_bytes("q4") == 576
    # 12 sliding layers capped at 128 + 12 full layers at 32768 (q4)
    expected = 12 * 128 * 576 + 12 * 32768 * 576
    assert kv_bytes_at_ctx(32768, "q4") == expected


def test_phone_budget_fits_8gb():
    ok = phone_budget(2.3, ram_gb=8.0, kv="q4", ctx=32768)
    assert ok.fits, ok.summary()
    big = phone_budget(7.0, ram_gb=8.0, kv="q4", ctx=32768)
    assert not big.fits
    laptop = phone_budget(7.0, ram_gb=16.0, kv="q8", ctx=32768)
    assert laptop.fits


def test_budget_rejects_invalid_inputs():
    import pytest as _pytest

    with _pytest.raises(ValueError):
        phone_budget(float("inf"))
    with _pytest.raises(ValueError):
        phone_budget(float("nan"))
    with _pytest.raises(ValueError):
        phone_budget(2.0, ctx=0)
    with _pytest.raises(ValueError):
        phone_budget(2.0, ram_gb=float("inf"))


def test_bf16_shard_exports_via_torch_path(tmp_path):
    torch = __import__("pytest").importorskip("torch")
    from safetensors.torch import save_file as torch_save

    mod = _load_make_tiny()
    src = mod.build_tiny_source(tmp_path / "srcbf")
    # rewrite the shard as BF16 torch tensors
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(src / "model.safetensors"), framework="numpy") as h:
        for k in h.keys():
            tensors[k] = torch.from_numpy(h.get_tensor(k)).to(torch.bfloat16)
    torch_save(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})
    out = tmp_path / "bf16.pint"
    export_pint(src, out, embed_mode="q8", attn_mode="q8")
    data = out.read_bytes()
    assert data[:8] == b"PINTOSS\0"
    _assert_pint_parses_independently(data)


def test_checked_in_tiny_fixture_exists():
    fixture = ROOT / "tests" / "fixtures" / "tiny.pint"
    assert fixture.is_file(), "run: python scripts/make_tiny_pint.py"
    data = fixture.read_bytes()
    assert data[:8] == b"PINTOSS\0"
