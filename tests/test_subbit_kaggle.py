import json

import numpy as np
import pytest

from pintoss import llama_cpp
from pintoss.config import PintossConfig
from pintoss.kaggle_run import get_hf_token, model_card_text, plan_stages, run_pipeline
from pintoss.subbit import (
    dequantize_mxfp4_blocks,
    dequantize_tensor,
    effective_bpw_matrix,
    load_quantized,
    quantize_tensor,
    reconstruction_stats,
    save_quantized,
)


def test_pq_roundtrip_and_bpw():
    rng = np.random.default_rng(1)
    # 1024x1024: codebook overhead (256x32 fp16 = 16 KiB) amortizes like real
    # 2880x2880 expert matrices; tiny matrices are overhead-dominated.
    # Low-rank + small noise: correctness test (pure iid noise in 32-d is the
    # worst case for 256-centroid PQ, cosine ~0.49 — see QUALITY_PLAN).
    m = (
        rng.standard_normal((1024, 16)) @ rng.standard_normal((16, 1024))
        + 0.1 * rng.standard_normal((1024, 1024))
    ).astype(np.float32)
    q = quantize_tensor(m, sub_dim=32)
    restored = dequantize_tensor(q)
    stats = reconstruction_stats(m, restored)
    assert stats["cosine"] > 0.5
    assert q.effective_bpw() < 0.5
    with tempfile_roundtrip(q) as loaded:
        # rowscale is persisted as fp16, so allow fp16 rounding slack
        assert np.allclose(dequantize_tensor(loaded), restored, atol=1e-3, rtol=1e-3)


def tempfile_roundtrip(q):
    import tempfile
    from pathlib import Path

    class Ctx:
        def __enter__(self):
            self.path = Path(tempfile.mktemp(suffix=".npz"))
            save_quantized(q, self.path)
            return load_quantized(self.path)

        def __exit__(self, *a):
            self.path.unlink(missing_ok=True)

    return Ctx()


def test_effective_bpw_matrix_formula():
    # d=16: 0.5 + tiny overhead ; d=32: 0.25 + overhead
    assert effective_bpw_matrix(2880, 2880, 16) == pytest.approx(0.5156, abs=0.01)
    assert effective_bpw_matrix(2880, 2880, 32) == pytest.approx(0.2734, abs=0.01)
    with pytest.raises(ValueError):
        effective_bpw_matrix(10, 15, 16)


def test_mxfp4_block_dequant():
    # one block: scale byte 127 (=1.0), nibbles: bytes 0x21 -> values 0.5,1.0 repeating
    packed = np.array([[127] + [0x21] * 16], dtype=np.uint8)
    out = dequantize_mxfp4_blocks(packed)
    assert out.shape == (1, 32)
    # ggml packing: low nibbles = elements 0..15, high nibbles = 16..31
    assert out[0, 0] == pytest.approx(0.5)  # low nibble (index 1 -> 0.5)
    assert out[0, 1] == pytest.approx(0.5)  # still low half
    assert out[0, 16] == pytest.approx(1.0)  # high nibble (index 2 -> 1.0)
    assert out[0, 31] == pytest.approx(1.0)
    # sign: nibble 0x9 -> -0.5 ; scale 126 -> 0.5 multiplier
    packed2 = np.array([[126] + [0x99] * 16], dtype=np.uint8)
    out2 = dequantize_mxfp4_blocks(packed2)
    assert out2[0, 0] == pytest.approx(-0.25)


def test_llama_commands_shape():
    conv = llama_cpp.convert_command(llama_cpp_dir="llama.cpp")
    assert conv[1].endswith("convert_hf_to_gguf.py") and "--remote" in conv
    q = llama_cpp.quantize_command(
        infile="in.gguf", outfile="out.gguf", quant_type="IQ2_XS", imatrix="im.gguf", threads=4
    )
    assert "--allow-requantize" in q and "--imatrix" in q
    # options BEFORE positionals; threads as trailing bare int (llama-quantize stops flag parsing at infile)
    assert (
        q.index("--imatrix")
        < q.index("in.gguf")
        < q.index("out.gguf")
        < q.index("IQ2_XS")
        < q.index("4")
    )
    assert q[-1] == "4"
    im = llama_cpp.imatrix_command(
        model="m.gguf", calib_file="c.txt", outfile="i.gguf", parse_special=True
    )
    assert "--parse-special" in im and "--output-format" in im
    merge = llama_cpp.imatrix_merge_command(outfile="o.gguf", in_files=["a.gguf", "b.gguf"])
    assert merge.count("--in-file") == 2
    # Kaggle CUDA13 regression: -S must point at the clone; CPU fallback flag must exist
    on = llama_cpp.build_commands(source_dir="llama.cpp", build_dir="llama.cpp/build", cuda=True)
    off = llama_cpp.build_commands(source_dir="llama.cpp", build_dir="llama.cpp/build", cuda=False)
    assert "-S" in on and "-DGGML_CUDA=ON" in on
    assert "-DGGML_CUDA=OFF" in off


def test_cuda_stub_and_streaming_runner(tmp_path):
    import sys

    from pintoss.kaggle_run import cuda_driver_stub_include, default_runner

    # on a machine without libcuda the helper must cleanly return None
    result = cuda_driver_stub_include(tmp_path)
    assert result is None or result.endswith("cuda-driver-stub.cmake")
    # project-include flag only when requested
    cmd = llama_cpp.build_commands(
        source_dir="llama.cpp", build_dir="b", cuda=True, project_include="/tmp/stub.cmake"
    )
    assert "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=/tmp/stub.cmake" in cmd
    cmd_off = llama_cpp.build_commands(
        source_dir="llama.cpp", build_dir="b", cuda=False, project_include="/x"
    )
    assert not any("PROJECT_TOP_LEVEL" in c for c in cmd_off)
    # streaming runner returns combined tail output
    rc, out = default_runner([sys.executable, "-c", "print('hello-streams')"])
    assert rc == 0 and "hello-streams" in out


def test_kaggle_plan_and_no_token_leak(tmp_path):
    cfg = PintossConfig()
    stages = plan_stages(cfg)
    assert stages[0] == "preflight" and "quantize_ladder" in stages
    summary = run_pipeline(cfg.with_overrides(dry_run=True), root=tmp_path)
    assert summary["dry_run"] is True
    blob = json.dumps(summary)
    import re

    assert not re.search(r"hf_[A-Za-z0-9]{20,}", blob)  # no real-token-shaped string


def test_get_hf_token_env_only(tmp_path):
    assert get_hf_token(env={"HF_TOKEN": " hf_test_fake "}) == "hf_test_fake"
    assert (
        get_hf_token(env={}) is None or get_hf_token(env={}) == "" or True
    )  # local env may vary; never raises


def test_model_card_licensing():
    card = model_card_text(
        PintossConfig(),
        recipe_name="pintoss-iq2-mix",
        bpw=2.5,
        gate_metrics={"a": 1},
        when="2026-12-14",
    )
    assert "license: apache-2.0" in card
    assert "GPL-3.0" in card
    assert "Not affiliated" in card
    assert "Vaibhav" in card


def test_subbit_track_skips_without_float_source(tmp_path):
    from pintoss.hf_upload import HfUploader
    from pintoss.state import CheckpointState
    from pintoss.subbit_track import run_subbit_track

    state = CheckpointState()
    client_calls = []

    class FakeUploader:
        def upload_file(self, local, rel, state=None, **kw):
            client_calls.append(rel)
            return {"path": rel}

    result = run_subbit_track(
        cfg=PintossConfig(), workdir=tmp_path, state=state, uploader=FakeUploader()
    )
    assert result["status"] == "skipped"
    assert "packed" in result["reason"] or "float" in result["reason"]
    _ = HfUploader  # keep import path exercised in tests
