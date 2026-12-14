import numpy as np
import pytest

from pintoss import llama_cpp
from pintoss.config import PintossConfig
from pintoss.kaggle_run import detect_gpu_count, plan_stages
from pintoss.qat import (
    gram_from_activations,
    importance_from_activations,
    quantize_tensor_qat,
    refine_row_scales_diag,
    weighted_output_rel_error,
)
from pintoss.subbit import QuantizedTensor, quantize_tensor, validate_importance


def _skewed():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((256, 512)) * 0.05).astype(np.float32)
    a = rng.standard_normal((4096, 512)).astype(np.float32)
    a[:, :32] *= 20  # salient channels
    return w, a


def test_weighted_pq_beats_plain_on_weighted_error():
    w, a = _skewed()
    imp = importance_from_activations(a)
    gram = gram_from_activations(a)
    plain = quantize_tensor(w, sub_dim=16)
    qat = quantize_tensor_qat(w, sub_dim=16, importance=imp, refine_scales=True)

    def err(q):
        qq = QuantizedTensor(
            codes=q.codes,
            codebook=q.codebook,
            rowscale=q.rowscale,
            shape=w.shape,
            sub_dim=q.sub_dim,
        )
        return weighted_output_rel_error(w, qq, gram)

    assert err(qat) < err(plain) * 0.9  # material improvement on the activation-weighted objective


def test_refine_scales_reduces_error():
    w, a = _skewed()
    imp = importance_from_activations(a)
    gram = gram_from_activations(a)
    q = quantize_tensor_qat(w, sub_dim=16, importance=imp, refine_scales=False)
    before = weighted_output_rel_error(w, q, gram)
    refined = refine_row_scales_diag(w, q, imp)
    after = weighted_output_rel_error(w, refined, gram)
    assert after <= before + 1e-9


def test_validate_importance_rejects_bad():
    with pytest.raises(ValueError):
        validate_importance(np.ones(4), 8)
    with pytest.raises(ValueError):
        validate_importance(np.array([1.0, -1.0]), 2)
    with pytest.raises(ValueError):
        validate_importance(np.array([0.0, 0.0]), 2)
    with pytest.raises(ValueError):
        validate_importance(np.array([1.0, np.nan]), 2)


def test_tensor_split_and_gpu_detection():
    assert llama_cpp.tensor_split_for(1) is None
    assert llama_cpp.tensor_split_for(2) == "0.5,0.5"
    assert llama_cpp.tensor_split_for(4) == "0.25,0.25,0.25,0.25"

    def fake_runner(argv):
        assert argv == ["nvidia-smi", "-L"]
        return 0, "GPU 0: Tesla T4\nGPU 1: Tesla T4\n"

    assert detect_gpu_count(fake_runner, PintossConfig()) == 2
    assert detect_gpu_count(fake_runner, PintossConfig(gpu_count=1)) == 1  # explicit wins

    def dead_runner(argv):
        return 1, ""

    assert detect_gpu_count(dead_runner, PintossConfig()) == 1

    cmd = llama_cpp.imatrix_command(
        model="m.gguf", calib_file="c.txt", outfile="i.gguf", tensor_split="0.5,0.5"
    )
    assert "--tensor-split" in cmd and "0.5,0.5" in cmd
    cmd2 = llama_cpp.perplexity_command(model="m.gguf", calib_file="c.txt", tensor_split="0.5,0.5")
    assert "--tensor-split" in cmd2


def test_plan_stages_qat_gating():
    assert "qat_refine" not in plan_stages(PintossConfig())
    assert "qat_refine" in plan_stages(PintossConfig(run_qat=True))


def test_router_correction_recovers_shift():
    from pintoss.qat import apply_router_correction, fit_router_correction

    rng = np.random.default_rng(0)
    n, e = 4096, 32
    teacher = rng.standard_normal((n, e))
    delta_true = rng.standard_normal(e)
    student = 1.7 * (teacher + delta_true[None, :])
    out = fit_router_correction(teacher, student, topk=4)
    assert out["load_tv_after"] < out["load_tv_before"] / 3
    assert out["load_tv_after"] < 0.1
    assert np.corrcoef(out["delta_bias"], -1.7 * delta_true)[0, 1] > 0.85
    assert abs(np.log(out["temperature"] / 1.7)) < 0.15
    assert out["top4_overlap_after"] >= out["top4_overlap_before"]
    w = rng.standard_normal((e, 8)).astype(np.float32)
    b = rng.standard_normal(e).astype(np.float32)
    wc, bc = apply_router_correction(w, b, out["delta_bias"], out["temperature"])
    # corrected logits from folded params match (student+delta)/T on a sample row
    sample = rng.standard_normal(8).astype(np.float32)
    folded = wc @ sample + bc
    manual = student[0] * 0 + (w @ sample + b + out["delta_bias"]) / out["temperature"]
    assert np.allclose(folded, manual, atol=1e-5)


def test_pq_train_torch_if_available():
    torch = __import__("pytest").importorskip("torch")
    del torch
    from pintoss.pq_train import train_pq_tensor
    from pintoss.subbit import quantize_matrix

    rng = np.random.default_rng(1)
    w = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
    x = rng.standard_normal((512, 128)).astype(np.float32)
    q = quantize_matrix(w, sub_dim=16)
    codes, cb, scales, info = train_pq_tensor(
        w, q.codes, q.codebook.astype(np.float32), q.rowscale, x, steps=20, lr=3e-3, device="cpu"
    )
    assert codes.shape == q.codes.shape
    assert np.isfinite(cb).all() and np.isfinite(scales).all()
    assert info["final_loss"] >= 0


def test_exporter_qat_importance(tmp_path):
    import importlib.util
    from pathlib import Path

    from pintoss.pint_export import export_pint

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "make_tiny_pint", root / "scripts" / "make_tiny_pint.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = mod.build_tiny_source(tmp_path / "src")
    imp = {}
    hidden, inter = 32, 16
    for layer in (0, 1):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            n_in = 64 if proj == "o_proj" else hidden  # o_proj input is concatenated heads (2*32)
            v = np.ones(n_in, dtype=np.float32)
            v[:4] = 10.0
            imp[f"model.layers.{layer}.self_attn.{proj}.weight"] = v
        imp[f"model.layers.{layer}.mlp.experts.gate_up_proj"] = np.ones(hidden, dtype=np.float32)
        imp[f"model.layers.{layer}.mlp.experts.down_proj"] = np.ones(inter, dtype=np.float32)
    imp_path = tmp_path / "importance.npz"
    np.savez(imp_path, **imp)
    out = tmp_path / "qat.pint"
    manifest = export_pint(src, out, embed_mode="q8", qat_importance_path=imp_path, qat_iters=4)
    assert manifest["qat"]["enabled"] is True
    assert manifest["qat"]["importance_sha256"]
    assert out.read_bytes()[:8] == b"PINTOSS\0"
    # missing key must fail loudly
    bad = dict(imp)
    del bad["model.layers.0.mlp.experts.gate_up_proj"]
    bad_path = tmp_path / "bad.npz"
    np.savez(bad_path, **bad)
    with pytest.raises(ValueError, match="missing|importance"):
        export_pint(src, tmp_path / "bad.pint", qat_importance_path=bad_path)
