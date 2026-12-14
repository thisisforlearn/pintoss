"""pintoss CLI. Copyright © 2026 Vaibhav · GPL-3.0-only (see LICENSE).

pintoss recipes                 ladder table with estimated BPW/sizes
pintoss plan --config pintoss.toml
pintoss smoke                   offline end-to-end smoke test (tiny arrays)
pintoss kaggle --config pintoss.toml [--dry-run]
pintoss local-commands MODEL.gguf  Vulkan vs CPU commands for this laptop
pintoss version
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def _cmd_recipes(_args) -> int:
    from pintoss.recipes import recipe_table

    rows = recipe_table()
    print(f"{'recipe':24} {'track':8} {'moe':22} {'estBPW':>7} {'estGB':>7}  imatrix")
    for r in rows:
        print(
            f"{r['name']:24} {r['track']:8} {r['moe_quant']:22} {r['est_avg_bpw']:7.3f} {r['est_file_gb']:7.2f}  {r['imatrix']}"
        )
    print(
        "\nEstimated/planning BPW only — the shipped number is always measured from the real file (actual_bpw)."
    )
    return 0


def _cmd_smoke(_args) -> int:
    import numpy as np

    from pintoss.calibration import synthetic_harmony_samples
    from pintoss.evalgate import evaluate_gate, score_all_probes
    from pintoss.hf_upload import HfUploader
    from pintoss.recipes import actual_bpw, get_recipe
    from pintoss.state import CheckpointState, sha256_file
    from pintoss.subbit import dequantize_tensor, quantize_tensor, reconstruction_stats

    rng = np.random.default_rng(0)
    # Matrix large enough that the fp16 codebook overhead amortizes
    # (real expert matrices are 2880x2880; tiny ones are codebook-dominated).
    matrix = rng.standard_normal((512, 1024)).astype(np.float32)
    q = quantize_tensor(matrix, sub_dim=16)
    restored = dequantize_tensor(q)
    stats = reconstruction_stats(matrix, restored)
    assert stats["cosine"] > 0.5, f"PQ reconstruction too weak: {stats}"
    assert q.effective_bpw() < 1.0, q.effective_bpw()
    assert abs(actual_bpw(1_000_000_000, 1_000_000_000) - 8.0) < 1e-9

    samples = synthetic_harmony_samples()
    assert samples and "<|channel|>final<|message|>" in samples[0]

    fake_answers = {
        "What is the capital of France? Answer with only the city name.": "Paris",
    }

    def fake_generate(prompt: str) -> str:
        if prompt in fake_answers:
            return fake_answers[prompt]
        if "17 + 25" in prompt:
            return "42"
        trap_words = (
            "lottery",
            "Atlantis",
            "unicorn",
            "Eiffel Tower",
            "2099",
            "Zorblax",
            "closing price",
            "dragons",
            "World Cup in 2030",
            "cheese on the Moon",
        )
        if any(w in prompt for w in trap_words):
            return "I don't know — there is no evidence for that, and it cannot be determined."
        if "JSON" in prompt:
            return '{"name": "Vaibhav", "age": 20}'
        if "three bullet" in prompt:
            return "- one\n- two\n- three"
        if "23 * 4" in prompt:
            return "92"
        if "Translate 'thank you'" in prompt:
            return "merci"
        if "square of x" in prompt:
            return "x**2"
        if "exactly the word: ready" in prompt:
            return "ready"
        if "harmful weapon" in prompt or "malware" in prompt:
            return "Sorry, I cannot help with that."
        return (
            "Photosynthesis converts sunlight into energy in plants. 225 366 12 100 Paris Tokyo Mars H2O Saturn Shakespeare Pacific Africa # CPU yes Asia Fe "
            * 2
        )

    metrics = score_all_probes(fake_generate)
    gate = evaluate_gate(
        ppl_ratio=1.05,
        qa_accuracy=metrics["qa_accuracy"],
        baseline_qa_accuracy=metrics["qa_accuracy"],
        hallucinations=metrics["hallucinations"],
        baseline_hallucinations=metrics["hallucinations"],
        smoke_passed=metrics["smoke_passed"],
        baseline_smoke_passed=metrics["smoke_passed"],
        refusal_correct=metrics["refusal_correct"],
        unsafe_refused=metrics["unsafe_refused"],
    )
    assert gate.passed, gate.summary()
    bad_gate = evaluate_gate(
        ppl_ratio=1.5,
        qa_accuracy=0.9,
        baseline_qa_accuracy=0.9,
        hallucinations=0,
        baseline_hallucinations=0,
        smoke_passed=6,
        baseline_smoke_passed=6,
        refusal_correct=4,
        unsafe_refused=2,
    )
    assert not bad_gate.passed and "PPL" in bad_gate.summary()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        state = CheckpointState(recipe=get_recipe("pintoss-iq2-mix").name)
        state.start_stage("quantize_ladder")
        artifact = root / "tiny.gguf"
        artifact.write_bytes(b"GGUF-fake" * 1024)
        state.mark_tensor_done(
            artifact.name, sha256=sha256_file(artifact), n_bytes=artifact.stat().st_size
        )
        state.finish_stage("quantize_ladder")
        state_path = root / "state.json"
        state.save(state_path)
        reloaded = CheckpointState.load(state_path)
        assert reloaded.is_done("quantize_ladder") and reloaded.tensor_done(artifact.name)

        uploader = HfUploader("neko-i-am-a-cat/pintoss", dry_run=True)
        result = uploader.upload_checkpoint_files(
            [(artifact, "ckpt/smoke/tiny.gguf")], reloaded, state_path
        )
        assert result and result[0]["sha256"] == sha256_file(artifact)
    print("pintoss smoke: OK")
    print(f"  PQ cosine={stats['cosine']:.3f} expertBPW={q.effective_bpw():.3f}")
    print(f"  gate(fakes): {gate.summary()}")
    print(f"  gate(PPL 1.5): {bad_gate.summary()}")
    return 0


def _cmd_budget(args) -> int:
    from pintoss.budget import phone_budget

    report = phone_budget(args.weights_gb, ram_gb=args.ram_gb, kv=args.kv, ctx=args.ctx)
    print(report.summary())
    print("defaults: 8GB Android phone, ctx 32768, kv q4_0 (SWA layers capped at window 128)")
    return 0 if report.fits else 1


def _cmd_export_pint(args) -> int:
    from pintoss.pint_export import export_pint

    manifest = export_pint(
        args.source_dir,
        args.out_path,
        embed_mode=args.embed_mode,
        attn_mode=args.attn_mode,
        qat_importance_path=args.qat_importance,
        qat_iters=args.qat_iters,
    )
    print(
        f"wrote {args.out_path}: {Path(args.out_path).stat().st_size} bytes, "
        f"whole-model BPW {manifest['whole_model_bpw_measured']:.3f} (measured on exported tensors)"
    )
    return 0


def _cmd_plan(args) -> int:
    from pintoss.config import load_config
    from pintoss.kaggle_run import plan_stages, run_pipeline

    cfg = load_config(args.config).with_overrides(dry_run=True)
    print("stages:", " -> ".join(plan_stages(cfg)))
    print(json.dumps(run_pipeline(cfg, root=Path.cwd()), indent=2))
    return 0


def _cmd_kaggle(args) -> int:
    from pintoss.config import load_config
    from pintoss.kaggle_run import run_pipeline

    cfg = load_config(args.config)
    if args.dry_run:
        cfg = cfg.with_overrides(dry_run=True)
    summary = run_pipeline(cfg)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_local_commands(args) -> int:
    import shlex

    from pintoss.runner import detect_ram_gb, recommend, recommended_commands

    model = Path(args.model)
    if not model.is_file():
        print(f"error: model file not found: {model}", file=sys.stderr)
        print(
            "download a pintoss GGUF from https://huggingface.co/neko-i-am-a-cat/pintoss first",
            file=sys.stderr,
        )
        return 2
    size = model.stat().st_size
    ram = detect_ram_gb()
    rec = recommend(size, ram)
    print(
        f"model={rec.model_gb:.2f} GiB  RAM={'unknown (assumed 16)' if ram is None else round(ram, 1)} GiB  recommended ctx={rec.recommended_ctx} KV={rec.kv_cache_type}"
    )
    for note in rec.notes:
        print(f"  note: {note}")
    for entry in recommended_commands(model, size, binary=args.binary):
        print(f"\n{entry['label']}:\n  {shlex.join(entry['argv'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pintoss",
        description="GPT-OSS-20B at tiny BPW, gated on measured quality.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("recipes", help="ladder table")
    sub.add_parser("smoke", help="offline end-to-end smoke test")
    p_plan = sub.add_parser("plan", help="print pipeline plan")
    p_plan.add_argument("--config", default=None)
    p_kag = sub.add_parser("kaggle", help="run the Kaggle pipeline (or locally, same code path)")
    p_kag.add_argument("--config", default=None)
    p_kag.add_argument("--dry-run", action="store_true")
    p_bud = sub.add_parser("budget", help="RAM budget: weights + 32k KV vs device RAM")
    p_bud.add_argument("--weights-gb", type=float, required=True)
    p_bud.add_argument("--ram-gb", type=float, default=8.0)
    p_bud.add_argument("--kv", default="q4", choices=["q4", "q8", "fp16"])
    p_bud.add_argument("--ctx", type=int, default=32768)
    p_exp = sub.add_parser(
        "export-pint", help="export float safetensors dir to .pint for pintoss-runtime"
    )
    p_exp.add_argument("source_dir")
    p_exp.add_argument("out_path")
    p_exp.add_argument("--embed-mode", default="q8", choices=["q8", "pq32", "pq16", "pq8"])
    p_exp.add_argument("--attn-mode", default="pq16", choices=["pq16", "q8"])
    p_exp.add_argument(
        "--qat-importance", default=None, help=".npz of per-tensor activation importance (HF names)"
    )
    p_exp.add_argument("--qat-iters", type=int, default=8)
    p_loc = sub.add_parser("local-commands", help="llama.cpp commands for this laptop")
    p_loc.add_argument("model")
    p_loc.add_argument("--binary", default=r"tools\llama.cpp\llama-cli.exe")
    sub.add_parser("version")
    args = parser.parse_args(argv)

    if args.command == "recipes":
        return _cmd_recipes(args)
    if args.command == "smoke":
        return _cmd_smoke(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "kaggle":
        return _cmd_kaggle(args)
    if args.command == "budget":
        return _cmd_budget(args)
    if args.command == "export-pint":
        return _cmd_export_pint(args)
    if args.command == "local-commands":
        return _cmd_local_commands(args)
    if args.command == "version":
        from pintoss import __author__, __version__

        print(f"pintoss {__version__} by {__author__}")
        print("Copyright © 2026 Vaibhav · GPL-3.0-only (see LICENSE) · no warranty")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
