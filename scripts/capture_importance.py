"""Capture activation importance + pooled Grams from gpt-oss-20b on Kaggle GPUs.

Loads the HF MXFP4 model with a manual layer split across available CUDA
GPUs (both T4s when present), runs calibration text through it, and records
per-linear input statistics via forward pre-hooks:
  importance.npz : HF tensor name -> per-input-channel mean-square (float32)
  grams.npz      : pooled Gram matrices per layer-stage (qkv_in/o_in/gu_in)
  capture-manifest.json

Deliberate v1 limitation: down_proj input lives inside the fused expert
kernel (no nn.Linear to hook), so down_proj importance falls back to uniform
with a recorded note — never silently faked. Per-expert Grams are excluded
by design (25 GB); pooled per-layer Grams feed the feedback quantizer.

Requires: torch + transformers (preinstalled on Kaggle). CPU-only runs work
but are very slow (intended for GPU capture).

Copyright © 2026 Vaibhav · GPL-3.0-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Capture activation importance/Gram stats from gpt-oss-20b"
    )
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--text-file", action="append", default=[], help="calibration text file(s), repeatable"
    )
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "capture requires torch + transformers (preinstalled on Kaggle)"
        ) from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    n_gpu = torch.cuda.device_count()
    n_layer = 24
    if n_gpu >= 2:
        half = (n_layer + 1) // 2
        dmap = {
            "model.embed_tokens": "cuda:0",
            "model.norm": "cuda:1",
            "lm_head": "cuda:1",
        }
        for i in range(n_layer):
            dmap[f"model.layers.{i}"] = "cuda:0" if i < half else "cuda:1"
        print(
            f"[capture] manual layer split across {n_gpu} GPUs: layers 0-{half - 1} -> cuda:0, {half}-23 -> cuda:1"
        )
    elif n_gpu == 1:
        dmap = {"": "cuda:0"}
        print("[capture] single GPU")
    else:
        dmap = {"": "cpu"}
        print("[capture] WARNING: no CUDA GPU found, CPU capture will be very slow")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager", device_map=dmap
    ).eval()

    # warn (don't die) if experts materialized as dense bf16: memory math changes
    dense = []
    for name, p in model.named_parameters():
        if "experts.gate_up_proj" in name or "experts.down_proj" in name:
            if p.dtype in (torch.bfloat16, torch.float16) and p.data.element_size() > 1:
                dense.append(name)
            break
    if dense:
        print(
            f"[capture] WARNING: expert params look dense-dequantized ({dense[0]}...); capture may be slow/OOM"
        )

    # accumulators: key -> [sum_sq (D,), count]
    stats: dict[str, list] = {}
    grams: dict[str, object] = {}

    def acc(key: str, x, gram_key: str | None = None):
        x = x.detach().float().reshape(-1, x.shape[-1])
        if gram_key is not None:
            g = x.T @ x
            if gram_key in grams:
                grams[gram_key] += g.cpu().double()
            else:
                grams[gram_key] = g.cpu().double()
        s = stats.setdefault(key, [torch.zeros(x.shape[1], dtype=torch.float64), 0])
        s[0] += (x.double() ** 2).sum(dim=0).cpu()
        s[1] += int(x.shape[0])

    hooks = []
    layers = model.model.layers
    for i, layer in enumerate(layers):

        def make_pre(key, gkey):
            def pre(_mod, inp):
                acc(key, inp[0], gkey)
                return None

            return pre

        hooks.append(
            layer.self_attn.q_proj.register_forward_pre_hook(
                make_pre(f"L{i}.qkv_in", f"L{i}.qkv_in")
            )
        )
        hooks.append(
            layer.self_attn.o_proj.register_forward_pre_hook(make_pre(f"L{i}.o_in", f"L{i}.o_in"))
        )
        hooks.append(layer.mlp.register_forward_pre_hook(make_pre(f"L{i}.gu_in", f"L{i}.gu_in")))
    try:
        hooks.append(
            model.lm_head.register_forward_pre_hook(
                lambda _m, inp: acc("lm_head_in", inp[0]) or None
            )
        )
    except Exception as exc:
        print(f"[capture] lm_head hook unavailable: {exc}")

    # tokenize calibration texts into seq_len chunks
    chunks: list[list[int]] = []
    total = 0
    for tf in args.text_file:
        text = Path(tf).read_text(encoding="utf-8", errors="replace")
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for s in range(0, len(ids) - args.seq_len + 1, args.seq_len):
            chunks.append(ids[s : s + args.seq_len])
            total += args.seq_len
            if total >= args.max_tokens:
                break
        if total >= args.max_tokens:
            break
    if not chunks:
        raise RuntimeError("no calibration chunks produced (check --text-file contents/tokenizer)")
    print(f"[capture] running {len(chunks)} chunks x {args.seq_len} tokens (cap {args.max_tokens})")
    dev = next(model.parameters()).device
    with torch.no_grad():
        for ci, chunk in enumerate(chunks):
            batch = torch.tensor([chunk], device=dev)
            model(input_ids=batch, use_cache=False)
            if (ci + 1) % 16 == 0:
                print(f"[capture] {ci + 1}/{len(chunks)} chunks")
    for h in hooks:
        h.remove()

    importance: dict[str, object] = {}
    manifest = {
        "model": args.model,
        "gpus": n_gpu,
        "chunks": len(chunks),
        "seq_len": args.seq_len,
        "notes": [],
    }
    for i in range(n_layer):
        for stage, targets in [
            (
                "qkv_in",
                [
                    f"model.layers.{i}.self_attn.q_proj.weight",
                    f"model.layers.{i}.self_attn.k_proj.weight",
                    f"model.layers.{i}.self_attn.v_proj.weight",
                ],
            ),
            ("o_in", [f"model.layers.{i}.self_attn.o_proj.weight"]),
            ("gu_in", [f"model.layers.{i}.mlp.experts.gate_up_proj"]),
        ]:
            key = f"L{i}.{stage}"
            if key in stats:
                sumsq, n = stats[key]
                ms = (sumsq / max(n, 1)).float().numpy()
                for tname in targets:
                    importance[tname] = ms
        # down_proj: no hookable input in fused expert kernel (v1 limitation)
        importance[f"model.layers.{i}.mlp.experts.down_proj"] = None  # filled uniform below
    manifest["notes"].append(
        "down_proj importance: uniform fallback (fused expert kernel input not hookable in v1)"
    )
    inter = int(model.config.intermediate_size)
    for i in range(n_layer):
        key = f"model.layers.{i}.mlp.experts.down_proj"
        if importance.get(key) is None:
            importance[key] = __import__("numpy").ones(inter, dtype="float32")
    if "lm_head_in" in stats:
        sumsq, n = stats["lm_head_in"]
        importance["lm_head.weight"] = (sumsq / max(n, 1)).float().numpy()
    import numpy as np

    np.savez(out_dir / "importance.npz", **importance)
    if grams:
        np.savez_compressed(
            out_dir / "grams.npz",
            **{k: v.float().numpy() for k, v in grams.items()},
        )
    (out_dir / "capture-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[capture] wrote {out_dir / 'importance.npz'} ({len(importance)} tensors) and grams ({len(grams)} matrices)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
