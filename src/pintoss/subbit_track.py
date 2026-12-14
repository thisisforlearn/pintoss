"""Sub-1-bit (product-VQ) track runner: stream float expert tensors, PQ,
checkpoint each tensor to HF, and resume by tensor-name manifest entries.

Source honesty: the default pintoss source (MXFP4 GGUF / packed MXFP4
safetensors) stores experts as packed MXFP4 blocks, not floats. A float
source must therefore be supplied explicitly (``subbit_source_dir``: a
directory of float safetensors shards, e.g. produced by a local BF16
conversion on a machine with enough disk). With no float source this stage
records a precise skip reason in the HF manifest instead of silently
producing garbage — see ``subbit.dequantize_mxfp4_blocks`` for the packed
primitive a GGUF extractor would use.

Again: expected quality at ~0.35-0.52 expert BPW is poor (published
sub-1-bit/2-BPW results show multi-fold perplexity damage). This track
measures reconstruction error per tensor; it never claims chat quality.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pintoss.config import PintossConfig
from pintoss.progress import ProgressBar
from pintoss.recipes import GPT_OSS_20B_PARAMS
from pintoss.state import CheckpointState, sha256_file
from pintoss.subbit import quantize_tensor, reconstruction_stats


def _safe_name(tensor_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", tensor_name) + ".npz"


def _sub_dim_for(name: str, last_dim: int) -> int | None:
    preferred = 16 if "down_proj" in name else 32
    for d in (preferred, 16, 32, 8):
        if last_dim % d == 0:
            return d
    return None


def run_subbit_track(
    *,
    cfg: PintossConfig,
    workdir: Path,
    state: CheckpointState,
    uploader,
    source_dir: str | Path | None = None,
    qat_importance: dict | None = None,
) -> dict:
    src = Path(source_dir or cfg.subbit_source_dir or "")
    manifest_path = workdir / "subbit-manifest.json"
    if not cfg.subbit_source_dir and source_dir is None:
        reason = (
            "skipped: no float safetensors source configured (subbit_source_dir). "
            "Default MXFP4 sources are packed; PQ-ing them needs an MXFP4-block "
            "extractor (primitive: pintoss.subbit.dequantize_mxfp4_blocks). "
            "Set subbit_source_dir to a dir of float shards to run this track."
        )
        manifest = {"status": "skipped", "reason": reason, "tensors": {}}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        uploader.upload_file(manifest_path, "ckpt/subbit-08/subbit-manifest.json", state=state)
        return {"status": "skipped", "reason": reason}
    if not src.is_dir():
        raise FileNotFoundError(f"subbit_source_dir does not exist: {src}")

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required for the subbit track: pip install 'pintoss[kaggle]'"
        ) from exc

    out_dir = workdir / "subbit"
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards in {src}")

    # fake-array probe: collect expert tensor names first (cheap headers)
    jobs: list[tuple[Path, str, tuple[int, ...], int]] = []  # shard, name, shape, last_dim
    for shard in shards:
        with safe_open(str(shard), framework="numpy") as handle:
            for key in handle.keys():
                if "experts" not in key:
                    continue
                shape = handle.get_slice(key).get_shape()
                if len(shape) < 2:
                    continue
                jobs.append((shard, key, tuple(shape), int(shape[-1])))

    bar = ProgressBar(len(jobs) or 1, "subbit tensors")
    manifest: dict = {"status": "running", "tensors": {}}
    total_params = 0
    total_bytes = 0
    for i, (shard, key, shape, last_dim) in enumerate(jobs, start=1):
        bar.update(i)
        rel_name = f"subbit/{_safe_name(key)}"
        out_file = workdir / rel_name
        if (
            state.tensor_done(rel_name)
            and out_file.is_file()
            and sha256_file(out_file) == state.tensors[rel_name]["sha256"]
        ):
            rec = state.tensors[rel_name]
            manifest["tensors"][key] = rec
            total_params += int(rec.get("params", 0))
            total_bytes += int(rec.get("bytes", 0))
            continue
        sub_dim = _sub_dim_for(key, last_dim)
        if sub_dim is None:
            manifest["tensors"][key] = {
                "status": "skipped",
                "reason": f"last_dim {last_dim} not divisible by 8/16/32",
            }
            continue
        with safe_open(str(shard), framework="numpy") as handle:
            array = handle.get_tensor(key)
        if array.dtype == "uint8":
            manifest["tensors"][key] = {
                "status": "skipped",
                "reason": "packed uint8 (MXFP4) tensor; float source required",
            }
            continue
        sub_dim_used = sub_dim
        _imp = qat_importance.get(key) if qat_importance else None
        if _imp is not None:
            from pintoss.qat import quantize_tensor_qat

            q = quantize_tensor_qat(array, sub_dim_used, _imp, n_iter=cfg.qat_iters)
        else:
            q = quantize_tensor(array, sub_dim=sub_dim_used)
        from pintoss.subbit import dequantize_tensor, save_quantized

        # stats must describe the SAVED artifact: rowscale persists as fp16
        q.rowscale = q.rowscale.astype("float16").astype("float32")
        save_quantized(q, out_file)
        stats = reconstruction_stats(array, dequantize_tensor(q))
        digest = sha256_file(out_file)
        nbytes = out_file.stat().st_size
        nparams = int(q.n_params)
        state.mark_tensor_done(rel_name, sha256=digest, n_bytes=nbytes, bpw=q.effective_bpw())
        with state.lock:
            state.tensors[rel_name]["params"] = nparams
            state.tensors[rel_name]["stats"] = stats
        manifest["tensors"][key] = {
            "status": "done",
            "file": rel_name,
            "bpw": q.effective_bpw(),
            "stats": stats,
            "params": nparams,
            "bytes": nbytes,
        }
        total_params += nparams
        total_bytes += nbytes
        uploader.upload_file(out_file, f"ckpt/subbit-08/{out_file.name}", state=state)
        if i % 16 == 0:  # periodic manifest flush (hourly thread also does this)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            state.save(workdir / "state.json")
    bar.finish()

    # Coverage: expert BPW may be extrapolated to ALL expert params only at
    # 100% tensor coverage. Anything less is reported partial with NO
    # projected whole-model BPW (a done-subset average is not a model).
    done_count = sum(1 for v in manifest["tensors"].values() if v.get("status") == "done")
    expected_count = len(jobs)
    coverage = (done_count / expected_count) if expected_count else 0.0
    full_coverage = expected_count > 0 and done_count == expected_count
    expert_bpw = (total_bytes * 8.0 / total_params) if total_params else None
    rest_params = GPT_OSS_20B_PARAMS["total"] - GPT_OSS_20B_PARAMS["moe_expert"]
    projected = None
    if expert_bpw is not None and full_coverage:
        projected = (
            GPT_OSS_20B_PARAMS["moe_expert"] * expert_bpw + rest_params * 2.625
        ) / GPT_OSS_20B_PARAMS["total"]
    status = "done" if full_coverage else "partial"
    manifest.update(
        {
            "status": status,
            "reason": ""
            if full_coverage
            else f"coverage {done_count}/{expected_count} expert tensors done; projected BPW withheld",
            "coverage": coverage,
            "expert_params": total_params,
            "expert_bpw_measured": expert_bpw if full_coverage else None,
            "expert_bpw_done_subset_only": expert_bpw,
            "projected_whole_model_bpw_rest_q2k": projected,
            "note": "Experimental PQ checkpoint. Quality NOT gate-tested for chat (no llama.cpp runner for this format); reconstruction stats only.",
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    uploader.upload_file(manifest_path, "ckpt/subbit-08/subbit-manifest.json", state=state)
    return manifest
