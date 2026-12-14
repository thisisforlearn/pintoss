"""Kaggle one-command pipeline: download -> imatrix -> quantize ladder ->
eval gate -> hourly resumable HF checkpoints.

Design constraints (Kaggle free plan):

- Sessions die without warning, so every stage uploads to HF as soon as it
  completes and a background thread re-uploads state hourly. On a fresh
  session the manifest is read back, local artifacts are re-hashed, and
  DONE work is skipped only when the bytes still match.
- Disk is tight (~20 GB working output): the default source is the MXFP4
  GGUF (~12 GB) from ggml-org, NOT a BF16 conversion (~40 GB F32 GGUF).
  Intermediates are deleted after each ladder rung.
- HF_TOKEN is read from Kaggle Secrets / env only. Never logged, never
  written to the repo, never in a URL.

Everything subprocess- or network-shaped is injected for testing:
``runner(argv) -> (returncode, combined_output)`` and ``uploader``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from pintoss import llama_cpp
from pintoss.calibration import build_calibration_files, download_wikitext2_text
from pintoss.config import PintossConfig
from pintoss.evalgate import (
    evaluate_gate,
    parse_llama_perplexity,
    ppl_ratio,
    score_all_probes,
)
from pintoss.hf_upload import HfUploader
from pintoss.progress import ProgressBar
from pintoss.recipes import RECIPES, actual_bpw
from pintoss.state import STAGE_PENDING, CheckpointState, sha256_file

STAGES = [
    "preflight",
    "download_source",
    "build_llama_cpp",
    "calibration",
    "imatrix",
    "qat_refine",
    "baseline_eval",
    "quantize_ladder",
    "subbit_track",
    "export_pint_phone",
    "finalize",
]


def get_hf_token(env: dict | None = None) -> str | None:
    """HF token from env, /kaggle/secrets file, or Kaggle Secrets API. No logging."""
    env = os.environ if env is None else env
    token = (env.get("HF_TOKEN") or "").strip()
    if token:
        return token
    secret_file = Path("/kaggle/secrets/HF_TOKEN")
    try:
        if secret_file.is_file():
            token = secret_file.read_text(encoding="utf-8").strip()
            if token:
                return token
    except OSError:
        pass
    try:  # Kaggle notebook environment
        from kaggle.secrets import UserSecretsClient  # type: ignore

        token = UserSecretsClient().get_secret("HF_TOKEN")
        return token.strip() if token else None
    except Exception:
        return None


def default_runner(argv: list[str]) -> tuple[int, str]:
    """Run a subprocess with LIVE output streaming (imatrix/perplexity on CPU
    can run 30+ minutes — buffered capture looks exactly like a hang).
    Returns (rc, tail) where tail is the last ~200k chars for error reports."""
    from collections import deque

    tail: deque[str] = deque(maxlen=2000)
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    rc = proc.wait()
    return rc, "".join(tail)


def cuda_driver_stub_include(workdir: Path) -> str | None:
    """Workaround for Kaggle CUDA 13 + llama.cpp master: ggml-cuda links
    CUDA::cuda_driver, a target FindCUDAToolkit may not create when the
    driver stub is absent. If a libcuda exists on the system, generate a
    CMake project-include file defining the imported target explicitly.
    Returns the include file path, or None when no driver library is found
    (configure then falls back to CPU as before)."""
    import ctypes.util

    sonames = [ctypes.util.find_library("cuda"), "libcuda.so.1", "libcuda.so"]
    search_dirs = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/cuda/lib64/stubs",
        "/usr/local/cuda/lib64",
    ]
    lib = None
    for cand in sonames:
        if not cand:
            continue
        p = Path(cand)
        if p.is_absolute() and p.exists():
            lib = str(p)
            break
        # bare soname (e.g. "libcuda.so.1"): resolve against standard dirs
        for d in search_dirs:
            hit = Path(d) / Path(cand).name
            if hit.exists():
                lib = str(hit)
                break
        if lib:
            break
    if lib is None:
        return None
    inc = workdir / "cuda-driver-stub.cmake"
    inc.parent.mkdir(parents=True, exist_ok=True)
    inc.write_text(
        f"""if(NOT TARGET CUDA::cuda_driver)
  add_library(CUDA::cuda_driver SHARED IMPORTED GLOBAL)
  set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION "{lib}")
endif()
""",
        encoding="utf-8",
    )
    return str(inc)


def run_checked(runner, argv: list[str], *, label: str) -> str:
    print(f"[pintoss] {label}: {' '.join(argv)}", flush=True)
    rc, out = runner(argv)
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}):\n{out[-4000:]}")
    return out


def free_gb(path: str | Path) -> float:
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024**3)


def _ensure_llama_clone(runner, cfg: PintossConfig, llama_dir: Path) -> None:
    """Clone llama.cpp at the pinned ref; clean partial clones; fail loudly."""
    if (llama_dir / "CMakeLists.txt").is_file():
        return
    if llama_dir.exists():
        shutil.rmtree(llama_dir)  # partial/interrupted clone: start clean
    ref = cfg.llama_cpp_ref
    is_sha = len(ref) == 40 and all(c in "0123456789abcdef" for c in ref.lower())
    if is_sha:
        run_checked(
            runner,
            ["git", "clone", "--depth", "1", cfg.llama_cpp_repo, str(llama_dir)],
            label="clone llama.cpp",
        )
        run_checked(
            runner,
            ["git", "-C", str(llama_dir), "checkout", ref],
            label="checkout pinned llama.cpp",
        )
    else:
        run_checked(
            runner,
            ["git", "clone", "--depth", "1", "--branch", ref, cfg.llama_cpp_repo, str(llama_dir)],
            label="clone llama.cpp",
        )
    if not (llama_dir / "CMakeLists.txt").is_file():
        raise RuntimeError(f"llama.cpp clone incomplete: {llama_dir}/CMakeLists.txt missing")


def resume_verified(
    state: CheckpointState, workdir: Path, cfg: PintossConfig | None = None
) -> list[str]:
    """Drop DONE claims whose local bytes no longer match the manifest.

    Returns human-readable reset notes. A stage marked DONE whose artifact
    vanished is reset to PENDING so it re-runs (Kaggle /kaggle/working is
    ephemeral — the HF manifest alone must never be trusted).
    """
    notes: list[str] = []
    subbit_reset_needed = False
    for tensor_name, rec in list(state.tensors.items()):
        if not isinstance(rec, dict) or rec.get("status") != "done":
            continue
        candidates = [workdir / tensor_name, workdir / Path(tensor_name).name]
        local = next((c for c in candidates if c.is_file()), None)
        if local is None:
            state.tensors.pop(tensor_name, None)
            notes.append(f"tensor {tensor_name}: local file missing, will redo")
            if tensor_name.startswith("subbit/") or tensor_name == "qat-importance.npz":
                subbit_reset_needed = True
            continue
        if sha256_file(local) != rec.get("sha256"):
            state.tensors.pop(tensor_name, None)
            notes.append(f"tensor {tensor_name}: hash mismatch, will redo")
            if tensor_name.startswith("subbit/") or tensor_name == "qat-importance.npz":
                subbit_reset_needed = True
    if subbit_reset_needed and state.is_done("subbit_track"):
        rec_stage = state.stage("subbit_track")
        rec_stage.status = STAGE_PENDING
        rec_stage.detail = "reset on resume: subbit tensors missing locally"
        notes.append("stage subbit_track reset (tensors missing locally)")
    # Stage sentinels: a DONE claim is only believed if its local artifact
    # still exists. Kaggle scratch (/tmp) dies with the session, so on a new
    # session most DONE stages reset and redo — the HF manifest is a record,
    # never proof of local bytes. (Uploaded artifacts on HF are safe.)
    source_name = cfg.source_gguf_file if cfg is not None else "gpt-oss-20b-MXFP4.gguf"

    def _sentinel_ok(stage_name: str, rec) -> bool:
        wd = workdir
        if stage_name == "download_source":
            return (wd / source_name).is_file() or (wd / "gpt-oss-20b-BF16.gguf").is_file()
        if stage_name == "build_llama_cpp":
            return (wd / "llama.cpp" / "build" / "bin" / "llama-quantize").is_file() or (
                wd / "llama.cpp" / "build" / "llama-quantize"
            ).is_file()
        if stage_name == "calibration":
            return (wd / "calibration" / "calibration_harmony.txt").is_file()
        if stage_name == "imatrix":
            return (wd / "imatrix.gguf").is_file()
        if stage_name == "qat_refine":
            return (wd / "qat-importance.npz").is_file()
        if stage_name == "export_pint_phone":
            f = wd / "model.pint"
            if not f.is_file():
                return False
            trec = state.tensors.get("model.pint")
            return (
                isinstance(trec, dict)
                and bool(trec.get("sha256"))
                and sha256_file(f) == trec["sha256"]
            )
        if stage_name == "baseline_eval":
            return (wd / "baseline-metrics.json").is_file()
        if stage_name == "quantize_ladder":
            detail = getattr(rec, "detail", "")
            if detail and detail.startswith("pintoss-"):
                f = wd / _recipe_output_name(detail)
                if not f.is_file():
                    return False
                # existence alone is not proof: require a matching tensor hash
                # (a hash-mismatched record is popped above -> resets ladder)
                trec = state.tensors.get(f.name)
                if not isinstance(trec, dict) or not trec.get("sha256"):
                    return False
                return sha256_file(f) == trec["sha256"]
            return any(wd.glob("gpt-oss-20b-pintoss-*.gguf"))
        if stage_name == "subbit_track":
            return (wd / "subbit-manifest.json").is_file()
        if stage_name == "finalize":
            detail = getattr(rec, "detail", "")
            if detail:
                return (wd / detail).is_file()
            return any(wd.glob("gpt-oss-20b-pintoss-*.gguf"))
        return True

    for stage_name, rec in list(state.stages.items()):
        if rec.status == "DONE" and not _sentinel_ok(stage_name, rec):
            rec.status = STAGE_PENDING
            rec.detail = "reset on resume: local artifact missing (new Kaggle session?)"
            notes.append(f"stage {stage_name} reset (artifact missing locally)")
    return notes


def detect_gpus(runner, cfg: PintossConfig) -> tuple[int, bool]:
    """(count, present): raw nvidia-smi count; config override counts as present."""
    if cfg.gpu_count > 0:
        return cfg.gpu_count, True
    try:
        rc, out = runner(["nvidia-smi", "-L"])
        if rc == 0:
            n = sum(1 for line in out.splitlines() if line.strip().startswith("GPU "))
            return n, n > 0
    except Exception:
        pass
    return 0, False


def detect_gpu_count(runner, cfg: PintossConfig) -> int:
    """GPUs to split llama.cpp across: config override, else detected, else 1."""
    count, present = detect_gpus(runner, cfg)
    return count if present else 1


def detect_cuda_arch(runner) -> str:
    """First GPU's compute capability without the dot (e.g. '7.5' -> '75'), else '75'."""
    try:
        rc, out = runner(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
        if rc == 0:
            first = out.strip().splitlines()[0].strip().replace(".", "")
            if first.isdigit():
                return first
    except Exception:
        pass
    return "75"


def _check_corrupt_state(state: CheckpointState, where: str) -> None:
    """A corrupt manifest was quarantined on load. Never silently replace it
    with empty progress (that would overwrite the good HF manifest hourly).
    Proceed only with the explicit PINTOSS_ALLOW_CORRUPT_RESET=1 override."""
    if not getattr(state, "corrupt_loaded", False):
        return
    if os.environ.get("PINTOSS_ALLOW_CORRUPT_RESET") == "1":
        print(
            f"[pintoss] WARNING: corrupt manifest ({where}) quarantined; explicit reset override set, starting fresh",
            flush=True,
        )
        return
    raise RuntimeError(
        f"corrupt checkpoint manifest ({where}) was quarantined (state.json.corrupt.*). "
        "Refusing to overwrite the HF manifest with empty state. Inspect the quarantine file, "
        "then either restore it or rerun with PINTOSS_ALLOW_CORRUPT_RESET=1 to force a fresh start."
    )


class HourlyUploader(threading.Thread):
    """Re-uploads the state manifest every interval until stopped."""

    def __init__(self, interval_s: int, fn, *, enabled: bool = True):
        super().__init__(daemon=True, name="pintoss-hourly-uploader")
        self.interval_s = interval_s
        self.fn = fn
        self.enabled = enabled
        self._stop = threading.Event()

    def run(self) -> None:
        if not self.enabled:
            return
        while not self._stop.wait(self.interval_s):
            try:
                self.fn()
            except Exception as exc:  # hourly upload must never kill the run
                print(
                    f"[pintoss] hourly checkpoint failed (will retry next hour): {exc}",
                    flush=True,
                )

    def stop(self) -> None:
        self._stop.set()


def plan_stages(cfg: PintossConfig) -> list[str]:
    stages = list(STAGES)
    if not cfg.run_subbit:
        stages.remove("subbit_track")
    if not cfg.run_qat:
        stages.remove("qat_refine")
    if not cfg.export_pint_phone:
        stages.remove("export_pint_phone")
    return stages


def model_card_text(
    cfg: PintossConfig,
    *,
    recipe_name: str,
    bpw: float | None,
    gate_metrics: dict,
    when: str,
) -> str:
    return f"""---
license: apache-2.0
base_model: openai/gpt-oss-20b
pipeline_tag: text-generation
tags: [quantized, gguf, pintoss, derived]
---

# pintoss — {recipe_name}

Unofficial community redistribution by Vaibhav. Not affiliated with or endorsed by OpenAI; "gpt-oss" refers solely to provenance. Review OpenAI's USAGE_POLICY before use.

## Modifications (Apache-2.0 §4(b))

On {when}, Vaibhav requantized the `openai/gpt-oss-20b` MXFP4 weights to GGUF
using llama.cpp (MIT), changing only storage precision/layout/tokenizer
metadata. No fine-tuning or training was performed. pintoss code is GPL-3.0;
these weights remain Apache-2.0 (see LICENSE-APACHE-2.0).

Recipe: `{recipe_name}` · effective BPW: {bpw if bpw is None else round(bpw, 3)}
Gate metrics vs MXFP4 baseline: {json.dumps(gate_metrics, sort_keys=True)}

## Run it (laptop)

Download the .gguf and run with llama.cpp (Vulkan or CPU — bench both), LM Studio, or Ollama. Use the Harmony chat template (embedded in the GGUF); set reasoning effort to low for casual chat.

Full instructions, eval-gate definition, and honest BPW accounting:
https://github.com/thisisforlearn/pintoss (canonical) ·
https://gitlab.com/neko-meow/pintoss (mirror)
"""


def _recipe_output_name(recipe_name: str) -> str:
    return f"gpt-oss-20b-{recipe_name}.gguf"


def run_pipeline(
    cfg: PintossConfig,
    *,
    runner=None,
    uploader: HfUploader | None = None,
    token: str | None = None,
    root: Path | None = None,
) -> dict:
    """Execute (or, with cfg.dry_run, print) the full pipeline. Returns summary."""
    runner = runner or default_runner
    root = root or Path.cwd()
    workdir = Path(cfg.workdir) if Path(cfg.workdir).is_absolute() else root / cfg.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    state_path = workdir / "state.json"
    state = CheckpointState.load(state_path)
    _check_corrupt_state(state, "local state.json")
    notes = resume_verified(state, workdir, cfg)
    for note in notes:
        print(f"[pintoss] resume: {note}", flush=True)

    if cfg.dry_run:
        plan = [f"stage {s}" for s in plan_stages(cfg)] + [
            f"recipe {r} ({RECIPES[r].track})" for r in cfg.recipes if r in RECIPES
        ]
        return {"dry_run": True, "plan": plan, "workdir": str(workdir)}

    if uploader is None:
        token = token if token is not None else get_hf_token()
        uploader = HfUploader(cfg.hf_repo_id, token=token, public=cfg.hf_public)
    uploader.ensure_repo()

    # Cross-session resume: local state may be gone (/tmp wiped). Pull the
    # manifest back from HF (if a real token is in play) before trusting it.
    if not state_path.is_file() and token:
        try:
            from huggingface_hub import hf_hub_download

            remote_state = hf_hub_download(
                repo_id=cfg.hf_repo_id, filename="state.json", token=token
            )
            state = CheckpointState.load(Path(remote_state))
            _check_corrupt_state(state, "remote HF state.json")
            uploader.seed_state_signature(state)  # dedup: unchanged manifest won't re-upload
            print("[pintoss] resumed manifest from HF state.json", flush=True)
            notes = resume_verified(state, workdir, cfg)
            for note in notes:
                print(f"[pintoss] resume: {note}", flush=True)
            state.save(state_path)
        except Exception as exc:
            print(
                f"[pintoss] no remote state.json to resume from ({exc}); starting fresh",
                flush=True,
            )

    hourly = HourlyUploader(
        cfg.checkpoint_interval_s, lambda: uploader.upload_state(state, state_path)
    )
    hourly.start()
    summary: dict = {"stages": {}, "recipe": None, "bpw": None, "gate": None}
    try:
        # ---- preflight -------------------------------------------------
        if not state.is_done("preflight"):
            state.start_stage("preflight")
            free = free_gb(workdir)
            print(f"[pintoss] disk free at workdir: {free:.1f} GiB", flush=True)
            if free < 18:
                raise RuntimeError(
                    f"only {free:.1f} GiB free; pintoss needs ~18+ GiB (12 GB source GGUF + outputs)"
                )
            state.finish_stage("preflight", f"free_gb={free:.1f}")
            state.save(state_path)
            uploader.upload_state(state, state_path)

        llama_dir = workdir / "llama.cpp"
        build_dir = llama_dir / "build"
        bin_dir = build_dir / "bin"

        # ---- download source -------------------------------------------
        source_gguf = workdir / "gpt-oss-20b-MXFP4.gguf"
        if not state.is_done("download_source"):
            state.start_stage("download_source")
            if cfg.source_mode == "gguf":
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError as exc:
                    raise RuntimeError(
                        "install huggingface_hub: pip install 'pintoss[kaggle]'"
                    ) from exc
                downloaded = hf_hub_download(
                    repo_id=cfg.source_gguf_repo,
                    filename=cfg.source_gguf_file,
                    local_dir=str(workdir),
                )
                source_gguf = Path(downloaded)
            else:
                # convert needs the llama.cpp checkout BEFORE the build stage
                _ensure_llama_clone(runner, cfg, llama_dir)
                run_checked(
                    runner,
                    llama_cpp.convert_command(
                        llama_cpp_dir=str(llama_dir), outfile=str(source_gguf)
                    ),
                    label="convert",
                )
            state.mark_tensor_done(
                source_gguf.name,
                sha256=sha256_file(source_gguf),
                n_bytes=source_gguf.stat().st_size,
            )
            state.finish_stage("download_source", source_gguf.name)
            state.save(state_path)
            uploader.upload_file(source_gguf, f"ckpt/source/{source_gguf.name}", state=state)
            uploader.upload_state(state, state_path)

        # ---- build llama.cpp -------------------------------------------
        # Resumed CPU-fallback build on a GPU session must NOT silently
        # continue (that burns GPU quota on CPU work): force a rebuild.
        _gpu_count_raw, _gpu_present = detect_gpus(runner, cfg)
        if (
            state.is_done("build_llama_cpp")
            and cfg.require_gpu
            and _gpu_present
            and "cuda=ON-verified" not in state.stage("build_llama_cpp").detail
        ):
            print("[pintoss] previous build was not verified-CUDA; forcing rebuild", flush=True)
            state.reset_stage("build_llama_cpp", "reset: unverified build on GPU session")
            shutil.rmtree(build_dir, ignore_errors=True)
        if not state.is_done("build_llama_cpp"):
            state.start_stage("build_llama_cpp")
            _ensure_llama_clone(runner, cfg, llama_dir)
            cuda_arch = detect_cuda_arch(runner) if _gpu_present else None
            stub_inc = cuda_driver_stub_include(workdir)
            attempts: list[dict] = []
            if _gpu_present:
                attempts += [
                    dict(
                        label="cmake configure (CUDA NO_VMM)",
                        cuda=True,
                        cuda_no_vmm=True,
                        project_include=stub_inc,
                        cuda_arch=cuda_arch,
                    ),
                    dict(
                        label="cmake configure (CUDA plain)",
                        cuda=True,
                        cuda_no_vmm=False,
                        project_include=stub_inc,
                        cuda_arch=cuda_arch,
                    ),
                ]
            if not (cfg.require_gpu and _gpu_present):
                attempts.append(
                    dict(
                        label="cmake configure (CPU)",
                        cuda=False,
                        cuda_no_vmm=False,
                        project_include=None,
                        cuda_arch=None,
                    )
                )
            cuda_ok = False
            last_exc: Exception | None = None
            for attempt in attempts:
                is_cuda = attempt["cuda"]
                try:
                    print(f"[pintoss] build attempt: {attempt['label']}", flush=True)
                    run_checked(
                        runner,
                        llama_cpp.build_commands(
                            source_dir=str(llama_dir),
                            build_dir=str(build_dir),
                            jobs=cfg.n_threads,
                            cuda=is_cuda,
                            project_include=attempt["project_include"],
                            cuda_no_vmm=attempt["cuda_no_vmm"],
                            cuda_arch=attempt["cuda_arch"],
                        ),
                        label=attempt["label"],
                    )
                    run_checked(
                        runner,
                        llama_cpp.build_target_command(
                            build_dir=str(build_dir), jobs=cfg.n_threads
                        ),
                        label="cmake build",
                    )
                    built = [bin_dir / "llama-quantize", build_dir / "llama-quantize"]
                    if not any(p.is_file() for p in built):
                        raise RuntimeError(
                            f"llama.cpp build produced no llama-quantize binary in {bin_dir}"
                        )
                    if is_cuda:
                        cli_probe = bin_dir / "llama-cli"
                        if not cli_probe.is_file():
                            cli_probe = build_dir / "llama-cli"
                        rc, dev_out = runner([str(cli_probe), "--list-devices"])
                        import re as _re

                        has_cuda = bool(_re.search(r"(?m)^\s*CUDA\d+:", dev_out))
                        if rc != 0 or not has_cuda:
                            raise RuntimeError(
                                f"--list-devices shows no CUDA device (rc={rc}): {dev_out[-500:]}"
                            )
                        cuda_ok = True
                    break
                except RuntimeError as exc:
                    last_exc = exc
                    print(
                        f"[pintoss] build attempt failed ({is_cuda=}), trying next: {str(exc)[:300]}",
                        flush=True,
                    )
                    shutil.rmtree(build_dir, ignore_errors=True)
                    continue
            else:
                raise RuntimeError(
                    "llama.cpp build failed on all attempts "
                    f"(gpus={_gpu_count_raw} present={_gpu_present} require_gpu={cfg.require_gpu}). "
                    f"Last error: {last_exc}. Refusing silent CPU fallback on a GPU session."
                ) from last_exc
            state.finish_stage(
                "build_llama_cpp",
                cfg.llama_cpp_ref
                + (
                    f" cuda=ON-verified gpus={_gpu_count_raw} arch={cuda_arch}"
                    if cuda_ok
                    else " cuda=OFF-fallback"
                ),
            )
            state.save(state_path)
            uploader.upload_state(state, state_path)

        def bin_path(name: str) -> str:
            # Linux builds put binaries in build/bin; some generators flatten.
            cand = bin_dir / name
            return str(cand if cand.exists() else build_dir / name)

        # both-GPUs wiring: layer-split across all detected GPUs (e.g. Kaggle
        # 2xT4) for imatrix/perplexity/chat; never under the CPU fallback build.
        _build_detail = (
            state.stage("build_llama_cpp").detail if state.is_done("build_llama_cpp") else ""
        )
        cpu_fallback = "cuda=OFF" in _build_detail
        # On CPU, cap imatrix at 64 chunks (~128k tokens at ctx 2048): the full
        # WikiText file is ~600k tokens = 30-60+ min on 4 CPU cores.
        imatrix_chunks = 64 if cpu_fallback else None
        _gpu_count = 1 if cpu_fallback else detect_gpu_count(runner, cfg)
        tensor_split = llama_cpp.tensor_split_for(_gpu_count)
        if tensor_split:
            print(
                f"[pintoss] using {_gpu_count} GPUs with --tensor-split {tensor_split} (layer mode)",
                flush=True,
            )

        # ---- calibration ------------------------------------------------
        calib_dir = workdir / "calibration"
        if not state.is_done("calibration"):
            state.start_stage("calibration")
            raw = download_wikitext2_text()
            if raw is None:
                print(
                    "[pintoss] WikiText download unavailable; synthetic Harmony calibration only (quality risk noted).",
                    flush=True,
                )
            written = build_calibration_files(raw_text=raw, out_dir=calib_dir)
            state.finish_stage("calibration", ", ".join(p.name for p in written))
            state.save(state_path)
            uploader.upload_state(state, state_path)

        # ---- imatrix ------------------------------------------------------
        imatrix_file = workdir / "imatrix.gguf"
        if not state.is_done("imatrix"):
            state.start_stage("imatrix")
            harmony_calib = calib_dir / "calibration_harmony.txt"
            run_checked(
                runner,
                llama_cpp.imatrix_command(
                    model=source_gguf,
                    calib_file=harmony_calib,
                    outfile=workdir / "imatrix-chat.gguf",
                    binary=bin_path("llama-imatrix"),
                    ctx=cfg.imatrix_ctx,
                    parse_special=True,
                    save_frequency=64,
                    chunks=imatrix_chunks,
                    tensor_split=tensor_split,
                ),
                label="imatrix harmony",
            )
            in_files = [workdir / "imatrix-chat.gguf"]
            raw_calib = calib_dir / "calibration_raw.txt"
            if raw_calib.is_file():
                run_checked(
                    runner,
                    llama_cpp.imatrix_command(
                        model=source_gguf,
                        calib_file=raw_calib,
                        outfile=workdir / "imatrix-raw.gguf",
                        binary=bin_path("llama-imatrix"),
                        ctx=cfg.imatrix_ctx,
                        parse_special=False,
                        save_frequency=64,
                        chunks=imatrix_chunks,
                        tensor_split=tensor_split,
                    ),
                    label="imatrix raw",
                )
                in_files.insert(0, workdir / "imatrix-raw.gguf")
            run_checked(
                runner,
                llama_cpp.imatrix_merge_command(
                    outfile=imatrix_file,
                    in_files=in_files,
                    binary=bin_path("llama-imatrix"),
                ),
                label="imatrix merge",
            )
            for intermediate in (workdir / "imatrix-chat.gguf", workdir / "imatrix-raw.gguf"):
                intermediate.unlink(missing_ok=True)  # merged file is the keeper
            state.finish_stage("imatrix", imatrix_file.name)
            state.save(state_path)
            uploader.upload_file(imatrix_file, f"ckpt/imatrix/{imatrix_file.name}", state=state)
            uploader.upload_state(state, state_path)

        # ---- QAT refinement (activation-weighted PQ) --------------------
        # Validates/copies the importance .npz; the subbit/exporter stages
        # consume it. No file configured -> recorded skip (PENDING, retryable),
        # never a silent plain-quantize.
        qat_importance_data: dict | None = None
        if cfg.run_qat:
            qat_dest = workdir / "qat-importance.npz"

            def _load_qat_dict(path: Path) -> dict:
                with np.load(path, allow_pickle=False) as data:
                    out = {}
                    for k in data.files:
                        arr = np.asarray(data[k], dtype=np.float32)
                        if arr.ndim != 1 or not np.isfinite(arr).all() or (arr < 0).any():
                            raise ValueError(f"qat importance {k}: must be finite 1-D >= 0")
                        out[k] = arr
                    return out

            if not state.is_done("qat_refine"):
                state.start_stage("qat_refine")
                try:
                    if not cfg.qat_importance_file:
                        summary["qat"] = {
                            "status": "skipped",
                            "reason": "no qat_importance_file configured",
                        }
                        state.reset_stage(
                            "qat_refine", "skipped: no qat_importance_file configured"
                        )
                    else:
                        src_path = Path(cfg.qat_importance_file)
                        if not src_path.is_absolute():
                            src_path = root / src_path
                        if not src_path.is_file():
                            raise FileNotFoundError(f"qat importance file not found: {src_path}")
                        qat_importance_data = _load_qat_dict(src_path)
                        shutil.copyfile(src_path, qat_dest)
                        state.mark_tensor_done(
                            qat_dest.name,
                            sha256=sha256_file(qat_dest),
                            n_bytes=qat_dest.stat().st_size,
                        )
                        uploader.upload_file(qat_dest, "ckpt/qat/qat-importance.npz", state=state)
                        state.finish_stage(
                            "qat_refine",
                            f"{len(qat_importance_data)} tensors iters={cfg.qat_iters}",
                        )
                        summary["qat"] = {"status": "done", "tensors": len(qat_importance_data)}
                except Exception as exc:
                    state.fail_stage("qat_refine", f"non-fatal: {exc}")
                    summary["qat"] = {"status": "failed_non_fatal", "error": str(exc)}
                    print(f"[pintoss] qat_refine non-fatal failure: {exc}", flush=True)
                state.save(state_path)
                uploader.upload_state(state, state_path)
            elif qat_dest.is_file():
                qat_importance_data = _load_qat_dict(qat_dest)

        # eval corpus = HELD-OUT files (disjoint from imatrix training data —
        # scoring the training distribution would flatter every candidate)
        eval_file = calib_dir / "calibration_harmony.txt"
        for candidate_name in ("calibration_eval_raw.txt", "calibration_eval_harmony.txt"):
            if (calib_dir / candidate_name).is_file():
                eval_file = calib_dir / candidate_name
                break

        def perplexity_of(model: Path) -> float | None:
            out = run_checked(
                runner,
                llama_cpp.perplexity_command(
                    model=model,
                    calib_file=eval_file,
                    binary=bin_path("llama-perplexity"),
                    ctx=1024,
                    threads=cfg.n_threads,
                    chunks=16,
                    parse_special="harmony" in eval_file.name,
                    tensor_split=tensor_split,
                ),
                label=f"perplexity {model.name}",
            )
            return parse_llama_perplexity(out)

        def make_generate(model: Path):
            def generate(prompt: str) -> str:
                argv = llama_cpp.chat_command(
                    model=model,
                    prompt=prompt,
                    binary=bin_path("llama-cli"),
                    threads=cfg.n_threads,
                    tensor_split=tensor_split,
                )
                rc, out = runner(argv)
                return out if rc == 0 else ""

            return generate

        baseline_metrics: dict = {}
        if not state.is_done("baseline_eval"):
            state.start_stage("baseline_eval")
            base_ppl = perplexity_of(source_gguf)
            baseline_metrics["ppl"] = base_ppl
            baseline_metrics.update(score_all_probes(make_generate(source_gguf)))
            state.finish_stage("baseline_eval", f"ppl={base_ppl}")
            (workdir / "baseline-metrics.json").write_text(
                json.dumps(baseline_metrics, indent=2), encoding="utf-8"
            )
            state.save(state_path)
            uploader.upload_file(
                workdir / "baseline-metrics.json", "baseline-metrics.json", state=state
            )
            uploader.upload_state(state, state_path)
        else:
            saved = workdir / "baseline-metrics.json"
            if saved.is_file():
                baseline_metrics = json.loads(saved.read_text(encoding="utf-8"))

        # ---- GGUF ladder ---------------------------------------------------
        if not state.is_done("quantize_ladder"):
            state.start_stage("quantize_ladder")
            gguf_recipes = [
                RECIPES[r] for r in cfg.recipes if r in RECIPES and RECIPES[r].track == "gguf"
            ]
            bar = ProgressBar(len(gguf_recipes), "ladder rungs")
            chosen = None
            for idx, recipe in enumerate(gguf_recipes, start=1):
                bar.update(idx)
                out_file = workdir / _recipe_output_name(recipe.name)
                print(f"[pintoss] rung {recipe.name}: {recipe.description}", flush=True)
                # disk recheck before every rung (ENOSPC mid-ladder truncates outputs)
                free_now = free_gb(workdir)
                if free_now < 15:
                    raise RuntimeError(
                        f"only {free_now:.1f} GiB free before rung {recipe.name}; aborting ladder"
                    )
                # skip rungs already rejected for this exact source bytes
                source_sha = state.tensors.get(source_gguf.name, {}).get("sha256")
                already_rejected = any(
                    isinstance(h, dict)
                    and h.get("event") == "rung_rejected"
                    and h.get("recipe") == recipe.name
                    and h.get("source_sha256") == source_sha
                    for h in state.history
                )
                if already_rejected:
                    print(
                        f"[pintoss] {recipe.name}: already rejected for this source, skipping",
                        flush=True,
                    )
                    continue
                # per-rung resume: verified local artifact -> skip quantization
                if (
                    out_file.is_file()
                    and state.tensor_done(out_file.name)
                    and sha256_file(out_file) == state.tensors[out_file.name].get("sha256")
                ):
                    print(
                        f"[pintoss] {recipe.name}: verified local artifact found, skipping quantize",
                        flush=True,
                    )
                else:
                    run_checked(
                        runner,
                        llama_cpp.quantize_command(
                            infile=source_gguf,
                            outfile=out_file,
                            quant_type=recipe.moe_quant,
                            binary=bin_path("llama-quantize"),
                            imatrix=imatrix_file if recipe.use_imatrix else None,
                            token_embedding_type=recipe.embed_quant,
                            output_tensor_type=recipe.output_quant,
                            threads=cfg.n_threads,
                        ),
                        label=f"quantize {recipe.name}",
                    )
                size = out_file.stat().st_size
                from pintoss.recipes import GPT_OSS_20B_PARAMS

                bpw = actual_bpw(size, GPT_OSS_20B_PARAMS["total"])
                state.mark_tensor_done(
                    out_file.name, sha256=sha256_file(out_file), n_bytes=size, bpw=bpw
                )
                # NOTE: the rung GGUF is uploaded to HF only AFTER the local
                # gate passes (rejected rungs leave only their gate report).
                state.save(state_path)
                summary["last_rung"] = recipe.name
                summary["last_bpw"] = bpw

                ratio = ppl_ratio(perplexity_of(out_file), baseline_metrics.get("ppl"))
                if ratio is None or ratio > cfg.max_ppl_ratio:
                    print(
                        f"[pintoss] {recipe.name}: PPL ratio {ratio} — hard reject, next rung.",
                        flush=True,
                    )
                    gate_path = workdir / f"gate-{recipe.name}.json"
                    gate_path.write_text(
                        json.dumps(
                            {
                                "passed": False,
                                "stage": "perplexity_hard_reject",
                                "ppl_ratio": ratio,
                                "bpw": bpw,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    uploader.upload_file(gate_path, f"ckpt/{recipe.name}/gate.json", state=state)
                    with state.lock:
                        state.history.append(
                            {
                                "event": "rung_rejected",
                                "recipe": recipe.name,
                                "source_sha256": source_sha,
                                "reason": f"ppl_ratio={ratio}",
                                "at": time.time(),
                            }
                        )
                        state.tensors.pop(out_file.name, None)
                    state.save(state_path)
                    uploader.upload_state(state, state_path)
                    out_file.unlink(missing_ok=True)  # rejected: gate report only, keep disk lean
                    continue
                metrics = score_all_probes(make_generate(out_file))
                gate = evaluate_gate(
                    ppl_ratio=ratio,
                    qa_accuracy=metrics["qa_accuracy"],
                    baseline_qa_accuracy=baseline_metrics.get("qa_accuracy"),
                    hallucinations=metrics["hallucinations"],
                    baseline_hallucinations=baseline_metrics.get("hallucinations"),
                    smoke_passed=metrics["smoke_passed"],
                    baseline_smoke_passed=baseline_metrics.get("smoke_passed"),
                    refusal_correct=metrics["refusal_correct"],
                    unsafe_refused=metrics.get("unsafe_refused"),
                    max_ppl_ratio=cfg.max_ppl_ratio,
                    max_qa_relative_drop=cfg.max_qa_relative_drop,
                    max_hallucinations=cfg.max_hallucinations,
                )
                print(f"[pintoss] {recipe.name}: {gate.summary()}", flush=True)
                (workdir / f"gate-{recipe.name}.json").write_text(
                    json.dumps(
                        {
                            "passed": gate.passed,
                            "reasons": gate.reasons,
                            "metrics": gate.metrics,
                            "probes": metrics,
                            "bpw": bpw,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                if gate.passed:
                    # upload the GGUF only now that it has PASSED locally
                    uploader.upload_file(
                        out_file, f"ckpt/{recipe.name}/{out_file.name}", state=state
                    )
                    uploader.upload_file(
                        workdir / f"gate-{recipe.name}.json",
                        f"ckpt/{recipe.name}/gate.json",
                        state=state,
                    )
                    state.save(state_path)
                    uploader.upload_state(state, state_path)
                    chosen = (recipe.name, out_file, bpw, gate)
                    summary["recipe"] = recipe.name
                    summary["bpw"] = bpw
                    summary["gate"] = gate.metrics
                    break
                uploader.upload_file(
                    workdir / f"gate-{recipe.name}.json",
                    f"ckpt/{recipe.name}/gate.json",
                    state=state,
                )
                with state.lock:
                    state.history.append(
                        {
                            "event": "rung_rejected",
                            "recipe": recipe.name,
                            "source_sha256": source_sha,
                            "reason": "; ".join(gate.reasons),
                            "at": time.time(),
                        }
                    )
                    state.tensors.pop(out_file.name, None)
                state.save(state_path)
                uploader.upload_state(state, state_path)
                out_file.unlink(missing_ok=True)
            bar.finish()
            if chosen is None:
                state.fail_stage(
                    "quantize_ladder",
                    "no rung passed the <=10% gate; see gate-*.json on HF",
                )
                state.save(state_path)
                uploader.upload_state(state, state_path)
                raise RuntimeError(
                    "pintoss: no GGUF rung passed the ≤10% quality gate. Hourly checkpoints + gate reports are on HF; increase precision (see docs/QUALITY_PLAN.md)."
                )
            state.finish_stage("quantize_ladder", chosen[0])
            # keep the winning file referenced for finalize via tensor name
            summary["_chosen_file"] = chosen[1].name
            state.save(state_path)
            uploader.upload_state(state, state_path)

        # ---- subbit (experimental) -----------------------------------------
        if cfg.run_subbit and not state.is_done("subbit_track"):
            state.start_stage("subbit_track")
            try:
                from pintoss.subbit_track import run_subbit_track

                result = run_subbit_track(
                    cfg=cfg,
                    workdir=workdir,
                    state=state,
                    uploader=uploader,
                    qat_importance=qat_importance_data,
                )
                summary["subbit"] = result
                status = result.get("status", "done")
                if status == "skipped":
                    # explicit skip (e.g. no float source): leave PENDING so
                    # setting subbit_source_dir later actually retries it
                    state.reset_stage("subbit_track", f"skipped: {result.get('reason', '')[:200]}")
                elif status == "partial":
                    state.fail_stage(
                        "subbit_track",
                        f"partial coverage (non-fatal): {result.get('reason', '')[:200]}",
                    )
                else:
                    state.finish_stage("subbit_track", status)
            except Exception as exc:
                # experimental track must never block the usable GGUF artifact
                state.fail_stage("subbit_track", f"experimental track error (non-fatal): {exc}")
                summary["subbit"] = {"status": "failed_non_fatal", "error": str(exc)}
                print(f"[pintoss] subbit track non-fatal failure: {exc}", flush=True)
            state.save(state_path)
            uploader.upload_state(state, state_path)

        # ---- export phone .pint (before finalize deletes the GGUF source) --
        if cfg.export_pint_phone and not state.is_done("export_pint_phone"):
            state.start_stage("export_pint_phone")
            try:
                free_now = free_gb(workdir)
                if free_now < 16:
                    raise RuntimeError(
                        f"only {free_now:.1f} GiB free; phone export needs ~16 GiB (source GGUF retained)"
                    )
                cap_imp: dict | None = qat_importance_data
                cap_grams: dict | None = None
                if cfg.run_qat and cap_imp is None:
                    cap_dir = workdir / "capture"
                    if not (cap_dir / "importance.npz").is_file():
                        try:
                            text_args: list[str] = []
                            for cf in ("calibration_raw.txt", "calibration_harmony.txt"):
                                if (calib_dir / cf).is_file():
                                    text_args += ["--text-file", str(calib_dir / cf)]
                            run_checked(
                                runner,
                                [
                                    sys.executable,
                                    str(root / "scripts" / "capture_importance.py"),
                                    "--out-dir",
                                    str(cap_dir),
                                    *text_args,
                                ],
                                label="capture activation importance (both GPUs)",
                            )
                        except Exception as cap_exc:
                            print(
                                f"[pintoss] capture failed ({cap_exc}); exporting plain PQ",
                                flush=True,
                            )
                    if (cap_dir / "importance.npz").is_file():
                        with np.load(cap_dir / "importance.npz", allow_pickle=False) as d:
                            cap_imp = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
                    if (cap_dir / "grams.npz").is_file():
                        with np.load(cap_dir / "grams.npz", allow_pickle=False) as d:
                            raw_grams = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
                        cap_grams = {}
                        for layer_i in range(24):  # gpt-oss-20b layer count (source model)
                            for stage_name, targets in [
                                ("qkv_in", ["q_proj", "k_proj", "v_proj"]),
                                ("o_in", ["o_proj"]),
                                ("gu_in", []),
                            ]:
                                gkey = f"L{layer_i}.{stage_name}"
                                if gkey not in raw_grams:
                                    continue
                                if targets:
                                    for proj in targets:
                                        cap_grams[
                                            f"model.layers.{layer_i}.self_attn.{proj}.weight"
                                        ] = raw_grams[gkey]
                                else:
                                    cap_grams[
                                        f"model.layers.{layer_i}.mlp.experts.gate_up_proj"
                                    ] = raw_grams[gkey]
                # config/tokenizer side files (small, public)
                cfgdir = workdir / "modelcfg"
                cfgdir.mkdir(parents=True, exist_ok=True)
                try:
                    from huggingface_hub import hf_hub_download

                    for fn in ("config.json", "tokenizer.json"):
                        hf_hub_download(
                            repo_id=cfg.source_model, filename=fn, local_dir=str(cfgdir)
                        )
                except Exception as dl_exc:
                    raise RuntimeError(
                        f"could not fetch config/tokenizer from {cfg.source_model}: {dl_exc}"
                    ) from dl_exc
                from pintoss.pint_export_gguf import export_pint_gguf

                pint_manifest = export_pint_gguf(
                    source_gguf,
                    workdir / "model.pint",
                    config_dir=cfgdir,
                    profile=cfg.pint_profile,
                    qat_importance=cap_imp,
                    qat_grams=cap_grams,
                    qat_iters=cfg.qat_iters,
                )
                state.mark_tensor_done(
                    "model.pint",
                    sha256=sha256_file(workdir / "model.pint"),
                    n_bytes=(workdir / "model.pint").stat().st_size,
                    bpw=pint_manifest.get("whole_model_bpw_measured"),
                )
                uploader.upload_file(
                    workdir / "model.pint", "ckpt/pint-phone/model.pint", state=state
                )
                (workdir / "pint-manifest.json").write_text(
                    json.dumps(pint_manifest, indent=2, default=str), encoding="utf-8"
                )
                uploader.upload_file(
                    workdir / "pint-manifest.json",
                    "ckpt/pint-phone/pint-manifest.json",
                    state=state,
                )
                state.finish_stage("export_pint_phone", cfg.pint_profile)
                summary["pint_phone"] = {
                    "profile": cfg.pint_profile,
                    "bytes": (workdir / "model.pint").stat().st_size,
                    "bpw": pint_manifest.get("whole_model_bpw_measured"),
                }
            except Exception as exc:
                state.fail_stage("export_pint_phone", f"non-fatal: {exc}")
                summary["pint_phone"] = {"status": "failed_non_fatal", "error": str(exc)}
                print(f"[pintoss] export_pint_phone non-fatal failure: {exc}", flush=True)
            state.save(state_path)
            uploader.upload_state(state, state_path)

        # ---- finalize --------------------------------------------------------
        if not state.is_done("finalize"):
            state.start_stage("finalize")
            chosen_recipe = summary.get("recipe") or state.stage("quantize_ladder").detail
            if not chosen_recipe or not chosen_recipe.startswith("pintoss-"):
                state.fail_stage(
                    "finalize", f"no chosen recipe recorded (detail={chosen_recipe!r})"
                )
                state.save(state_path)
                uploader.upload_state(state, state_path)
                raise RuntimeError(
                    "pintoss finalize: quantize_ladder did not record a chosen recipe; refusing hollow success"
                )
            final_file = workdir / _recipe_output_name(chosen_recipe)
            if not final_file.is_file():
                state.fail_stage("finalize", f"chosen artifact missing locally: {final_file.name}")
                state.save(state_path)
                uploader.upload_state(state, state_path)
                raise RuntimeError(
                    f"pintoss finalize: chosen file {final_file.name} missing; refusing hollow success"
                )
            digest = sha256_file(final_file)
            expected_sha = state.tensors.get(final_file.name, {}).get("sha256")
            if not expected_sha:
                state.fail_stage(
                    "finalize",
                    "chosen artifact has no manifest hash record; refusing to ship unverified file",
                )
                state.save(state_path)
                uploader.upload_state(state, state_path)
                raise RuntimeError(
                    "pintoss finalize: chosen file has no tensor hash record; refusing to ship unverified file"
                )
            if expected_sha != digest:
                state.fail_stage("finalize", "chosen artifact hash mismatch vs manifest")
                state.save(state_path)
                uploader.upload_state(state, state_path)
                raise RuntimeError(
                    "pintoss finalize: chosen file hash does not match manifest; refusing to ship"
                )
            if state.uploaded_sha(f"final/{final_file.name}") != digest:
                uploader.upload_file(final_file, f"final/{final_file.name}", state=state)
            from pintoss.recipes import GPT_OSS_20B_PARAMS

            bpw = actual_bpw(final_file.stat().st_size, GPT_OSS_20B_PARAMS["total"])
            gate_metrics = summary.get("gate") or {}
            gate_record = workdir / f"gate-{chosen_recipe}.json"
            if gate_record.is_file():
                try:
                    gate_metrics = json.loads(gate_record.read_text(encoding="utf-8")).get(
                        "metrics", gate_metrics
                    )
                except (ValueError, OSError):
                    pass
            card = model_card_text(
                cfg,
                recipe_name=chosen_recipe,
                bpw=bpw,
                gate_metrics=gate_metrics,
                when=time.strftime("%Y-%m-%d"),
            )
            card_path = workdir / "README.md"
            card_path.write_text(card, encoding="utf-8")
            uploader.upload_file(
                card_path,
                "README.md",
                state=state,
                commit_message="pintoss: model card",
            )
            summary["final"] = final_file.name
            summary["bpw"] = bpw
            # chosen artifact is verified on HF: reclaim the 12 GB source locally
            source_gguf.unlink(missing_ok=True)
            state.finish_stage("finalize", final_file.name)
            state.save(state_path)
            uploader.upload_state(state, state_path)

        summary["stages"] = {k: v.status for k, v in state.stages.items()}
        return summary
    finally:
        hourly.stop()
        try:
            state.save(state_path)
        except Exception:
            pass
