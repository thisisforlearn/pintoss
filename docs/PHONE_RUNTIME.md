# pintoss phone runtime — the actual goal

**Run GPT-OSS-20B chat on an 8 GB Android phone (Termux), Windows 11, and Linux, with a 32k context window, fast and usable.** Author: Vaibhav.

The stock GGUF path cannot do this: the smallest plausibly-usable GGUF rung (IQ2-mix) is ~7 GB of weights alone — it does not fit an 8 GB phone alongside Android + KV cache. llama.cpp is also not the tool we ship for the phone. So pintoss has **its own runtime** (`runtime/`, Rust, std-only + `memmap2`) and its own checkpoint format (`.pint`). GGUF/llama.cpp remains the laptop fallback and the quality-gate vehicle on Kaggle.

Official places: GitHub (canonical) https://github.com/thisisforlearn/pintoss · GitLab https://gitlab.com/neko-meow/pintoss · HF https://huggingface.co/neko-i-am-a-cat/pintoss · nekomeowpurr@proton.me (priority), nekosite@proton.me (backup).

## Why 0.8 BPW / PQ is the enabler

GPT-OSS-20B is 20.9B params but only 3.6B active per token (top-4 of 32 experts). Product-vector quantization stores each weight matrix as uint8 codebook indices — the model becomes a ~1.2–2.3 GB file instead of 7–13 GB, and decode reads only the active experts' codes per token. Measured-size profiles (exporter `--embed-mode`):

| Profile | Experts | Attention | Embed+LM head | File size | Whole-model BPW |
|---|---|---|---|---:|---:|
| `phone` (default) | PQ d32/d16 (~0.35 BPW) | PQ d16 | Q8 | **~2.3 GB** | ~0.89 |
| `phone-fast` | PQ d32/d16 | PQ d16 | PQ d32 | **~1.2 GB** | ~0.46 |
| `phone-fast-v2` (reallocated) | gate_up+down PQ d16 | PQ d16 | PQ d8 | **~1.4 GB** | ~0.55 |
| `quality` | PQ d32/d16 | Q8 | Q8 | ~2.9 GB | ~1.1 |

phone-fast-v2 spends the 1.2→1.5 GB headroom where sensitivity analysis says it pays: up-projection/d16 everywhere in experts and d8 embeddings+lm_head, instead of d32 there. Produced on Kaggle by the `export_pint_phone` stage from the MXFP4 GGUF (`pintoss.pint_export_gguf`, streaming per-expert dequantization) with optional QAT importance/Gram feedback.

All profiles fit an 8 GB phone with 32k context (below). `phone-fast` reads ~0.19 GB/token of weights (bandwidth upper bound >80 tok/s at 15 GB/s); `phone` reads ~0.73 GB/token (upper bound ~20–34 tok/s). Real speed is compute-bound below those ceilings — expect roughly **3–15 tok/s on a modern 8 GB phone** (NEON fp32 path; to be measured with `pintoss-runtime bench` on-device, never claimed from theory). Prefill of a full 32k prompt is ~410 TFLOP of math — tens of seconds to minutes on a phone; short prompts are instant, long-doc ingestion is the slow path (grouped-GEMM prefill is phase 2).

## 32k context on 8 GB: the KV math that makes it possible

GPT-OSS alternates sliding-window layers (window = **128 tokens**) with full-attention layers (12 + 12). KV only grows on the 12 full layers:

| KV quant | Bytes/token/layer | Peak at ctx 32768 (12 SWA×128 + 12 full×32768) |
|---|---:|---:|
| fp16 | 2048 | 771 MiB |
| q8_0 | 1088 | 410 MiB |
| q4_0 | 576 | 217 MiB |

Budget check (anytime): `python -m pintoss budget --weights-gb 2.3` → weights 2.3 GiB + q4 KV 0.21 GiB + workspace/OS ≈ **5.5 GiB of 8 GiB — fits**. The runtime never allocates 32k KV upfront: sliding layers are a 128-slot ring; full layers grow in 1024-token blocks. At the cap it returns ContextFull instead of corrupting state; chat drops oldest turns.

## The runtime (`runtime/`)

- **Zero-dependency Rust** (std + memmap2 only) — identical source builds on Termux (native `aarch64-linux-android`), Windows (`x86_64-pc-windows-gnu`, no Visual Studio), and Linux. mmap'd model file: untouched experts cost ~0 RAM (evictable page cache, Android-LMK friendly) instead of a 2–3 GB anonymous allocation.
- **Kernels:** PQ matvec with runtime dispatch — the fp16 codebook is preconverted to fp32 **once per matvec** (8k conversions instead of millions; also drops the F16C requirement on AVX2), deferred-reduction FMA lanes, and row-threaded execution for large matrices (lm_head/experts, capped on Android). Cache-resident microbench here: ~5–7.4 GMAC/s dispatch vs ~0.8 scalar. NEON path is the stable-rustc variant (fp16 NEON intrinsics are unstable upstream). Scalar↔SIMD agreement is unit-tested. Attention decodes each K/V slot **once per KV head** (online softmax, block-wise q4/q8 decode) instead of 8× per Q-head at 32k context.
- **Forward pass:** exact GPT-OSS semantics — pre-norm RMSNorm, biased Q/K/V/O, YaRN RoPE (split-half, θ=150000, all 64 dims, Q/K only), GQA 64/8, per-head learned attention sinks in the softmax denominator, top-4-before-softmax routing, clamped SwiGLU (`gate≤7`, `up∈[-7,7]`, α=1.702). Verified against HF `modeling_gpt_oss.py` formulas; tiny-model forward test runs in CI (`cargo test`).
- **Tokenizer:** TOK1 section embedded in the .pint file (vocab + merge pair table + specials + unicode class ranges from the exporter). Hand scanner approximates o200k_base pre-tokenization (documented deviations: contraction/whitespace edge cases); BPE merge via lazy heap over a linked list.
- **Chat:** Harmony prompt construction, token-id channel parser (analysis hidden, final streamed), EOS `<|return|>` stop, greedy/sampling (temp/top-p/top-k/min-p, SplitMix64 RNG — no extra crates).

## Build & run

Android Termux (native build on the phone — do NOT cross-compile glibc binaries for Termux):

```bash
pkg install -y rust clang pkg-config
export CARGO_BUILD_JOBS=2        # 8GB/LMK thermal reality; 3-4 if cool
termux-wake-lock
git clone https://github.com/thisisforlearn/pintoss.git && cd pintoss/runtime
cargo build --release
./target/release/pintoss-runtime chat --model ../model.pint --ctx 32768 --kv q4
./target/release/pintoss-runtime bench --model ../model.pint --gen 200 --prefill 512
```

Leave Termux's battery optimization OFF (App info → Battery → Unrestricted) or Android will kill long generations.

Windows 11 / Linux: see `scripts/build_runtime_windows.ps1` / `scripts/build_runtime_linux.sh` — same `cargo build --release`, binary in `runtime/target/release/`.

## Making the quantized model actually good (QAT-style recovery)

Plain PQ (k-means on weights alone) ignores which input channels the model actually uses. pintoss now has an activation-aware recovery path, researched against AQLM/GPTQ/AWQ/EfficientQAT (16-agent browser+research pass):

- **Weighted PQ:** codebooks are trained under a diagonal-Hessian metric — per-input-channel importance = mean-square calibration activations — so centroids spend capacity where activations live. Closed-form optimal row-scale refinement follows (`pintoss/qat.py`). On skewed-activation tests this cuts activation-weighted output error ~25% vs plain PQ. Format/runtime unchanged (same codes/codebook shapes; exporter rewrites them atomically in one file write).
- **Exporter/Kaggle wiring:** `export-pint --qat-importance importance.npz` (per-tensor importance keyed by HF tensor name, missing key = loud failure) and a `qat_refine` Kaggle stage (`run_qat = true` in `pintoss.toml`) feeding the subbit track. Off by default until importance capture lands.
- **Activation capture (phase 2, designed):** hooks on the HF MXFP4 model split across both T4s (layer split ~6.9 GB/GPU), accumulating per-linear mean-square statistics + subsampled activations — never full activations. Calibration guidance from research: **256k–512k tokens** (128k minimum for MoE expert coverage), 2048-token packing, document-level train/dev/locked-test splits decontaminated against eval probes.
- **Both GPUs:** llama.cpp imatrix/perplexity/chat now auto-split across detected GPUs (`--tensor-split 0.5,0.5 --split-mode layer`, verified flag spellings in llama.cpp multi-gpu docs; `llama-quantize` itself is CPU-only by design). If the CUDA build fails (seen on Kaggle CUDA 13), the pipeline falls back to CPU instead of dying. The phase-2 layerwise training merges per-GPU Gram statistics exactly (`all_reduce` of ΣXᵀX), once per layer — no gradient-sync storm.
- **Honest ceiling:** full end-to-end QAT does not fit Kaggle 2×T4 (EfficientQAT Block-AP ≈10–18 h at 20B scale with bespoke MoE code). Blockwise codebook/scale training is the feasible subset; expect meaningful recovery, **not** a ≤1.10 perplexity ratio at ~0.35 BPW experts. Proof protocol: `pintoss-runtime ppl` on held-out text, PQ-before vs PQ-after vs MXFP4, paired bootstrap — claim “helps” only if held-out PPL improves ≥3% on both raw and chat data.

## Producing a .pint

```bash
python -m pintoss export-pint <float-safetensors-dir> model.pint --embed-mode q8
```

Two exporters exist: `pint_export.py` reads **float** HF safetensors, and `pint_export_gguf.py` streams the stock **MXFP4 GGUF** (gguf-py, per-expert MXFP4 dequantization, atomic whole-file write) — the Kaggle path. Both embed TOK1 + a manifest (per-tensor measured BPW + reconstruction stats) and fail loudly on malformed/missing pieces. The Kaggle GGUF ladder + ≤10% gate remains the quality vehicle for GGUF; `.pint` quality is evidenced by reconstruction stats plus the Rust `ppl` subcommand on held-out text.

## Status

| Piece | State |
|---|---|
| Rust kernels (scalar/AVX2/NEON), KV cache, forward, tokenizer, sampler, CLI (info/bench/chat) | **Implemented + tested** (`cargo test`, incl. cross-language tiny fixture) |
| Python exporter (float safetensors → .pint) + budget tool | **Implemented + tested** |
| NEON compile for `aarch64-linux-android` | **Verified** (`cargo check --target aarch64-linux-android`) |
| On-device tok/s + thermal numbers | **Not yet measured** (no phone in this environment) — use `bench` |
| Grouped-GEMM prefill (phase 2) | Designed (docs in repo history/research), decode path correct today |
| Vulkan (Iris Xe laptop phase-2; phone via native app only) | Assessed: NEON-first; Termux Vulkan is unsupported/fragile upstream |
| GGUF → .pint exporter on Kaggle (`export_pint_phone` stage) | **Implemented + synthetic-MXFP4 tested**; real 20B run pending Kaggle |
| Activation capture for QAT (`scripts/capture_importance.py`, dual-GPU) | Implemented (untested on real GPU model); down_proj importance uniform-fallback in v1 |
| GPTQ-feedback PQ quantizer (`qat.quantize_matrix_feedback`) | Implemented + tested on small matrices (weighted assignment, fp16-snapped centroids, compensated retrain pass) |
| Router recalibration (`qat.fit_router_correction`, IPF bias + KL temperature) | Implemented + synthetic-recovery tested; needs student-logit capture to deploy |
| Torch PQ trainer (`pq_train.train_pq_tensor`, best-snapshot rollback) | Implemented + CPU-tested; Kaggle GPU loop is phase 2 |
