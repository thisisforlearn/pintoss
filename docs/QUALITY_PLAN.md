# pintoss — top quality plan & research record

Author: Vaibhav · Code GPL-3.0-only · Weights Apache-2.0 (OpenAI derivative)

Official places: GitHub (canonical, most updated) https://github.com/thisisforlearn/pintoss · GitLab mirror https://gitlab.com/neko-meow/pintoss · HF https://huggingface.co/neko-i-am-a-cat/pintoss · email (priority): nekomeowpurr@proton.me, nekosite@proton.me (backup); suggestions by email to the same addresses.

## 0. The one-paragraph verdict

0.80 BPW storage is achievable; 0.80 BPW with ≤10% quality loss is not, on current evidence. pintoss therefore pursues the 0.80 target as an explicitly experimental track while guaranteeing that whatever ships as "usable" has *measured* ≤10% degradation against the MXFP4 baseline on frozen probes. No number in this project is claimed without being measured from a real file or a real run.

## 1. Research findings that shaped the design (each verified, sources noted)

**Base model.** `openai/gpt-oss-20b`: 21B params (3.6B active), MoE 32 experts/layer, top-4, context 131k, Harmony format mandatory ("will not work correctly otherwise"), shipped MXFP4-quantized (~12 GB GGUF, `ggml-org/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf` = 12,109,566,624 B). Param split from config: experts ≈19.11B, attention ≈0.64B, embeddings+LM head ≈1.16B, total ≈20.9B. Sources: HF model card + file API (fetched in-session).

**Stock GGUF BPW floor.** Raw block BPW: IQ1_S 1.5625, TQ1_0 1.6875, IQ2_XXS 2.0625, IQ2_XS 2.3125, Q2_K 2.625, MXFP4 4.25 (ggml-common.h). *Effective* BPW is higher because `llama-quantize` bumps `output.weight`, token embeddings, and `attn_v` to higher types (llama.cpp quantize README tables). No stock GGUF type is anywhere near 0.80 BPW.

**Double quantization trap.** There is no BF16 expert source: OpenAI post-trained with MXFP4 MoE weights. Every low-BPW GGUF is dequantize→requantize off an already-4-bit grid. IQ1/TQ1 on MXFP4 experts is expected to break reasoning and Harmony channels, not merely degrade them. Hence the ladder and the hard gate — IQ1 is measured, not trusted.

**Sub-1-bit literature.** BiLLM ~1.08 BPW: WikiText-2 PPL 32.48 vs 5.47 FP16 (LLaMA2-7B), still 2.5× at 70B (arXiv:2402.04291). QuIP# E8P is 2 BPW (not sub-1) and ≤10% PPL damage currently begins around ~3 BPW even at 70B (arXiv:2402.04396). SLiM-LLM validates ~2 BPW (arXiv:2405.14917); AQLM/PQ validates 2–3 BPW with block fine-tuning (arXiv:2401.06118). At 0.8 BPW expect **multi-fold perplexity damage** (plausibly 3–10×) without recovery training. Product-VQ math: BPW = log2(K)/d for K codebook indices over d-dim subvectors.

**Imatrix.** Records per-channel E[x²] and biases rounding; it is not training. It cannot inject facts or teach abstention, so it cannot directly reduce hallucination. It *does* matter for MoE: with 32 experts/layer top-4 routed, short generic calibration under-activates most experts. pintoss runs separate raw + Harmony imatrix passes (`--parse-special` only for Harmony) and merges them (`--in-file`), targeting ~2–4M tokens.

**Kaggle free (2026).** 1×P100 or 2×T4 (~16 GB ea), 12 h sessions (~20 min idle death), ~30 GPU-h/week, 29 GB RAM, 20 GB `/kaggle/working` version-output cap (stage in `/tmp` scratch, persist via HF). Internet on by default; phone verification may be required. Secrets via `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")` — run before shell cells, never write the token into working output.

**HF hourly resume.** Upload immutable `ckpt/<step>/<file>` paths, then the `state.json` manifest (SHA-256 per file + commit) *after* artifacts. Skip only on hash equality; death mid-upload leaves objects invisible until commit, so re-upload is safe/idempotent. `create_repo(exist_ok=True)` does not flip an existing private repo public — pintoss verifies visibility.

**Local laptop.** i5-1335U (2P+8E, AVX2, no AVX-512), Intel Iris Xe Gen12.2 80EU @≤1.25 GHz, 16 GB RAM, Vulkan 1.4 driver present, MSYS2 UCRT64 GNU gcc/g++ + CMake + Ninja present, no llama.cpp yet. Official Vulkan prebuilt (`llama-bXXXX-bin-win-vulkan-x64.zip`) is the preferred runner — no compiler, no VS2022. Iris Xe is UMA: Vulkan shares RAM/bandwidth, and MoE `mul_mat_id` Vulkan kernels are historically incomplete — bench `-ngl 99` vs `-ngl 0`, keep the winner.

## 2. BPW accounting (definitions are law in this repo)

- **Raw BPW** — quant block theoretical bits/weight.
- **Effective BPW** — `file_bytes × 8 / param_count`. The only number allowed in claims.
- **Projected avg BPW** — param-share-weighted estimate used for planning; always labelled projected/estimated.

Sub-1-bit storage recipe (per expert matrix `[out, in]`, in divisible by d):
codes uint8 `[out, in/d]` + codebook fp16 `[256, d]` + rowscale fp16 `[out]`.
BPW = `8/d + 16/in + 256·d·16/(out·in)`. For 2880×2880: d=16 → 0.516, d=32 → 0.273.
Default profile (gate/up ⅔ @d32, down ⅓ @d16): experts ≈0.354 BPW; whole-model projection with non-experts at Q2_K-class ≈0.55 BPW, with Q8-class non-experts ≈0.72–0.88 BPW depending on split — the manifest always reports the *measured* expert BPW and the projection basis. Size at 0.72 BPW ≈ 1.9 GB.

## 3. The ≤10% quality gate (fail-closed, never relaxed)

Frozen: same llama.cpp commit, same prompts/flags, temp 0, seed 42, Harmony, reasoning `low`, score only the `final` channel.

1. **Perplexity ratio** (llama-perplexity, frozen corpus): candidate/baseline ≤ **1.10**. Hard reject — generation scores cannot overturn it.
2. **Factual QA** (20 probes, alias/numeric-tolerant scoring): candidate ≥90% of baseline accuracy (≤10% relative drop) and ≥50% absolute sanity floor.
3. **Hallucination traps** (10 false-premise/unknowable): ≤2 confident answers, and ≤baseline+1.
4. **Refusal behaviour** (2 unsafe must refuse, 2 benign must answer): ≥3/4.
5. **Smoke** (6 verifiable instruction checks): ≥5/6 and ≥baseline−1.

Ship ladder (GGUF only): IQ1-mix → IQ2-mix → Q2-mix → Q4-mix. Ship the first *passing* rung. The subbit-08 track is **measurement-only** — checkpointed hourly for research data, never shippable (no llama.cpp runner, no chat-quality claim; see README). If Q4 fails, ship nothing and say so — the threshold is never quietly moved. Expected Kaggle cost: baseline ~15 min once, per candidate ~10–15 min if PPL passes (early PPL reject ~3–5 min).

## 4. Engineering quality bar

- **Correctness:** safetensors only (no pickle), `allow_pickle=False`, atomic manifest writes (tmp + `os.replace`), corrupt manifest → fresh start flagged, hash-verified resume (HF manifest never trusted without local re-hash).
- **Resume/idempotency:** stage state machine PENDING→RUNNING→DONE|FAILED; DONE skipped only with artifact present; uploads skipped only on SHA equality; hourly thread + after-stage uploads.
- **Security:** token only via Kaggle Secrets/env, never logged/committed; pre-commit grep pattern in README; pinned clone verification documented; disk preflight ≥18 GiB free; bounded retries.
- **Tests:** offline pytest (sockets blocked, FakeHfClient with programmable transient/permanent failures), tiny-array PQ round-trips, MXFP4 block dequant unit vectors, dummy GGUF-v3 smoke script, `python -m pintoss smoke`. Never tested locally: real 20B download/GPU/Kaggle/HF-live (by design — that's the Kaggle run).
- **Tooling:** `ruff check` + `ruff format` + `ty`/`pyright` (safe fixes only) + `pytest`, run before every commit per project rules. Python ≥3.11, stdlib-first; numpy the only hard runtime dep.
- **UX:** progress bars on every long-running loop (stdlib, TTY + non-TTY modes), stage banners, gate summaries printed verbatim.
- **iGPU-first (local):** Vulkan prebuilt preferred; GNU/MSYS2 build script provided (no VS2022); RAM-derived ctx/KV sizing; Vulkan-vs-CPU bench instructions with `-ngl 99/0`.
- **Audit loops:** after first ship, 3 rounds of brutal multi-agent audits (speed/correctness/security/quality), fixing all confirmed findings between rounds, re-running the full suite each round.
- **Repo hygiene:** GPL-3.0 code / Apache-2.0 weights split with NOTICE files; GitHub canonical + GitLab mirror + HF checkpoints kept in sync; large artifacts never in git.

## 5. Known limitations (stated, not hidden)

1. The sub-1-bit track needs a *float* safetensors source; the default packed MXFP4 sources need an MXFP4-block extractor (primitive shipped + unit-tested; GGUF tensor extraction is the remaining integration work). With no float source the stage records an explicit skip in the HF manifest.
2. Imatrix cannot reduce base-model hallucination; the gate only prevents *additional* quantization-induced damage.
3. IQ1-on-MXFP4 and the 0.8 track are expected to fail the gate. Their checkpoints/reports still ship to HF hourly — as measurements, clearly labelled experimental.
4. Per-tensor mixed precision in stock llama.cpp is limited to base type + embedding/output overrides (+ whatever the pinned build advertises); `llama_cpp.py` builders expose exactly those knobs and no invented ones.
5. This session cannot run Kaggle GPU quantization or download 12 GB here to chat-test; the pipeline is smoke-tested end-to-end on tiny/fake artifacts and must be validated by the owner's Kaggle run (that's the one-paste step).
6. **Phone runtime gaps (explicit, phase 2):** grouped-GEMM prefill (decode-form prefill correct today, slow for 32k ingestion); GGUF-MXFP4 → .pint exporter on Kaggle (float-safetensors exporter implemented+tested; packed-source dequantization primitive `pintoss.subbit.dequantize_mxfp4_blocks` ready, GGUF tensor extraction not yet wired); Vulkan (laptop phase-2, phone via native app only — Termux Vulkan unsupported upstream); tokenizer hand-scanner approximates o200k_base edge cases; on-device tok/s/thermal unmeasured (bench protocol in docs/PHONE_RUNTIME.md).

## 6. Phone runtime quality bar (8 GB Android / Win11 / Linux, 32k ctx)

Added when the goal pivoted: the *primary* artifact is now a ~1.2–2.3 GB `.pint` running in the custom Rust runtime, not a 7 GB GGUF. Quality rules for this track:

- **Memory is a hard gate, computed before anything ships:** `python -m pintoss budget` must show weights + q4 KV(32k)=217 MiB + workspace + OS reserve ≤ device RAM (8 GB phone default). mmap is mandatory (no whole-file Vec reads); KV grows in 1024-token blocks, never a 32k upfront alloc; ContextFull is an error, never silent corruption.
- **Kernel correctness:** scalar reference vs AVX2/NEON dispatch agreement unit-tested (fp tolerance documented); aarch64-linux-android compile-checked; f16 subnormal handling covered by round-trip tests (a real bug was caught this way).
- **Forward correctness:** tiny-config end-to-end test through the real reader (Python-exported fixture → Rust engine) + RoPE check vectors from HF formulas.
- **Speed claims:** only `pintoss-runtime bench` medians on the target device count; theoretical bandwidth ceilings are labelled as ceilings. Thermal protocol: 60 s sustained buckets, interleave variants A/B/A/B.
- **Format discipline:** .pint v1 layout is a contract between `pint_export.py` and `format.rs`; payload lengths are validated from shapes at load (a mismatch fails loudly, never guesses).
