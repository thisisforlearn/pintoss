# pintoss

**GPT-OSS-20B squeezed toward 0.80 bits-per-weight — and only shipped if it still talks properly.**

pintoss quantizes `openai/gpt-oss-20b` on a **free Kaggle GPU** with **one paste**, checkpoints to Hugging Face **every 30 min with resume (deduplicated uploads)**, and picks the smallest model that passes a hard quality gate (≤10% measured drop vs the MXFP4 baseline). The result runs on this laptop (Intel i5-1335U + Iris Xe) with llama.cpp/GGUF.

> **Brutal honesty up front:** 0.80 BPW *as storage* is reachable (experimental product-VQ track, ~0.35–0.52 BPW experts). 0.80 BPW with ≤10% quality loss is **not supported by current research** — published sub-1-bit/2-BPW results show multi-fold perplexity damage, and GPT-OSS experts are already MXFP4 (requantizing them to IQ1 is double quantization). So pintoss does both tracks and lets the gate decide:
> - **GGUF track (usable):** IQ1-mix → IQ2-mix → Q2-mix ladder with imatrix calibration. First rung with perplexity ratio ≤1.10 **and** QA/hallucination/smoke gates passing ships.
> - **Sub-1-bit track (experimental):** per-matrix product vector quantization (experts ≈0.35 BPW by construction; whole-model projection 0.55 BPW with Q2-class non-experts, ~0.72–0.88 with Q8-class — the HF manifest reports the measured number), checkpointed every 30 min to HF with per-tensor reconstruction stats. **No chat-quality claim** — it has no llama.cpp runner, and quality is expected to be poor without recovery fine-tuning.

## 📱 Phone-first runtime (the main goal)

**Run GPT-OSS-20B on an 8 GB Android phone (Termux), Windows 11, and Linux with a 32k context.** Stock GGUF (smallest usable rung ~7 GB) cannot fit an 8 GB phone, so pintoss ships its own Rust runtime (`runtime/`) and `.pint` format: product-quantized experts (~0.35 BPW, top-4 active per token), quantized KV cache (32k peak ≈ 217 MiB at q4_0 because GPT-OSS sliding layers only keep 128 tokens), mmap'd weights (untouched experts cost ~0 RAM), NEON on phones / AVX2 on laptops. Default phone profile ≈ 2.3 GB file — check any combo anytime:

```powershell
python -m pintoss budget --weights-gb 2.3 --ram-gb 8 --kv q4 --ctx 32768
```

```bash
# Android Termux (native build on-device):
pkg install -y rust clang pkg-config && cd pintoss/runtime && cargo build --release
./target/release/pintoss-runtime chat --model ../model.pint --ctx 32768 --kv q4
```

Full design, budget math, honest tok/s expectations, and phase-2 gaps: **[docs/PHONE_RUNTIME.md](docs/PHONE_RUNTIME.md)**. llama.cpp/GGUF below stays as the laptop fallback + Kaggle quality-gate vehicle. The Kaggle pipeline also uses **both GPUs** when present (`--tensor-split` layer mode for imatrix/perplexity/chat, auto-detected; CPU fallback if the CUDA build fails), and QAT-style activation-weighted PQ refinement is available in the exporter (`--qat-importance`) — see PHONE_RUNTIME.md.

## One command on Kaggle

Notebook settings first: Accelerator = GPU (T4 x2 or P100), **Internet ON**, phone verification done. Then **Add-ons → Secrets** → add `HF_TOKEN` (fine-grained HF token with write access to `neko-i-am-a-cat/pintoss` only; the repo is created by the script if missing, and it is **public from the start**).

Then paste this single cell (`kaggle/pintoss-kaggle.ipynb` has the same cell with instructions):

```bash
! ([ -d pintoss/.git ] || git clone https://github.com/thisisforlearn/pintoss.git) && cd pintoss && git pull --ff-only && bash kaggle/run.sh
```

(Idempotent: rerunning in a new session after a died one resumes from HF instead of failing on an existing clone.)

That does everything: stages work in `/tmp` scratch (not the 20 GB-capped `/kaggle/working`), downloads the 12.1 GB MXFP4 GGUF from `ggml-org/gpt-oss-20b-GGUF`, builds llama.cpp, builds raw+Harmony imatrix calibration, evaluates the MXFP4 baseline, walks the quant ladder gating each rung, uploads checkpoints to HF every 30 min (deduplicated by SHA-256) and after every stage, and writes a model card. Kaggle sessions die after ≤12 h — rerun the same cell in a new session and it resumes from HF `state.json`. Frozen limits: 12 h/session, ~30 GPU-hours/week.

## Running it on this laptop

Download the winning `.gguf` from [HF](https://huggingface.co/neko-i-am-a-cat/pintoss), then:

```powershell
# Get official Vulkan prebuilt (project dir, no compiler / no Visual Studio):
.\scripts\get_llama_cpp_vulkan.ps1
# Chat (RAM-aware ctx suggestion: python -m pintoss local-commands <model.gguf>):
.\scripts\run_local.ps1 -Model .\gpt-oss-20b-pintoss-iq2-mix.gguf -Ngl 99 -Ctx 8192
```

Bench `-ngl 99` (Iris Xe Vulkan) vs `-ngl 0` (CPU AVX2) with `llama-bench` and keep the winner — MoE `mul_mat_id` Vulkan kernels have historically been incomplete, so CPU sometimes wins on this 2P+8E chip. 16 GB RAM ⇒ `-c 8192` with `q8_0` KV cache is the sane start. LM Studio (GGUF, Vulkan runtime) and Ollama also load these files. Use the embedded Harmony chat template (mandatory for gpt-oss) and reasoning effort `low` for casual chat.

Full plan, BPW math, gate definition, and research notes: **[docs/QUALITY_PLAN.md](docs/QUALITY_PLAN.md)**.

## Quick start (local dev)

```powershell
python -m pip install -e ".[test,kaggle]"
python -m pintoss recipes     # ladder + estimated BPW table
python -m pintoss smoke       # offline end-to-end smoke (tiny arrays, fakes)
python -m pytest -q
```

Python quality tools (per project rules): `ruff check`, `ruff format`, `ty`/`pyright`, `pytest` — apply safe fixes before committing.

## Layout

| Path | What |
|---|---|
| `kaggle/pintoss-kaggle.ipynb`, `kaggle/run.sh` | One-paste Kaggle entrypoints |
| `src/pintoss/kaggle_run.py` | Pipeline: preflight → download → build → calibration → imatrix → ladder+gate → 30-min HF checkpoints |
| `src/pintoss/recipes.py` | GGUF ladder + sub-1-bit profile, BPW accounting (measured file size wins) |
| `src/pintoss/subbit.py` / `subbit_track.py` | Experimental product-VQ format + MXFP4 block dequantizer |
| `src/pintoss/evalgate.py` / `probes.py` | ≤10% gate: PPL ratio + QA + hallucination traps + smoke + refusal |
| `src/pintoss/state.py` / `hf_upload.py` | Atomic resumable manifest; deduplicated HF uploads with 30-min checkpoints |
| `src/pintoss/runner.py` | RAM-aware llama.cpp commands for the i5-1335U / Iris Xe laptop |
| `runtime/` | **pintoss-runtime (Rust)**: .pint reader, GPT-OSS forward, NEON/AVX2 PQ kernels, q4/q8 KV (32k), tokenizer, sampler, `chat`/`bench`/`info` CLI |
| `src/pintoss/pint_export.py` | float safetensors → `.pint` exporter (PQ experts/attn, Q8/PQ embeddings, embedded TOK1 tokenizer + manifest) |
| `src/pintoss/budget.py` | RAM budget calculator (weights + 32k KV vs 8 GB phone / 16 GB laptop) |
| `docs/PHONE_RUNTIME.md` | Phone runtime design, budgets, build/run for Termux/Windows/Linux |
| `scripts/` | Windows Vulkan prebuilt fetch, GNU-toolchain build option, local runner, dummy-GGUF smoke |
| `tests/` | Offline pytest suite (HF/network faked, sockets blocked) |

## Licensing — read first

**Code:** pintoss code Copyright © 2026 Vaibhav, licensed under GPL-3.0-only (see `LICENSE`, https://www.gnu.org/licenses/gpl-3.0.en.html). Conveyed binaries must be accompanied per GPL-3.0 §6 (corresponding source, or a written offer / equivalent-access option as §6 permits).
**Model weights:** GGUF/custom checkpoints are a modified redistribution of [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) by OpenAI, licensed under Apache-2.0 (see `weights/LICENSE-APACHE-2.0`, `weights/NOTICE`). GPL-3.0 applies **only to pintoss code, not to these weights**. No OpenAI copyright/license is changed. This is an unofficial community redistribution, not affiliated with or endorsed by OpenAI; also review OpenAI's USAGE_POLICY. Model outputs are not licensed by this notice. See `THIRD_PARTY_NOTICES.md`.

## Author

**Vaibhav** (legal name) — GitHub: https://github.com/thisisforlearn · Hugging Face: https://huggingface.co/neko-i-am-a-cat · GitLab: https://gitlab.com/neko-meow

## Official places where the code is available

1. **GitHub** (canonical, most updated): https://github.com/thisisforlearn/pintoss
2. **GitLab** (mirror): https://gitlab.com/neko-meow/pintoss
3. **Email request**, in priority order:
   - a. nekomeowpurr@proton.me
   - b. nekosite@proton.me (backup)

Model checkpoints: https://huggingface.co/neko-i-am-a-cat/pintoss

## Contributing / commits

The code can be committed by using the official project links in this README, through:

1. GitHub.com — https://github.com/thisisforlearn/pintoss (all commits credit this profile)
2. By e-mail, in priority order:
   a. nekomeowpurr@proton.me
   b. nekosite@proton.me (backup)

If you want to give a suggestion for the project, e-mail it to the addresses above (subject: `suggestion`).

## Security rules

Never commit API keys/tokens. `HF_TOKEN` lives only in Kaggle Secrets / local env (`.env` is gitignored). Pre-commit check:

```powershell
rg -n "hf_[A-Za-z0-9]{20,}|HF_TOKEN\s*=\s*\S+|[B]EGIN .*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}" . -g "!.git"
```
